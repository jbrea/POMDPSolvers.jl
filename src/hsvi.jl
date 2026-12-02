export solve_hsvi

# HSVI2 (Smith & Simmons 2004, 2005): heuristic search value iteration. Two bounds on V* are
# refined at the beliefs of depth-first trials from the roots: the lower bound, alpha vectors
# started from the blind policies, by point-based backups; the upper bound, the sawtooth over
# points started from the fast informed bound's corners, by Bellman backups. A trial descends by
# the upper bound's best action and the observation with the largest weighted excess gap, then
# backs both bounds up along its path.
#
# As in ZMDP, the visited beliefs form a tree. A node keeps its observation branches (within a
# memory budget), so a belief is expanded once however often trials pass it, and it caches its
# bounds with the number of vectors and points they account for, so that a later look scans only
# the vectors and points added since. Pruning dominated vectors or redundant points renumbers
# them; a generation counter then marks every cache for one full rescan. Both prunings run when
# their set has grown by half since the last.

"""
A belief the search has reached: its cached bounds and, once expanded, its branches per action
(`obs[a][j]` with probability `probs[a][j]` leads to node `children[a][j]`).
"""
mutable struct HSVINode{F,B}
    const belief::B
    const base::F           # corners ⋅ belief, the sawtooth without points
    lower::F
    lbest::Int              # the alpha vector attaining `lower`
    lseen::Int              # alpha vectors 1:lseen are accounted for
    lgen::Int
    upper::F
    useen::Int              # sawtooth points 1:useen are accounted for
    ugen::Int
    const rewards::Vector{F}
    const obs::Vector{Vector{Int}}
    const probs::Vector{Vector{F}}
    const children::Vector{Vector{HSVINode{F,B}}}
end

HSVINode(b::B, corners::Vector{F}) where {F,B} =
    HSVINode{F,B}(b, belief_dot(b, corners), typemin(F), 0, 0, -1, typemax(F), 0, -1, F[], Vector{Int}[],
                  Vector{F}[], Vector{HSVINode{F,B}}[])

isexpanded(n::HSVINode) = !isempty(n.children)

# The solver's state: both bounds, the trial's path and scratch space. The alpha vectors are the
# first `nalphas` rows of `lowerT`, a matrix with room to grow, so that the values of all vectors
# at a belief accumulate column by column, one state at a time. The sawtooth points are
# kept a second time in the form its evaluation wants: a point's probabilities `pval` on its
# support `pidx`, or, for a point whose support covers more than an eighth of the states, densely
# (`pidx` empty) with its support as a bit mask `pmask`.
mutable struct HSVI{F,M,B,Tα}
    const m::TabularPOMDP{F,M}
    lowerT::Matrix{Tα}          # capacity × S, rounded down to `Tα` (each still a lower bound)
    nalphas::Int
    const actions::Vector{Int}
    const vals::Vector{F}       # per alpha vector
    const upper::Sawtooth{F,B}
    const pidx::Vector{Vector{Int}}
    const pval::Vector{Vector{F}}
    const pmask::Vector{Vector{UInt64}}  # empty for sparse points
    const bykey::Vector{Vector{Int}} # per state, the points whose likeliest state it is, in order
    lgen::Int                   # bumped when the alpha vectors are renumbered
    ugen::Int                   # bumped when the sawtooth points are renumbered
    const w::BeliefWorkspace{F}
    entries::Int                # belief entries the tree's branches hold
    const max_entries::Int
    const path::Vector{HSVINode{F,B}}
    const transient::Vector{HSVINode{F,B}}  # expanded beyond the budget: cleared after the trial
    const qupper::Vector{F}     # per action
    const choice::Vector{Int}   # per observation: the alpha vector that follows it, 0 if none
    const inner::Vector{F}      # per state
    const alpha::Vector{F}      # per state: a backed-up vector, before it joins `lowerT`
    const invb::Vector{F}       # per state, `far` between uses
    const bmask::Vector{UInt64} # the queried belief's support, zero between uses
    backups::Int
end

# what 1 / b(s) is for the states outside the belief: finite, so that 0 * far == 0
far(::Type{F}) where {F} = inv(floatmin(F))
# a ratio max_s b_i(s) / b(s) beyond this counts as a point outside the belief (ratio 0)
cutoff(::Type{F}) where {F} = F(1e30)

function HSVI(m::TabularPOMDP{F,M}, lower::AlphaVectors{F}, corners::Vector{F}, max_entries::Int,
              ::Type{Tα}=F) where {F,M,Tα}
    B = belieftype(m)
    S = nstates(m)
    K = length(lower)
    lowerT = zeros(Tα, max(64, 2K), S)
    @inbounds for s in 1:S, k in 1:K
        lowerT[k, s] = Tα(lower.alphas[s, k], RoundDown)
    end
    return HSVI{F,M,B,Tα}(m, lowerT, K, copy(lower.actions), zeros(F, size(lowerT, 1)), Sawtooth(corners, B),
                       Vector{Int}[], Vector{F}[], Vector{UInt64}[],
                       [Int[] for _ in 1:S], 0, 0, BeliefWorkspace(m), 0, max_entries, HSVINode{F,B}[],
                       HSVINode{F,B}[], zeros(F, nactions(m)), zeros(Int, nobservations(m)), zeros(F, S),
                       zeros(F, S), fill(far(F), S), zeros(UInt64, cld(S, 64)), 0)
end

iswide(h::HSVI, nnz::Int) = 8 * nnz > nstates(h.m)

# bring a node's lower bound up to date: scan the vectors it has not seen
function refresh_lower!(h::HSVI{F}, n::HSVINode{F}) where {F}
    if n.lgen != h.lgen
        n.lower, n.lbest, n.lseen, n.lgen = typemin(F), 0, 0, h.lgen
    end
    K = h.nalphas
    n.lseen == K && return n.lower
    n.lower, n.lbest = scan_lower(h, n.belief, n.lseen, n.lower, n.lbest)
    n.lseen = K
    return n.lower
end

# the best of `(lower, lbest)` and the vectors after the first `seen` at b
function scan_lower(h::HSVI{F}, b, seen::Int, lower::F, lbest::Int) where {F}
    K, vals = h.nalphas, h.vals
    seen < K || return lower, lbest
    idx, p = support(b)
    rowvalues!(vals, h.lowerT, (seen + 1):K, idx, p)     # vals[k - seen]: vector k's value
    @inbounds for k in (seen + 1):K
        if vals[k - seen] > lower
            lower, lbest = vals[k - seen], k
        end
    end
    return lower, lbest
end

# append an alpha vector, growing the matrix when it is full
function add_alpha!(h::HSVI{F,M,B,Tα}, α::Vector{F}, a::Int) where {F,M,B,Tα}
    K = h.nalphas
    if K == size(h.lowerT, 1)
        grown = zeros(Tα, 2K, size(h.lowerT, 2))
        grown[1:K, :] .= h.lowerT
        h.lowerT = grown
        resize!(h.vals, 2K)
    end
    @inbounds for s in eachindex(α)
        h.lowerT[K + 1, s] = Tα(α[s], RoundDown)
    end
    push!(h.actions, a)
    h.nalphas = K + 1
    return K + 1
end

# bring a node's upper bound down to date: lower it by the points it has not seen. A value cached
# before the points were pruned stays: it was a valid bound when computed and remains one.
function refresh_upper!(h::HSVI{F}, n::HSVINode{F}) where {F}
    if n.ugen != h.ugen
        n.useen, n.ugen = 0, h.ugen
        n.upper = min(n.upper, n.base)
    end
    P = length(h.upper.beliefs)
    n.useen == P && return n.upper
    n.upper = sawtooth(h, n.belief, n.base, n.upper, n.useen, 0)
    n.useen = P
    return n.upper
end

# The sawtooth at belief `b` (with corners ⋅ b = `base`) from the points after the first `seen`
# except `skip`, capped at `v`. A point lowers the bound at b only if its support lies in b's; the
# index by likeliest state finds the candidates. The ratio min_s b(s) / b_i(s) is computed as
# 1 / max_s b_i(s) / b(s), a product with `h.invb`.
function sawtooth(h::HSVI{F}, b, base::F, v::F, seen::Int, skip::Int) where {F}
    gaps = h.upper.gaps
    invb = h.invb
    idx, p = support(b)
    @inbounds for k in eachindex(idx, p)
        iszero(p[k]) && continue
        s = idx[k]
        invb[s] = inv(p[k])
        h.bmask[(s - 1) >> 6 + 1] |= one(UInt64) << ((s - 1) & 63)
    end
    @inbounds for k in eachindex(idx, p)
        iszero(p[k]) && continue
        list = h.bykey[idx[k]]
        for l in reverse(eachindex(list))
            i = list[l]
            i <= seen && break
            i == skip && continue
            # the point lowers v only if base + gap / r < v, that is r < gap / (v - base)
            rmax = v < base ? gaps[i] / (v - base) : cutoff(F)
            r = inverse_ratio(invb, h.bmask, h.pidx[i], h.pval[i], h.pmask[i], rmax)
            r < cutoff(F) && (v = min(v, base + gaps[i] / r))
        end
    end
    @inbounds for k in eachindex(idx, p)
        invb[idx[k]] = far(F)
    end
    fill!(h.bmask, zero(UInt64))
    return v
end

# max over the point's support of b_i(s) / b(s); past `rmax` the point cannot lower the bound, and
# `far` (no help) comes back at once
@inline function inverse_ratio(invb::Vector{F}, bmask::Vector{UInt64}, idx::Vector{Int}, val::Vector{F},
                               pmask::Vector{UInt64}, rmax::F=cutoff(F)) where {F}
    r = zero(F)
    if isempty(idx)    # dense: first whether the support fits
        @inbounds for w in eachindex(pmask, bmask)
            iszero(pmask[w] & ~bmask[w]) || return far(F)
        end
        @inbounds @simd for s in eachindex(val, invb)
            r = @fastmath max(r, val[s] * invb[s])
        end
    else
        @inbounds for k in eachindex(idx, val)
            r = max(r, val[k] * invb[idx[k]])
            r >= rmax && return far(F)
        end
    end
    return r
end

# record the upper bound `v` at node `n`'s belief as a sawtooth point, if it lowers the corners'
function add_point!(h::HSVI{F}, n::HSVINode{F}, v::F) where {F}
    add_point!(h.upper, n.belief, v) || return false
    idx, p = support(n.belief)
    keep = [k for k in eachindex(idx, p) if !iszero(p[k])]
    if iswide(h, length(keep))
        val = zeros(F, nstates(h.m))
        for k in keep
            val[idx[k]] = p[k]
        end
        mask = zeros(UInt64, cld(nstates(h.m), 64))
        for k in keep
            s = idx[k]
            mask[(s - 1) >> 6 + 1] |= one(UInt64) << ((s - 1) & 63)
        end
        push!(h.pidx, Int[])
        push!(h.pval, val)
        push!(h.pmask, mask)
    else
        push!(h.pidx, Int[idx[k] for k in keep])
        push!(h.pval, F[p[k] for k in keep])
        push!(h.pmask, UInt64[])
    end
    push!(h.bykey[key(h, length(h.pidx))], length(h.pidx))
    return true
end

# the likeliest state of point i
function key(h::HSVI, i::Int)
    k = argmax(h.pval[i])
    return isempty(h.pidx[i]) ? k : h.pidx[i][k]
end

function refresh!(h::HSVI, n::HSVINode)
    refresh_lower!(h, n)
    refresh_upper!(h, n)
    return n
end

# Give a node its branches; once the tree's budget is spent, they last until the end of the trial.
function expand!(h::HSVI{F,M,B}, n::HSVINode{F,B}) where {F,M,B}
    isexpanded(n) && return nothing
    m, corners = h.m, h.upper.corners
    count = 0
    for a in 1:nactions(m)
        br = branches(h.w, m, n.belief, a)
        push!(n.rewards, expected_reward(m, n.belief, a))
        push!(n.obs, [o for (o, _, _) in br])
        push!(n.probs, [p for (_, p, _) in br])
        push!(n.children, [HSVINode(b′, corners) for (_, _, b′) in br])
        for (_, _, b′) in br
            count += length(support(b′)[2]) + 16   # a node's own size, roughly
        end
    end
    if h.entries + count <= h.max_entries
        h.entries += count
    else
        push!(h.transient, n)
    end
    return nothing
end

function collapse!(n::HSVINode)
    empty!(n.rewards)
    empty!(n.obs)
    empty!(n.probs)
    empty!(n.children)
    return n
end

# Q of the upper bound for every action at an expanded node, into h.qupper
function qupper!(h::HSVI{F}, n::HSVINode{F}) where {F}
    γ = h.m.discount
    for a in eachindex(n.children)
        q = zero(F)
        ps, cs = n.probs[a], n.children[a]
        for j in eachindex(ps, cs)
            q += ps[j] * refresh_upper!(h, cs[j])
        end
        h.qupper[a] = n.rewards[a] + γ * q
    end
    return h.qupper
end

# One step down a trial at node `n`, whose trial ends where the gap is below `threshold`: the upper
# bound's best action and its branch with the largest weighted excess gap (0 if none).
function descend(h::HSVI{F}, n::HSVINode{F}, threshold::F) where {F}
    a = argmax(qupper!(h, n))
    ps, cs = n.probs[a], n.children[a]
    next = threshold / h.m.discount
    jbest, sbest = 0, typemin(F)
    for j in eachindex(ps, cs)
        iszero(ps[j]) && continue
        c = refresh_lower!(h, cs[j])
        score = ps[j] * (cs[j].upper - c - next)
        if score > sbest
            jbest, sbest = j, score
        end
    end
    return a, jbest
end


# Back both bounds up at an expanded node: a new alpha vector if the point-based backup raises the
# lower bound there, a new sawtooth point if the Bellman backup lowers the upper bound.
function backup!(h::HSVI{F}, n::HSVINode{F}) where {F}
    γ = h.m.discount
    abest, qbest = 0, typemin(F)
    for a in eachindex(n.children)
        ps, cs = n.probs[a], n.children[a]
        ql, qu = zero(F), zero(F)
        for j in eachindex(ps, cs)
            refresh!(h, cs[j])
            ql += ps[j] * cs[j].lower
            qu += ps[j] * cs[j].upper
        end
        h.qupper[a] = n.rewards[a] + γ * qu
        ql = n.rewards[a] + γ * ql
        if ql > qbest
            abest, qbest = a, ql
        end
    end
    h.backups += 1
    refresh!(h, n)
    if improves(qbest, n.lower)
        k = add_alpha!(h, backup_alpha(h, n, abest), abest)
        n.lower, n.lbest, n.lseen = qbest, k, k
    end
    vu = maximum(h.qupper)
    if improves(n.upper, vu) && add_point!(h, n, vu)
        n.upper, n.useen = vu, length(h.upper.beliefs)
    end
    return nothing
end

# α(s) = R(s, a) + γ Σ_s′ T(s′ | s, a) Σ_o Z(o | s′, a) α_o(s′), with α_o the best vector at
# branch o's belief; observations the belief cannot produce continue with the likeliest branch's
function backup_alpha(h::HSVI{F}, n::HSVINode{F}, a::Int) where {F}
    m = h.m
    S = nstates(m)
    os, ps, cs = n.obs[a], n.probs[a], n.children[a]
    kdefault = cs[argmax(ps)].lbest
    for j in eachindex(os, cs)
        h.choice[os[j]] = cs[j].lbest
    end
    Ta, Za = m.trans[a], m.obs[a]
    @inbounds for s′ in 1:S
        o, z = nzcol(Za, s′)
        acc = zero(F)
        for l in eachindex(o, z)
            zl = z[l]
            iszero(zl) && continue
            k = h.choice[o[l]]
            acc += zl * h.lowerT[ifelse(k == 0, kdefault, k), s′]
        end
        h.inner[s′] = acc
    end
    for o in os
        h.choice[o] = 0
    end
    α = h.alpha
    @inbounds for s in 1:S
        succ, t = nzcol(Ta, s)
        acc = zero(F)
        for l in eachindex(succ, t)
            acc += t[l] * h.inner[succ[l]]
        end
        α[s] = m.reward[s, a] + m.discount * acc
    end
    return α
end

# One trial from `root`: descend while the gap exceeds `ε γ^-t`, at most `max_depth` deep, then
# back up the path from its deepest belief. Returns the depth reached.
function trial!(h::HSVI{F,M,B}, root::HSVINode{F,B}, ε::F, max_depth::Int) where {F,M,B}
    empty!(h.path)
    γ = h.m.discount
    n = refresh!(h, root)
    threshold = ε
    while length(h.path) < max_depth && n.upper - n.lower > threshold
        expand!(h, n)
        push!(h.path, n)
        a, j = descend(h, n, threshold)
        j == 0 && break
        n = n.children[a][j]
        threshold /= γ
    end
    for i in reverse(eachindex(h.path))
        backup!(h, h.path[i])
    end
    foreach(collapse!, h.transient)
    empty!(h.transient)
    return length(h.path)
end

# Drop the alpha vectors after the first `checked` that another vector dominates, and the earlier
# ones a later vector dominates (of equal vectors the earlier stays); stops early at the deadline.
# A new vector goes down the columns of `lowerT` together with the vectors it may still compare
# with (j ≥ i or j ≤ i in the states so far), which drop out as they cease to. Returns the new
# count.
function prune_alphas!(h::HSVI{F}, checked::Int, deadline::Deadline) where {F}
    K, A = h.nalphas, h.lowerT
    keep = trues(K)
    cand = Int[]
    ge, le = Bool[], Bool[]   # per candidate: vector j ≥ vector i, j ≤ i so far
    for i in (checked + 1):K
        i % 16 == 0 && expired(deadline) && break
        keep[i] || continue
        empty!(cand)
        for j in 1:K
            keep[j] && j != i && push!(cand, j)
        end
        resize!(ge, length(cand))
        resize!(le, length(cand))
        fill!(ge, true)
        fill!(le, true)
        @inbounds for s in axes(A, 2)
            ai = A[i, s]
            for c in eachindex(cand)
                x = A[cand[c], s]
                ge[c] &= x >= ai
                le[c] &= x <= ai
            end
            if s % 8 == 0   # drop the candidates that compare no more
                n = 0
                for c in eachindex(cand)
                    if ge[c] | le[c]
                        n += 1
                        cand[n], ge[n], le[n] = cand[c], ge[c], le[c]
                    end
                end
                resize!(cand, n)
                resize!(ge, n)
                resize!(le, n)
                n == 0 && break
            end
        end
        @inbounds for c in eachindex(cand)
            j = cand[c]
            if ge[c] && (j < i || !le[c])
                keep[i] = false
                break
            elseif le[c] && j <= checked
                keep[j] = false
            end
        end
    end
    all(keep) && return K
    kept = findall(keep)
    @inbounds for s in axes(A, 2), (new, old) in enumerate(kept)
        A[new, s] = A[old, s]
    end
    keepat!(h.actions, keep)
    h.nalphas = length(kept)
    h.lgen += 1
    return h.nalphas
end

# Drop the sawtooth points another point already bounds at their own belief, oldest first, so
# that of the points at one belief the newest (lowest) stays. The sawtooth is a minimum over
# points, so this is a relation between pairs: the points after the first `checked` are compared
# with all, the earlier ones (compared among themselves before) only with these. Stops early at the
# deadline. Returns the new count.
function prune_points!(h::HSVI{F}, checked::Int, deadline::Deadline) where {F}
    U = h.upper
    n = length(U.beliefs)
    keep = trues(n)
    for i in 1:n
        i % 64 == 0 && expired(deadline) && break
        base = U.values[i] - U.gaps[i]   # corners ⋅ b_i
        if sawtooth(h, U.beliefs[i], base, base, i <= checked ? checked : 0, i) <= U.values[i]
            keep[i] = false
            U.gaps[i] = zero(F)          # out of the sweep from now on
        end
    end
    all(keep) && return n
    keepat!(U.beliefs, keep)
    keepat!(U.values, keep)
    keepat!(U.gaps, keep)
    keepat!(h.pidx, keep)
    keepat!(h.pval, keep)
    keepat!(h.pmask, keep)
    foreach(empty!, h.bykey)
    for i in eachindex(h.pidx)
        push!(h.bykey[key(h, i)], i)
    end
    h.ugen += 1
    return length(U.beliefs)
end

tobelief(::TabularPOMDP{F,Matrix{F}}, b::AbstractVector) where {F} = Vector{F}(b)
tobelief(::TabularPOMDP{F,<:AbstractSparseMatrix}, b::AbstractVector) where {F} = SparseVector{F,Int}(sparse(Vector{F}(b)))
tobelief(::TabularPOMDP{F,<:AbstractSparseMatrix}, b::SparseVector) where {F} = SparseVector{F,Int}(b)

"""
    solve_hsvi(m; roots=[initial_belief(m)], precision=1e-3, max_time=Inf, max_trials=typemax(Int),
               epsilon=0.5, max_depth=200, stagnation_tol=0, stagnation_window=10,
               relative_precision=0, stall_tolerance=0, snapshot_seconds=Float64[], snapshot_trials=Int[],
               interrupted=() -> false, max_entries=2^25, fib_tol=1e-6, alpha_storage=Float32) -> OfflineSolution

HSVI2 from the beliefs `roots`. Each trial starts at the root with the widest gap and aims for a
gap of `epsilon` times that gap, at most `max_depth` steps deep. The solve stops when every root's
gap is below `precision`, after `max_time` seconds or `max_trials` trials, or, if
`stagnation_tol > 0`, when the mean lower value over the roots rose by less than `stagnation_tol`
in the last `stagnation_window` seconds, or when one of the tests `relative_precision` and
`stall_tolerance` holds (see [`Convergence`](@ref)), or when `interrupted()`, checked every tenth of
a second, returns true. The solution holds copies of the policy taken at `snapshot_seconds` and
after `snapshot_trials` trials (see [`Snapshots`](@ref)). The tree of visited beliefs keeps observation branches
up to `max_entries` belief entries in all (a node counts as 16 more); beyond, new branches last
one trial. The sawtooth's corners are the fast informed bound, iterated until it changes by less
than `fib_tol` (it is an upper bound at any tolerance; the time it takes counts against
`max_time`). The alpha vectors are stored as `alpha_storage`, rounded down (see
[`solve_sarsop`](@ref)); it must not be wider than the model's type.
"""
function solve_hsvi(m::TabularPOMDP{F}; roots::AbstractVector=[initial_belief(m)], precision::Real=1e-3,
                    max_time::Real=Inf, max_trials::Integer=typemax(Int), epsilon::Real=0.5,
                    max_depth::Integer=200, stagnation_tol::Real=0.0, stagnation_window::Real=10.0,
                    relative_precision::Real=0.0, stall_tolerance::Real=0.0,
                    snapshot_seconds::AbstractVector{<:Real}=Float64[],
                    snapshot_trials::AbstractVector{<:Integer}=Int[], interrupted=Returns(false),
                    max_entries::Integer=2^25, fib_tol::Real=1e-6,
                    alpha_storage::Type{Tα}=Float32) where {F,Tα<:AbstractFloat}
    precision_of(Tα) <= precision_of(F) ||
        throw(ArgumentError("alpha_storage $Tα is wider than the model's $F"))
    B = belieftype(m)
    rs = B[tobelief(m, r) for r in roots]
    isempty(rs) && throw(ArgumentError("at least one root is needed"))
    return solve_hsvi(m, rs, F(precision), Float64(max_time), Int(max_trials), F(epsilon), Int(max_depth),
                      F(stagnation_tol), Float64(stagnation_window), Convergence(; relative_precision, stall_tolerance),
                      Snapshots{F}(snapshot_seconds, snapshot_trials), interrupted, Int(max_entries),
                      Float64(fib_tol), Tα)
end

function solve_hsvi(m::TabularPOMDP{F,M}, roots::Vector{B}, precision::F, max_time::Float64, max_trials::Int,
                    epsilon::F, max_depth::Int, stagnation_tol::F, stagnation_window::Float64,
                    tests::Convergence, snapshots::Snapshots{F}, interrupted::I,
                    max_entries::Int, fib_tol::Float64, ::Type{Tα}) where {F,M,B,I,Tα}
    deadline = Deadline(max_time)
    corners = vec(maximum(fib(m; tol=fib_tol).alphas; dims=2))
    h = HSVI(m, blind(m), corners, max_entries, Tα)
    nodes = [HSVINode(r, corners) for r in roots]
    n = length(roots)
    lo, up = zeros(F, n), zeros(F, n)
    trace = NTuple{3,Float64}[]
    trials = 0
    # each set is pruned when it has grown by `growth` since the last time; for the vectors, whose
    # pruning costs more and seldom finds many, the factor doubles while it finds under 5%
    alphas_pruned, points_pruned = h.nalphas, 0
    growth = 1.5
    stop_reason = :max_time
    while true
        for i in 1:n
            nodes[i].ugen == h.ugen || (nodes[i].upper = typemax(F))   # the roots' bounds exactly
            refresh!(h, nodes[i])
            lo[i], up[i] = nodes[i].lower, nodes[i].upper
        end
        now = elapsed(deadline)
        due(snapshots, trials, now) && keep!(snapshots, lower_vectors(h), trials, now)
        recorded = isempty(trace) || now - trace[end][1] >= 0.1
        recorded && push!(trace, (now, mean_value(lo), mean_value(up)))
        gaps = up .- lo
        i = argmax(gaps)
        if gaps[i] <= precision
            stop_reason = :precision
            break
        end
        if relatively_precise(tests, mean_value(lo), mean_value(up))
            stop_reason = :relative_precision
            break
        end
        if trials >= max_trials
            stop_reason = :max_trials
            break
        end
        expired(deadline) && break
        if stagnant(trace, now, stagnation_tol, stagnation_window)
            stop_reason = :stagnated
            break
        end
        if recorded && stalled(tests, trace)
            stop_reason = :stalled
            break
        end
        if recorded && interrupted()
            stop_reason = :interrupted
            break
        end
        trial!(h, nodes[i], epsilon * gaps[i], max_depth)
        trials += 1
        if h.nalphas >= growth * alphas_pruned + 16
            before = h.nalphas
            alphas_pruned = prune_alphas!(h, alphas_pruned, deadline)
            growth = alphas_pruned > 0.95 * before ? min(2growth, 24.0) : 1.5
        end
        if length(h.upper.beliefs) >= 1.5 * points_pruned + 16
            points_pruned = prune_points!(h, points_pruned, deadline)
        end
    end
    lower = lower_vectors(h)
    for i in 1:n   # the values of the returned bounds
        lo[i], up[i] = value(lower, roots[i]), value(h.upper, roots[i])
    end
    seconds = elapsed(deadline)
    push!(trace, (seconds, mean_value(lo), mean_value(up)))
    converged = stop_reason === :precision && maximum(up .- lo) <= precision
    return OfflineSolution{F,B}(lower, h.upper, roots, lo, up, trace, trials, h.backups, seconds, converged,
                                stop_reason, snapshots.taken, nothing)
end

lower_vectors(h::HSVI{F}) where {F} = AlphaVectors(Matrix{F}(transpose(view(h.lowerT, 1:h.nalphas, :))), h.actions[1:h.nalphas])

mean_value(x::Vector{F}) where {F} = Float64(sum(x) / length(x))

# whether the mean lower value rose by less than `tol` over the last `window` seconds
function stagnant(trace::Vector{NTuple{3,Float64}}, now::Float64, tol, window::Float64)
    (tol > 0 && now >= window) || return false
    current = trace[end][2]
    for i in reverse(eachindex(trace))
        t, l, _ = trace[i]
        t <= now - window && return current - l < tol
    end
    return false
end
