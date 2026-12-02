export solve_sarsop

# SARSOP (Kurniawati, Hsu and Lee, 2008) after NativeSARSOP.jl, with what makes APPL's C++ fast:
# a belief graph whose nodes keep, per action, their observation branches (probability and child
# node, computed once at expansion); per-node caches of the lower bound that only look at alpha
# vectors added since the last look; upper backups that recompute only the action with the best
# cached Q̄ until it stays best; one new alpha vector per backup, for the best action only; and a
# trial loop that backs up each node on the way down and the whole path on the way back.

const SARSOP_PRUNE_INTERVAL = 50        # backups between two prunings (APPL)
const SARSOP_NULLIFY_EPS = 1e-4         # an action is pruned when Q̄ < V̲ - this (APPL)
const SARSOP_BIN_SIZES = (5, 10)        # bins per axis of the two prediction levels (APPL)

# One level of the value prediction: beliefs binned by upper bound and entropy; each bin keeps the
# mean lower bound of its beliefs and the squared error of that mean as a predictor.
struct BinLevel{F}
    n::Int
    ub_width::F
    ent_width::F
    value::Matrix{F}
    count::Matrix{Int}
    err::Matrix{F}
    key::Vector{Int}         # per node: linear index of its bin, 0 while unbinned
    prev_err::Vector{F}      # per node: its last contribution to `err`
end

function BinLevel{F}(n::Int, lowest::F, highest::F, max_entropy::F) where {F}
    return BinLevel{F}(n, (highest - lowest) / n, max_entropy / n, zeros(F, n, n), zeros(Int, n, n),
                       zeros(F, n, n), Int[], F[])
end

"""
    SarsopTree

The state of a SARSOP solve: the belief graph (nodes, their action entries and observation
edges), the alpha vectors of the lower bound, the sawtooth upper bound and the bins of the value
prediction. Beliefs reached twice share a node.
"""
mutable struct SarsopTree{F<:AbstractFloat,M<:AbstractMatrix{F},B,Tα<:AbstractFloat}
    const m::TabularPOMDP{F,M}
    const ws::BeliefWorkspace{F}
    # nodes
    const beliefs::Vector{B}
    const lower::Vector{F}
    const upper::Vector{F}
    const lb_id::Vector{Int}         # the id of the best alpha vector known at the node, 0 for none
    const lb_pos::Vector{Int}        # its row in `At`, valid while `lb_check` equals `prunes`
    const lb_check::Vector{Int}
    const lb_seen::Vector{Int}       # the newest alpha id compared with the node
    const cert::Vector{Int}          # the alpha id the node keeps from pruning
    const ub_seen::Vector{Int}       # the newest sawtooth point id compared with the node
    const ub_corners::Vector{Int}    # the corner version it was compared with
    const first_action::Vector{Int}  # index of the node's first action entry, 0 for a fringe node
    const ub_action::Vector{Int}
    const visit::Vector{Int}
    const next_same::Vector{Int}     # next node with the same belief hash
    const index::Dict{UInt64,Int}
    # action entries, nactions(m) consecutive ones per expanded node
    const q_reward::Vector{F}
    const q_lower::Vector{F}
    const q_upper::Vector{F}
    const q_first::Vector{Int}
    const q_last::Vector{Int}
    # observation edges
    const e_prob::Vector{F}
    const e_obs::Vector{Int}
    const e_child::Vector{Int}
    # lower bound: alpha vectors as the first `nalpha` rows of `At`, in order of their ids, so that
    # comparing a belief with many vectors runs along contiguous memory; stored as `Tα` (Float32 halves
    # the memory), rounded down so that each stored vector is still a lower bound
    At::Matrix{Tα}
    nalpha::Int
    const alpha_action::Vector{Int}
    const alpha_id::Vector{Int}
    next_id::Int
    prunes::Int
    # upper bound
    const U::Sawtooth{F,B}
    const point_id::Vector{Int}      # ids of U's points, increasing
    const point_mask::Vector{UInt64} # support masks of U's points
    next_point::Int
    corner_version::Int
    const fibα::Matrix{F}
    const use_fib::Bool
    # value prediction
    const bins::Vector{BinLevel{F}}
    const bin_prev::Vector{F}
    const bin_lowest::F
    # scratch
    const g::Vector{F}
    const αnew::Vector{F}
    const acc::Vector{F}
    const omap::Vector{Int}
    const updated::Vector{Bool}
    const path::Vector{Int}
    const stack::Vector{Int}
    const keep::BitVector
    # counters
    backups::Int
    trials::Int
    epoch::Int
    last_prune_alphas::Int
    last_prune_points::Int
    point_cursor::Int
    next_prune::Int
    prune_seconds::Float64
    prune_active::Bool         # an alpha prune's walk is under way (its stack and marks kept)
    prune_first_id::Int        # the first alpha id added during that walk
end

function SarsopTree(m::TabularPOMDP{F,M}, lower0::AlphaVectors{F}, upper0::AlphaVectors{F},
                    use_fib::Bool, ::Type{Tα}=F) where {F,M,Tα}
    S, A, O = nstates(m), nactions(m), nobservations(m)
    B = belieftype(m)
    corners = vec(maximum(upper0.alphas; dims=2))
    lowest, highest = extrema(corners)
    max_entropy = F(log2(S))
    bins = [BinLevel{F}(n, lowest, highest, max_entropy) for n in SARSOP_BIN_SIZES]
    nα = length(lower0.actions)
    At = Matrix{Tα}(undef, max(64, 2nα), S)
    @inbounds for s in 1:S, k in 1:nα
        At[k, s] = Tα(lower0.alphas[s, k], RoundDown)
    end
    return SarsopTree{F,M,B,Tα}(m, BeliefWorkspace(m),
        B[], F[], F[], Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[],
        Dict{UInt64,Int}(),
        F[], F[], F[], Int[], Int[], F[], Int[], Int[],
        At, nα, copy(lower0.actions), collect(1:nα), nα + 1, 0,
        Sawtooth(corners, B), Int[], UInt64[], 1, 1, copy(upper0.alphas), use_fib,
        bins, F[], lowest,
        zeros(F, S), zeros(F, S), zeros(F, size(At, 1)), zeros(Int, O), fill(false, A), Int[], Int[],
        falses(0),
        0, 0, 0, nα, 0, 1, SARSOP_PRUNE_INTERVAL, 0.0, false, 0)
end

nnodes(t::SarsopTree) = length(t.beliefs)
isfringe(t::SarsopTree, n::Int) = @inbounds t.first_action[n] == 0
actions_of(t::SarsopTree, n::Int) = (f = @inbounds t.first_action[n]; f:(f+nactions(t.m)-1))

## beliefs as keys

function belief_hash(b)
    idx, p = support(b)
    h = UInt64(0x5a5a)
    @inbounds for k in eachindex(idx, p)
        x = p[k]
        iszero(x) && continue
        h = hash(idx[k], h)
        h = hash(round(Int64, Float64(x) * 2.0^30), h)
    end
    return h
end

same_belief(x::Vector{F}, y::Vector{F}) where {F} = all(i -> abs(x[i] - y[i]) <= 1e-12, eachindex(x, y))
function same_belief(x::SparseVector{F,Int}, y::SparseVector{F,Int}) where {F}
    nonzeroinds(x) == nonzeroinds(y) || return false
    vx, vy = nonzeros(x), nonzeros(y)
    return all(i -> abs(vx[i] - vy[i]) <= 1e-12, eachindex(vx, vy))
end

# the node of belief `b`, created if the graph has none yet. Its bounds are filled in lazily, when
# a backup first reads them: until then the lower bound is -∞ and the upper bound the cheap one.
function node!(t::SarsopTree{F,M,B}, b::B) where {F,M,B}
    h = belief_hash(b)
    n = get(t.index, h, 0)
    head = n
    while n != 0
        same_belief(t.beliefs[n], b) && return n
        n = t.next_same[n]
    end
    push!(t.beliefs, b)
    push!(t.lower, typemin(F))
    push!(t.upper, cheap_upper(t, b))
    push!(t.lb_id, 0)
    push!(t.lb_pos, 0)
    push!(t.lb_check, 0)
    push!(t.lb_seen, 0)
    push!(t.cert, 0)
    push!(t.ub_seen, 0)
    push!(t.ub_corners, 0)
    push!(t.first_action, 0)
    push!(t.ub_action, 0)
    push!(t.visit, 0)
    push!(t.next_same, head)
    push!(t.bin_prev, zero(F))
    for level in t.bins
        push!(level.key, 0)
        push!(level.prev_err, zero(F))
    end
    n = nnodes(t)
    t.index[h] = n
    return n
end

## lower bound

# the row of alpha vector `id`, 0 if it was pruned
function position_of(t::SarsopTree, id::Int)
    k = searchsortedfirst(t.alpha_id, id)
    return k <= length(t.alpha_id) && t.alpha_id[k] == id ? k : 0
end

# the best alpha vector at `b` among rows `from` to `nalpha`: (row, value)
function best(t::SarsopTree{F}, b, from::Int=1) where {F}
    K = t.nalpha
    n = K - from + 1
    n <= 0 && return 0, typemin(F)
    acc = t.acc
    idx, p = support(b)
    rowvalues!(acc, t.At, from:K, idx, p)
    @inbounds begin
        kbest, vbest = 0, typemin(F)
        for k in 1:n
            if acc[k] > vbest
                kbest, vbest = k, acc[k]
            end
        end
        return kbest + from - 1, vbest
    end
end

# Bring node n's lower bound up to date with the alpha vectors added since it last looked. A node
# whose vector was pruned (only nodes no backup reached at the time) starts over from all vectors.
function refresh_lower!(t::SarsopTree{F}, n::Int) where {F}
    @inbounds begin
        if t.lb_id[n] != 0 && t.lb_check[n] != t.prunes
            k = position_of(t, t.lb_id[n])
            if k == 0
                t.lower[n] = typemin(F)
                t.lb_id[n] = 0
                t.lb_seen[n] = 0
            else
                t.lb_pos[n] = k
                t.lb_check[n] = t.prunes
            end
        end
        newest = t.alpha_id[t.nalpha]
        t.lb_seen[n] >= newest && return t.lower[n]
        from = t.lb_seen[n] == 0 ? 1 : searchsortedfirst(t.alpha_id, t.lb_seen[n] + 1)
        k, v = best(t, t.beliefs[n], from)
        if v > t.lower[n]
            t.lower[n] = v
            t.lb_id[n] = t.alpha_id[k]
            t.lb_pos[n] = k
            t.lb_check[n] = t.prunes
        end
        t.lb_seen[n] = newest
        return t.lower[n]
    end
end

function push_alpha!(t::SarsopTree{F,M,B,Tα}, α::Vector{F}, a::Int) where {F,M,B,Tα}
    K, S = t.nalpha, length(α)
    if K == size(t.At, 1)
        At = Matrix{Tα}(undef, 2K, S)
        @inbounds for s in 1:S, k in 1:K
            At[k, s] = t.At[k, s]
        end
        t.At = At
        resize!(t.acc, 2K)
    end
    K += 1
    @inbounds for s in 1:S
        t.At[K, s] = α[s]
    end
    t.nalpha = K
    id = t.next_id
    t.next_id += 1
    push!(t.alpha_action, a)
    push!(t.alpha_id, id)
    return id
end

# Lower backup (APPL): every action's Q̲ from the children's cached lower bounds, then one new
# alpha vector, for the best action. Actions whose Q̄ lies below the node's lower bound cannot be
# best and are skipped.
function backup_lower!(t::SarsopTree{F}, n::Int) where {F}
    γ = t.m.discount
    lowest = refresh_lower!(t, n)
    abest, qbest = 0, typemin(F)
    @inbounds for (a, q) in enumerate(actions_of(t, n))
        t.q_upper[q] < lowest && continue
        acc = zero(F)
        for e in t.q_first[q]:t.q_last[q]
            acc += t.e_prob[e] * refresh_lower!(t, t.e_child[e])
        end
        v = t.q_reward[q] + γ * acc
        t.q_lower[q] = v
        if v > qbest
            abest, qbest = a, v
        end
    end
    (abest == 0 || !improves(qbest, t.lower[n])) && return nothing
    α = round_down!(t, alpha_backup!(t, n, abest))
    v = belief_dot(t.beliefs[n], α)
    improves(v, t.lower[n]) || return nothing
    id = push_alpha!(t, α, abest)
    t.lower[n] = v
    t.lb_id[n] = id
    t.lb_pos[n] = t.nalpha
    t.lb_check[n] = t.prunes
    t.lb_seen[n] = id
    t.cert[n] = id
    return nothing
end

# α rounded down to the storage precision, in place: the value it is stored with
function round_down!(::SarsopTree{F,M,B,Tα}, α::Vector{F}) where {F,M,B,Tα}
    @inbounds for s in eachindex(α)
        α[s] = F(Tα(α[s], RoundDown))
    end
    return α
end

# α(s) = R(s, a) + γ Σ_s′ T(s′ | s, a) Σ_o Z(o | s′, a) α_o(s′), with α_o the best vector at the
# child of observation o, or at the node itself for observations the node's belief cannot produce;
# written into `t.αnew`. Expects the node and its children of action a refreshed.
function alpha_backup!(t::SarsopTree{F}, n::Int, a::Int) where {F}
    m, At = t.m, t.At
    q = first(actions_of(t, n)) + a - 1
    g, omap = t.g, t.omap
    default = t.lb_pos[n]
    Za = m.obs[a]
    @inbounds begin
        edges = t.q_first[q]:t.q_last[q]
        for e in edges
            omap[t.e_obs[e]] = e
        end
        for s′ in eachindex(g)
            os, z = nzcol(Za, s′)
            acc = zero(F)
            for k in eachindex(os, z)
                zk = z[k]
                iszero(zk) && continue
                e = omap[os[k]]
                row = e == 0 ? default : t.lb_pos[t.e_child[e]]
                acc += zk * At[row, s′]
            end
            g[s′] = acc
        end
        for e in edges
            omap[t.e_obs[e]] = 0
        end
    end
    α = t.αnew
    mul!(α, transpose(m.trans[a]), g)
    γ = m.discount
    @inbounds for s in eachindex(α)
        α[s] = m.reward[s, a] + γ * α[s]
    end
    return α
end

## upper bound

# does a point of the sawtooth other than i, and not marked `gone`, bound the value at point i's
# belief by `target` or less? (Out of reach: points that cannot get there even with ratio 1.)
function bounded_by_others(U::Sawtooth{F}, masks::Vector{UInt64}, i::Int, gone::BitVector,
                           target::F) where {F}
    b = U.beliefs[i]
    outside = ~masks[i]
    base = belief_dot(b, U.corners)
    idx, p = support(b)
    @inbounds for k in eachindex(idx, p)
        U.scratch[idx[k]] = p[k]
    end
    found = false
    @inbounds for j in eachindex(U.beliefs)
        (j == i || gone[j]) && continue
        gap = U.gaps[j]
        (base + gap > target || masks[j] & outside != 0) && continue
        if base + sawtooth_ratio(U.scratch, U.beliefs[j]) * gap <= target
            found = true
            break
        end
    end
    @inbounds for k in eachindex(idx, p)
        U.scratch[idx[k]] = zero(F)
    end
    return found
end

# the upper bound from the corners (and the fast informed bound's vectors) alone
function cheap_upper(t::SarsopTree{F}, b) where {F}
    v = belief_dot(b, t.U.corners)
    if t.use_fib
        u = typemin(F)
        for a in axes(t.fibα, 2)
            u = max(u, belief_dot(b, view(t.fibα, :, a)))
        end
        v = min(v, u)
    end
    return v
end

# Bring node c's upper bound up to date with the sawtooth points added since it last looked (all
# points if a corner value changed since). Its cached value stays a bound when points are pruned.
function fresh_upper!(t::SarsopTree{F}, c::Int) where {F}
    @inbounds begin
        U = t.U
        b = t.beliefs[c]
        v = t.upper[c]
        from = 1
        if t.ub_corners[c] == t.corner_version
            (isempty(t.point_id) || t.ub_seen[c] >= t.point_id[end]) && return v
            from = searchsortedfirst(t.point_id, t.ub_seen[c] + 1)
        else
            v = min(v, cheap_upper(t, b))
        end
        if from <= length(U.beliefs)
            base = belief_dot(b, U.corners)
            idx, p = support(b)
            for k in eachindex(idx, p)
                U.scratch[idx[k]] = p[k]
            end
            outside = ~support_mask(b)
            for i in from:length(U.beliefs)
                gap = U.gaps[i]
                (base + gap >= v || t.point_mask[i] & outside != 0) && continue
                v = min(v, base + sawtooth_ratio(U.scratch, U.beliefs[i], (v - base) / gap) * gap)
            end
            for k in eachindex(idx, p)
                U.scratch[idx[k]] = zero(F)
            end
        end
        t.ub_seen[c] = isempty(t.point_id) ? 0 : t.point_id[end]
        t.ub_corners[c] = t.corner_version
        t.upper[c] = max(v, t.lower[c])
        return t.upper[c]
    end
end

# A belief's support as a bit set of the states modulo 64: a point's ratio at b is zero when its
# mask has bits outside b's.
function support_mask(b)
    idx, p = support(b)
    mask = UInt64(0)
    @inbounds for k in eachindex(idx, p)
        iszero(p[k]) || (mask |= UInt64(1) << ((idx[k] - 1) & 63))
    end
    return mask
end

# the single state of a point-mass belief, or 0
function point_mass(b)
    idx, p = support(b)
    s = 0
    @inbounds for k in eachindex(idx, p)
        iszero(p[k]) && continue
        s == 0 || return 0
        s = idx[k]
    end
    return s
end

function add_upper!(t::SarsopTree{F,M,B}, b::B, v::F) where {F,M,B}
    U = t.U
    s = point_mass(b)
    if s != 0
        v < U.corners[s] || return nothing
        U.corners[s] = v
        t.corner_version += 1
        for i in eachindex(U.beliefs)
            U.gaps[i] = U.values[i] - belief_dot(U.beliefs[i], U.corners)
        end
        return nothing
    end
    if add_point!(U, b, v)
        push!(t.point_id, t.next_point)
        push!(t.point_mask, support_mask(b))
        t.next_point += 1
    end
    return nothing
end

# Upper backup (APPL's cached version): recompute the action with the best cached Q̄ until the best
# action is one already recomputed. Cached Q̄ only ever overestimate, so the result is the bound
# a full backup would give.
function backup_upper!(t::SarsopTree{F}, n::Int) where {F}
    γ = t.m.discount
    qs = actions_of(t, n)
    fill!(t.updated, false)
    abest = 0
    @inbounds while true
        abest, qbest = 0, typemin(F)
        for (a, q) in enumerate(qs)
            if t.q_upper[q] > qbest
                abest, qbest = a, t.q_upper[q]
            end
        end
        (abest == 0 || t.updated[abest]) && break
        q = qs[abest]
        acc = zero(F)
        for e in t.q_first[q]:t.q_last[q]
            acc += t.e_prob[e] * fresh_upper!(t, t.e_child[e])
        end
        t.q_upper[q] = min(t.q_upper[q], t.q_reward[q] + γ * acc)
        t.updated[abest] = true
    end
    abest == 0 && (abest = 1)
    @inbounds begin
        t.ub_action[n] = abest
        v = t.q_upper[qs[abest]]
        if v < t.upper[n]
            t.upper[n] = max(v, t.lower[n])
            add_upper!(t, t.beliefs[n], v)
        end
    end
    return nothing
end

## the graph

# all actions' observation branches of a fringe node, with the children's bounds
function expand!(t::SarsopTree{F}, n::Int) where {F}
    m, γ = t.m, t.m.discount
    b = t.beliefs[n]
    t.first_action[n] = length(t.q_reward) + 1
    for a in 1:nactions(m)
        r = expected_reward(m, b, a)
        lo, hi = r, r
        e0 = length(t.e_prob) + 1
        for (o, p, b′) in branches(t.ws, m, b, a)
            c = node!(t, b′)
            push!(t.e_prob, p)
            push!(t.e_obs, o)
            push!(t.e_child, c)
            lo += γ * p * t.lower[c]
            hi += γ * p * t.upper[c]
        end
        push!(t.q_reward, r)
        push!(t.q_lower, lo)
        push!(t.q_upper, hi)
        push!(t.q_first, e0)
        push!(t.q_last, length(t.e_prob))
    end
    return nothing
end

function backup!(t::SarsopTree, n::Int)
    isfringe(t, n) && expand!(t, n)
    backup_lower!(t, n)
    backup_upper!(t, n)
    t.backups += 1
    return nothing
end

## value prediction (APPL's BinManager)

function entropy2(b)
    idx, p = support(b)
    h = zero(eltype(p))
    @inbounds for k in eachindex(idx, p)
        x = p[k]
        x > 0 && (h -= x * log2(x))
    end
    return h
end

bin_index(x, width, n) = iszero(width) ? 0 : clamp(floor(Int, x / width), 0, n - 1)

function update_bins!(t::SarsopTree{F}, n::Int) where {F}
    @inbounds begin
        lo, hi = t.lower[n], t.upper[n]
        if t.bins[1].key[n] == 0
            H = entropy2(t.beliefs[n])
            for L in t.bins
                i = bin_index(hi - t.bin_lowest, L.ub_width, L.n)
                j = bin_index(H, L.ent_width, L.n)
                key = i + L.n * j + 1
                L.key[n] = key
                if L.count[key] == 0
                    L.prev_err[n] = (hi - lo)^2
                    L.err[key] = L.prev_err[n]
                else
                    L.prev_err[n] = (L.value[key] - lo)^2
                    L.err[key] += L.prev_err[n]
                end
                L.value[key] = (L.value[key] * L.count[key] + lo) / (L.count[key] + 1)
                L.count[key] += 1
            end
        else
            for L in t.bins
                key = L.key[n]
                if L.count[key] == 1
                    L.prev_err[n] = (hi - lo)^2
                    L.err[key] = L.prev_err[n]
                else
                    L.err[key] -= L.prev_err[n]
                    L.prev_err[n] = (L.value[key] - lo)^2
                    L.err[key] += L.prev_err[n]
                end
                L.value[key] = (L.value[key] * L.count[key] + lo - t.bin_prev[n]) / L.count[key]
            end
        end
        t.bin_prev[n] = lo
    end
    return nothing
end

# the predicted optimal value at node n: the mean lower bound of the bin (of the level with the
# smaller error) that n falls in, clamped to n's bounds; n's upper bound while n's bin is new
function predict(t::SarsopTree{F}, n::Int) where {F}
    @inbounds begin
        lo, hi = t.lower[n], t.upper[n]
        L1 = t.bins[1]
        (L1.key[n] == 0 || L1.count[L1.key[n]] == 1) && return hi
        v, err = zero(F), typemax(F)
        for L in t.bins
            key = L.key[n]
            if L.err[key] + 1e-10 < err
                v, err = L.value[key], L.err[key]
            end
        end
        v > hi + 1e-10 && return hi
        v + 1e-10 < lo && return lo
        return v
    end
end

## sampling

# One trial from root r (APPL's SampleBP): descend along the best upper-bound action and the
# observation with the largest weighted excess gap, backing up each new node, while either the
# predicted value of the child would raise the lower bound or the upper bound lies above its
# target; then back up the path from the deepest node to the root. False if the deadline passed.
function trial!(t::SarsopTree{F}, r::Int, epsilon::F, kappa::F, deadline) where {F}
    γ = t.m.discount
    path = t.path
    empty!(path)
    n, depth = r, 0
    ε = (t.upper[r] - t.lower[r]) * epsilon
    target_ub = t.lower[r]
    target_lb = typemin(F)
    @inbounds while true
        update_bins!(t, n)
        lo, hi = t.lower[n], t.upper[n]
        scale = γ^(-depth)
        hi - lo <= kappa * ε * scale && break
        expected = ε * scale
        excess = hi - lo - expected
        cur_ub = max(target_ub, lo + expected)
        q = first(actions_of(t, n)) + t.ub_action[n] - 1
        # the observation with the largest weighted excess gap
        ebest, wbest = 0, typemin(F)
        next = expected / γ
        for e in t.q_first[q]:t.q_last[q]
            c = t.e_child[e]
            w = t.e_prob[e] * (t.upper[c] - t.lower[c] - next)
            if w > wbest
                ebest, wbest = e, w
            end
        end
        ebest == 0 && break
        c, pc = t.e_child[ebest], t.e_prob[ebest]
        lo_rest, hi_rest = zero(F), zero(F)
        for e in t.q_first[q]:t.q_last[q]
            e == ebest && continue
            lo_rest += t.e_prob[e] * t.lower[t.e_child[e]]
            hi_rest += t.e_prob[e] * t.upper[t.e_child[e]]
        end
        R = t.q_reward[q]
        # would the predicted value of the child raise the lower bound?
        qmax = typemin(F)
        for q′ in actions_of(t, n)
            qmax = max(qmax, t.q_lower[q′])
        end
        cur_lb = depth == 0 ? qmax : max(qmax, target_lb)
        predicted = R + γ * (lo_rest + pc * predict(t, c))
        target_lb = ((cur_lb - R) / γ - lo_rest) / pc
        (predicted > cur_lb || (excess > 0 && t.q_upper[q] > cur_ub)) || break
        fresh_upper!(t, c)
        target_ub = ((cur_ub - R) / γ - hi_rest) / pc
        push!(path, n)
        n, depth = c, depth + 1
        expired(deadline) && return false
        backup!(t, n)
    end
    t.trials += 1
    for i in reverse(eachindex(path))
        expired(deadline) && return false
        backup!(t, path[i])
    end
    return true
end

## pruning

# Mark the nodes reachable from the roots through actions not pruned (Q̄ ≥ V̲ - ε), then keep the
# alpha vectors that are best at one of those nodes, at a corner of the simplex, or that a node
# keeps because the new best vector beats it there by less than δ in distance to their
# intersection (the δ-dominance of the paper).
function prune_alphas!(t::SarsopTree{F}, roots::Vector{Int}, delta::F, deadline; force::Bool=false) where {F}
    K = t.nalpha
    keep = t.keep
    stack = t.stack
    if !t.prune_active
        force || K > max(t.last_prune_alphas + 10, floor(Int, 1.1 * t.last_prune_alphas)) || return nothing
        t.prune_active = true
        t.prune_first_id = t.next_id
        t.epoch += 1
        resize!(keep, K)
        fill!(keep, false)
        empty!(stack)
        for r in roots
            if t.visit[r] != t.epoch
                t.visit[r] = t.epoch
                push!(stack, r)
            end
        end
    else
        # resuming: the vectors added since are decided when the walk ends
        n0 = length(keep)
        resize!(keep, K)
        fill!(view(keep, n0+1:K), false)
    end
    @inbounds while !isempty(stack)
        n = pop!(stack)
        isfringe(t, n) && continue
        refresh_lower!(t, n)
        keep_alpha!(t, n, delta)
        lowest = t.lower[n] - F(SARSOP_NULLIFY_EPS)
        for q in actions_of(t, n)
            t.q_upper[q] < lowest && continue
            for e in t.q_first[q]:t.q_last[q]
                c = t.e_child[e]
                if t.visit[c] != t.epoch
                    t.visit[c] = t.epoch
                    push!(stack, c)
                end
            end
        end
        expired(deadline) && return nothing       # at least one node a call; the walk resumes next time
    end
    # the vectors added during the walk stay if a walked node uses one, as its bound or its
    # certificate (a node walked earlier can only have switched to one of these)
    @inbounds for n in eachindex(t.lb_id)
        t.visit[n] == t.epoch || continue
        for id in (t.lb_id[n], t.cert[n])
            id >= t.prune_first_id || continue
            k = position_of(t, id)
            k > 0 && (keep[k] = true)
        end
    end
    At = t.At
    @inbounds for s in axes(At, 2)
        kbest, vbest = 1, At[1, s]
        for k in 2:K
            if At[k, s] > vbest
                kbest, vbest = k, At[k, s]
            end
        end
        keep[kbest] = true
    end
    @inbounds for s in axes(At, 2)
        j = 0
        for k in 1:K
            keep[k] || continue
            j += 1
            At[j, s] = At[k, s]
        end
    end
    keepat!(t.alpha_action, keep)
    keepat!(t.alpha_id, keep)
    t.nalpha = length(t.alpha_id)
    t.prune_active = false
    t.prunes += 1
    t.last_prune_alphas = t.nalpha
    return nothing
end


function keep_alpha!(t::SarsopTree{F}, n::Int, delta::F) where {F}
    @inbounds begin
        kb = t.lb_pos[n]
        t.keep[kb] = true
        t.cert[n] == t.lb_id[n] && return nothing
        kc = t.cert[n] == 0 ? 0 : position_of(t, t.cert[n])
        if kc == 0
            t.cert[n] = t.lb_id[n]
            return nothing
        end
        At = t.At
        idx, p = support(t.beliefs[n])
        vc = zero(F)
        for j in eachindex(idx, p)
            vc += p[j] * At[kc, idx[j]]
        end
        gain = t.lower[n] - vc
        # the new vector takes over the certificate if it beats the old by more than δ in distance
        # to their intersection, gain / ‖Δα‖ > δ; the squared distance only grows, so the sum stops
        # once it shows the old vector stays
        bound = gain^2 / delta^2
        dist2 = zero(F)
        stays = iszero(gain)       # gain^2 > δ^2 ⋅ dist2 fails at once (and gain^2 / δ^2 may be 0 / 0)
        if !stays
            for s in axes(At, 2)
                dist2 += (At[kb, s] - At[kc, s])^2
                if dist2 >= bound
                    stays = true
                    break
                end
            end
        end
        if stays
            t.keep[kc] = true
        else
            t.cert[n] = t.lb_id[n]
        end
    end
    return nothing
end

# APPL's PruneBeliefValuePair: once their number has grown by a tenth, drop the points of the
# sawtooth that the others already bound as low
function prune_points!(t::SarsopTree{F}, deadline) where {F}
    U = t.U
    P = length(U.beliefs)
    t.point_cursor > 1 || P > max(t.last_prune_points + 10, floor(Int, 1.1 * t.last_prune_points)) ||
        return nothing
    gone = falses(P)
    i = t.point_cursor
    while i <= P
        gone[i] = bounded_by_others(U, t.point_mask, i, gone, U.values[i] + F(1e-10))
        i += 1
        (i - t.point_cursor) % 64 == 0 && expired(deadline) && break
    end
    # a prune cut short resumes at the next point next time
    t.point_cursor = i > P ? 1 : i - count(view(gone, 1:i-1))
    keep = .!gone
    keepat!(U.beliefs, keep)
    keepat!(U.values, keep)
    keepat!(U.gaps, keep)
    keepat!(t.point_id, keep)
    keepat!(t.point_mask, keep)
    t.last_prune_points = length(U.beliefs)
    return nothing
end

## the solver

function record!(trace::Vector{NTuple{3,Float64}}, t::SarsopTree, roots::Vector{Int}, seconds::Float64)
    lo, hi = 0.0, 0.0
    for r in roots
        lo += Float64(t.lower[r])
        hi += Float64(t.upper[r])
    end
    push!(trace, (seconds, lo / length(roots), hi / length(roots)))
    return nothing
end

precision_of(::Type{T}) where {T<:AbstractFloat} = Base.precision(T)

# has the mean lower bound risen by less than `tol` over the last `window` seconds?
function stagnated(trace::Vector{NTuple{3,Float64}}, window::Float64, tol::Float64)
    isfinite(window) || return false
    now, lo, _ = trace[end]
    now >= window || return false
    for i in reverse(eachindex(trace))
        ti, li, _ = trace[i]
        ti <= now - window && return lo - li < tol
    end
    return false
end

"""
    solve_sarsop(m; roots=[initial_belief(m)], precision=1e-3, max_time=Inf, max_trials=typemax(Int),
                 epsilon=0.5, kappa=0.5, delta=0.1, bound_tol=precision/100, fib_upper=true,
                 stagnation_window=Inf, stagnation_tol=0.0, relative_precision=0.0, stall_tolerance=0.0,
                 snapshot_seconds=Float64[], snapshot_trials=Int[], replay=nothing,
                 prune_share=0.1, final_prune=true,
                 interrupted=() -> false, alpha_storage=Float32) -> OfflineSolution

SARSOP (Kurniawati, Hsu and Lee, 2008) from the starting beliefs `roots`, which share one belief
graph and one set of alpha vectors. Trials start from the root with the widest gap; the solve
stops when every root's gap is below `precision`, after `max_time` seconds (initial bounds
included) or `max_trials` trials, with a finite `stagnation_window` once the mean lower
bound over the roots has risen by less than `stagnation_tol` in the last `stagnation_window`
seconds, when one of the tests `relative_precision` and `stall_tolerance` holds (see
[`Convergence`](@ref)), or when `interrupted()`, checked every tenth of a second, returns true.
The solution holds copies of the policy taken at `snapshot_seconds` and after `snapshot_trials`
trials (see [`Snapshots`](@ref)).

Each trial aims to shrink the root's gap by the factor `epsilon` and stops descending where a
node's gap is below `kappa` times its share of that target. `delta` is the initial δ-dominance distance
under which a superseded alpha vector is kept for a belief it used to be best at; it halves with
every completed pruning, as APPL's does. The initial bounds (blind below, the fast informed bound
above) iterate until they change by less than `bound_tol`; they are bounds at any tolerance. With
`fib_upper` the upper bound at a belief is also bounded by the fast informed bound's vectors,
not only by the sawtooth over their corner values.

Pruning gets `prune_share` of the time (APPL's tenth), so on a model with many beliefs a pruning
can take several turns while new vectors arrive. With `final_prune` the vectors are pruned
completely, with no time limit, before the solution and each snapshot are taken: what is kept are
the vectors that are best at a belief of the graph or at a corner, and those that δ-dominance keeps
(δ by then very small). The bounds at the roots do not change; the policy has fewer vectors, which
is what rolling it out costs.

The prunings' time share and the last trial stopping when the time is up make a solve depend
on the clock. The solution's `replay` log (a [`ReplayLog`](@ref)) records where; passed back as
`replay`, it repeats the solve exactly, without the clock (`max_time` and `max_trials` are then
ignored, and so are `stagnation_window` and `stall_tolerance`, which time the solve).

The alpha vectors are stored as `alpha_storage`, each entry rounded down, so that they stay lower
bounds; all arithmetic is in the model's precision. Float32 halves the memory, which on models with
many states is mostly the alpha vectors (78732 states: 315 kB a vector), at a resolution of about
`6e-8` times the values, far below the usual `precision`. It must not be wider than the model's type.
"""
function solve_sarsop(m::TabularPOMDP{F}; roots::AbstractVector=[initial_belief(m)], precision::Real=1e-3,
                      max_time::Real=Inf, max_trials::Integer=typemax(Int), epsilon::Real=0.5,
                      kappa::Real=0.5, delta::Real=0.1, bound_tol::Real=precision / 100, fib_upper::Bool=true,
                      stagnation_window::Real=Inf, stagnation_tol::Real=0.0,
                      relative_precision::Real=0.0, stall_tolerance::Real=0.0,
                      snapshot_seconds::AbstractVector{<:Real}=Float64[],
                      snapshot_trials::AbstractVector{<:Integer}=Int[],
                      replay::Union{Nothing,ReplayLog}=nothing, prune_share::Real=0.1, final_prune::Bool=true,
                      interrupted=Returns(false), alpha_storage::Type{A}=Float32) where {F,A<:AbstractFloat}
    isempty(roots) && throw(ArgumentError("give at least one root belief"))
    0 <= prune_share <= 1 || throw(ArgumentError("prune_share must be in [0, 1]"))
    precision_of(A) <= precision_of(F) ||
        throw(ArgumentError("alpha_storage $A is wider than the model's $F"))
    B = belieftype(m)
    rootb = B[convert(B, b) for b in roots]
    if replay !== nothing
        max_time, max_trials, stagnation_window, stall_tolerance = Inf, typemax(Int), Inf, 0.0
    end
    return solve_sarsop(m, rootb, F(precision), Float64(max_time), Int(max_trials), F(epsilon), F(kappa),
                        F(delta), F(bound_tol), fib_upper, Float64(stagnation_window), Float64(stagnation_tol),
                        Convergence(; relative_precision, stall_tolerance),
                        Snapshots{F}(snapshot_seconds, snapshot_trials), replay, Float64(prune_share), final_prune,
                        interrupted, A)
end

function solve_sarsop(m::TabularPOMDP{F,M}, rootb::Vector{B}, precision::F, max_time::Float64,
                      max_trials::Int, epsilon::F, kappa::F, delta::F, bound_tol::F, fib_upper::Bool,
                      stagnation_window::Float64, stagnation_tol::Float64, tests::Convergence,
                      snapshots::Snapshots{F}, replay::Union{Nothing,ReplayLog}, prune_share::Float64,
                      final_prune::Bool, interrupted::I, ::Type{Tα}) where {F,M,B,I,Tα}
    deadline = Deadline(max_time)
    t = SarsopTree(m, blind(m; tol=bound_tol), fib(m; tol=bound_tol), fib_upper, Tα)
    roots = Int[node!(t, b) for b in rootb]
    trace = NTuple{3,Float64}[]
    prunes = Int[]             # the replay log's entries, as they come
    full_prunes = Int[]        # the trials (counted as started) after which a complete prune ran
    started, last_stop = 0, 0
    for r in roots
        isfringe(t, r) && backup!(t, r)
    end
    record!(trace, t, roots, elapsed(deadline))
    last_record = elapsed(deadline)
    stop_reason = :max_time
    while true
        # the root with the widest gap; roots' lower bounds also rise from vectors found elsewhere
        r, gap, lo, hi = 0, zero(F), 0.0, 0.0
        for root in roots
            refresh_lower!(t, root)
            g = t.upper[root] - t.lower[root]
            if g > gap
                r, gap = root, g
            end
            lo += Float64(t.lower[root])
            hi += Float64(t.upper[root])
        end
        if gap < precision
            stop_reason = :precision
            break
        end
        if relatively_precise(tests, lo / length(roots), hi / length(roots))
            stop_reason = :relative_precision
            break
        end
        if t.trials >= max_trials || (replay !== nothing && started == replay.trials)
            stop_reason = :max_trials
            break
        end
        expired(deadline) && break
        started += 1
        # the trial's checks of the time are counted, so that where the last one stopped is logged
        budget = replay === nothing || started < replay.trials ? Slice(deadline) :
                 Slice(deadline, replay.last_trial_stop)
        done = trial!(t, r, epsilon, kappa, budget)
        last_stop = budget.stopped
        if t.backups >= t.next_prune
            t.next_prune = t.backups + SARSOP_PRUNE_INTERVAL
            # -1: no pruning this time; else the check at which the pruning's slice ran out, 0 if none
            slice = if replay === nothing
                now = elapsed(deadline)
                # a pruning stops when its share of the time, or the solve's, runs out
                t.prune_seconds <= prune_share * now ?
                    Slice(Deadline(max(0.0, min(max_time - now, max(0.01, prune_share * now - t.prune_seconds))))) :
                    nothing
            else
                i = length(prunes) + 1
                i <= length(replay.prunes) && replay.prunes[i] >= 0 ? Slice(Deadline(Inf), replay.prunes[i]) : nothing
            end
            if slice === nothing
                push!(prunes, -1)
            else
                t0 = time_ns()
                # APPL halves δ after a pruning when few vectors that are best somewhere lack a
                # certificate (SARSOPPrune::updateDeltaVersion2); as it never records which
                # vectors are best, it halves δ after every pruning, and so do we
                prune_alphas!(t, roots, ldexp(delta, -t.prunes), slice)
                prune_points!(t, slice)
                t.prune_seconds += (time_ns() - t0) / 1e9
                push!(prunes, slice.stopped)
            end
        end
        now = elapsed(deadline)
        # a snapshot is pruned completely first; that prune changes the solve, so a replay repeats
        # it where the log says, whatever snapshots the replay asks for
        snap = due(snapshots, t.trials, now)
        full = replay === nothing ? final_prune && snap :
               length(full_prunes) < length(replay.full_prunes) && replay.full_prunes[length(full_prunes)+1] == started
        if full
            prune_completely!(t, roots, delta)
            push!(full_prunes, started)
        end
        snap && keep!(snapshots, alpha_vectors(t), t.trials, now)
        if now - last_record >= 0.1 || !done
            record!(trace, t, roots, now)
            last_record = now
            if stagnated(trace, stagnation_window, stagnation_tol)
                stop_reason = :stagnated
                break
            end
            if stalled(tests, trace)
                stop_reason = :stalled
                break
            end
            if interrupted()
                stop_reason = :interrupted
                break
            end
        end
        if !done      # out of time, or a replay at the end of the original's last trial
            replay === nothing || (stop_reason = :max_trials)
            break
        end
    end
    final_prune && prune_completely!(t, roots, delta)
    for r in roots
        refresh_lower!(t, r)
    end
    record!(trace, t, roots, elapsed(deadline))
    return OfflineSolution{F,B}(alpha_vectors(t), t.U, rootb, t.lower[roots], t.upper[roots], trace, t.trials,
                                t.backups, elapsed(deadline), stop_reason === :precision, stop_reason,
                                snapshots.taken, ReplayLog(started, last_stop, prunes, full_prunes))
end

# A pruning with no time limit: finish a walk under way (it decides only the vectors it saw), then
# walk the whole graph again. Deterministic, so a replay repeats it.
function prune_completely!(t::SarsopTree{F}, roots::Vector{Int}, delta::F) where {F}
    unlimited = Slice(Deadline(Inf))
    t.prune_active && prune_alphas!(t, roots, ldexp(delta, -t.prunes), unlimited)
    prune_alphas!(t, roots, ldexp(delta, -t.prunes), unlimited; force=true)
    return nothing
end

# the lower bound's vectors, in the model's precision
alpha_vectors(t::SarsopTree{F}) where {F} =
    AlphaVectors(Matrix{F}(transpose(view(t.At, 1:t.nalpha, :))), t.alpha_action[1:t.nalpha])
