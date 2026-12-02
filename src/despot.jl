export DESPOT, DefaultPolicy, DESPOTInfo, search

# DESPOT (Ye, Somani, Hsu and Lee, JAIR 2017), the anytime regularized version, with the semantics
# and defaults of pomdp-jax's `DESPOT` and the layout of ARDESPOT.jl and the C++ despot: the tree
# lives in flat arrays that are emptied, not freed, between searches, and each belief node holds a
# range of the shared scenario arrays rather than its own vector.

"""
    DefaultPolicy(q; tail=nothing, rollout_steps=nothing, belief=:scenarios)

A lower bound from rollouts of a default policy, as in ARDESPOT.jl and the C++ despot. From a
node, its scenarios run on with their own random numbers; the scenarios that share a history act
together, by the vectors of `q` (`AlphaVectors`, e.g. `qmdp(m)`):

- `belief=:scenarios` (ARDESPOT's `DefaultPolicyLB`): the action of the vector with the largest
  sum over the group's states.
- `belief=:majority` (the C++ `MAJORITY`): each scenario votes for the action of its state's best
  vector, the group takes the most voted.

After `rollout_steps` (default: on to the planner's `max_depth`) the rest is valued by `tail`,
lower-bound `AlphaVectors` (e.g. `blind(m)`), the best vector per group, or by 0 without a tail.

Where few scenarios share a history the policy all but sees their states, so this "lower" bound
can exceed the optimal value (on the tiger it does, as pomdp-jax found).
"""
struct DefaultPolicy{F<:AbstractFloat}
    q::AlphaVectors{F}
    tail::Union{Nothing,AlphaVectors{F}}
    rollout_steps::Int      # -1: to the planner's max_depth
    majority::Bool
end

function DefaultPolicy(q::AlphaVectors{F}; tail::Union{Nothing,AlphaVectors{F}}=nothing,
                       rollout_steps::Union{Nothing,Integer}=nothing, belief::Symbol=:scenarios) where {F}
    belief in (:scenarios, :majority) || throw(ArgumentError("belief must be :scenarios or :majority, got :$belief"))
    rollout_steps === nothing || rollout_steps >= 0 || throw(ArgumentError("rollout_steps must be at least 0"))
    return DefaultPolicy{F}(q, tail, rollout_steps === nothing ? -1 : Int(rollout_steps), belief === :majority)
end

# The tree. Belief node `b` holds the scenarios `first[b] : first[b] + n[b] - 1` of `scen_id` and
# `scen_state`; its action nodes are `child_ba[b] : child_ba[b] + A - 1` (0: not expanded), and the
# children of action node `ba` are the belief nodes `ba_start[ba] : ba_start[ba] + ba_count[ba] - 1`,
# ordered by observation. Node 1 is the root.
struct DESPOTTree{F}
    first::Vector{Int}
    n::Vector{Int}
    parent_b::Vector{Int}
    parent_ba::Vector{Int}
    delta::Vector{Int}
    mu::Vector{F}
    l::Vector{F}
    U::Vector{F}           # mean upper bound per scenario, undiscounted, for blocking
    l0::Vector{F}
    child_ba::Vector{Int}
    ba_rho::Vector{F}
    ba_rsum::Vector{F}
    ba_mu::Vector{F}
    ba_start::Vector{Int}
    ba_count::Vector{Int}
    scen_id::Vector{Int}
    scen_state::Vector{Int}
end

DESPOTTree{F}() where {F} = DESPOTTree{F}(Int[], Int[], Int[], Int[], Int[], F[], F[], F[], F[], Int[],
                                          F[], F[], F[], Int[], Int[], Int[], Int[])

# empty, keeping the capacity for the next search
function Base.empty!(t::DESPOTTree)
    empty!(t.first); empty!(t.n); empty!(t.parent_b); empty!(t.parent_ba); empty!(t.delta)
    empty!(t.mu); empty!(t.l); empty!(t.U); empty!(t.l0); empty!(t.child_ba)
    empty!(t.ba_rho); empty!(t.ba_rsum); empty!(t.ba_mu); empty!(t.ba_start); empty!(t.ba_count)
    empty!(t.scen_id); empty!(t.scen_state)
    return t
end

nnodes(t::DESPOTTree) = length(t.n)

function add_node!(t::DESPOTTree{F}, first::Int, n::Int, parent_b::Int, parent_ba::Int, delta::Int,
                   mu::F, l::F, U::F) where {F}
    push!(t.first, first); push!(t.n, n)
    push!(t.parent_b, parent_b); push!(t.parent_ba, parent_ba); push!(t.delta, delta)
    push!(t.mu, mu); push!(t.l, l); push!(t.U, U); push!(t.l0, l)
    push!(t.child_ba, 0)
    return nnodes(t)
end

# Scratch space of one search, sized for K scenarios and A actions.
struct DESPOTWorkspace{F}
    unext::Matrix{F}       # unext[i, d + 1]: scenario i's number for its transition at depth d
    uobs::Matrix{F}        # ... and for its observation
    filled::Base.RefValue{Int}   # columns 1 : filled hold this search's numbers
    cdf::Vector{F}         # the root belief's cumulative probabilities
    sp::Vector{Int}        # expansion: next states, one slice of n per action
    key::Vector{Int}       # expansion: (o - 1) * n + j - 1, sorted per slice
    nchildren::Vector{Int}
    rsum::Vector{F}
    scratch::Vector{Int}   # for sort!
    count::Vector{Int}     # scenarios per state, zero outside `touched`
    touched::Vector{Int}
    rs::Vector{Int}        # rollouts: states and scenario ids, grouped by history
    rid::Vector{Int}
    rkey::Vector{Int}
    rtmp::Vector{Int}
    rtmp2::Vector{Int}
    groups::Vector{Int}    # rollouts: group starts, then n + 1
    newgroups::Vector{Int}
    votes::Vector{Int}
    acc::Vector{F}         # alpha-vector lower bound: each vector's sum over a node's scenarios
    tvals::Vector{F}       # ... and the scenario counts of the touched states, in their order
end

function DESPOTWorkspace{F}(S::Int, A::Int, K::Int, D::Int, nalpha::Int) where {F}
    return DESPOTWorkspace{F}(zeros(F, K, D + 1), zeros(F, K, D + 1), Ref(0), F[], zeros(Int, A * K),
                              zeros(Int, A * K), zeros(Int, A), zeros(F, A), zeros(Int, K), zeros(Int, S),
                              Int[], zeros(Int, K), zeros(Int, K), zeros(Int, K), zeros(Int, K), zeros(Int, K),
                              Int[], Int[], zeros(Int, A), zeros(F, nalpha), F[])
end

"""
    DESPOTInfo{F}

What a search did: the regularized lower and upper bounds `l` and `mu` of each root action (`NaN`
if the root was not expanded), the number of `trials` and belief `nodes`, whether the node budget
stopped the search (`full`), and the `seconds` it took.
"""
struct DESPOTInfo{F}
    l::Vector{F}
    mu::Vector{F}
    trials::Int
    nodes::Int
    full::Bool
    seconds::Float64
end

"""
    DESPOT(m; lower, upper, num_scenarios=500, max_depth=90, max_trials=200, max_nodes=1 << 18,
           max_time=Inf, lambda=0.01, xi=0.95, target_gap=0, seed=0)

The anytime regularized DESPOT as an online [`Policy`](@ref): `action(p, b)` searches the tree
that `num_scenarios` scenarios (each a start state drawn from `b` and its own stream of random
numbers) induce and acts by the regularized lower bound; [`search`](@ref) also returns a
[`DESPOTInfo`](@ref).

- `upper::AlphaVectors`: a node's upper bound is the mean over its scenarios of the per-state
  maximum (e.g. `fib(m)`).
- `lower`: `AlphaVectors`, of which a node takes the single vector best for its scenarios (e.g.
  `blind(m)` or an offline solution's lower bound), or a [`DefaultPolicy`](@ref).
- A search stops after `max_trials` trials or `max_time` seconds, once the root's gap `mu - l` is
  at most `target_gap`, or when an expansion would exceed `max_nodes` belief nodes (about 100
  bytes each; a 0.1 s search on a model with 50000 states builds some 40000).
- `lambda` regularizes (a cost per action node), `xi` sets the target reduction of the gap.
"""
mutable struct DESPOT{F<:AbstractFloat,M<:AbstractMatrix{F},L<:Union{AlphaVectors{F},DefaultPolicy{F}}} <: Policy
    const model::TabularPOMDP{F,M}
    const lower::L
    const upper::AlphaVectors{F}
    const upper_state::Vector{F}   # max_k upper(s, k)
    const votes::Vector{Int}       # majority default policy: the action of each state's best q vector
    const lowerT::Matrix{F}        # an alpha-vector lower bound's vectors as rows (0 × 0 otherwise)
    const num_scenarios::Int
    const max_depth::Int
    const max_trials::Int
    const max_nodes::Int
    const max_time::Float64
    const lambda::F
    const xi::F
    const target_gap::F
    const powers::Vector{F}        # discount^d at d + 1, for d = 0 : max_depth + 1
    const tree::DESPOTTree{F}
    const work::DESPOTWorkspace{F}
    rng::Xoshiro
end

function DESPOT(m::TabularPOMDP{F,M}; lower::Union{AlphaVectors{F},DefaultPolicy{F}}, upper::AlphaVectors{F},
                num_scenarios::Integer=500, max_depth::Integer=90, max_trials::Integer=200,
                max_nodes::Integer=1 << 18, max_time::Real=Inf, lambda::Real=0.01, xi::Real=0.95,
                target_gap::Real=0, seed::Integer=0) where {F,M}
    num_scenarios >= 1 || throw(ArgumentError("num_scenarios must be at least 1"))
    max_depth >= 1 || throw(ArgumentError("max_depth must be at least 1"))
    max_trials >= 1 || throw(ArgumentError("max_trials must be at least 1"))
    max_nodes >= 1 || throw(ArgumentError("max_nodes must be at least 1"))
    S, A = nstates(m), nactions(m)
    check_bound(upper, S, A, "upper")
    votes = Int[]
    if lower isa AlphaVectors{F}
        check_bound(lower, S, A, "lower")
    else
        check_bound(lower.q, S, A, "q")
        tail = lower.tail
        tail === nothing || check_bound(tail, S, A, "tail")
        votes = [lower.q.actions[best_column(lower.q.alphas, s)] for s in 1:S]
    end
    upper_state = vec(maximum(upper.alphas; dims=2))
    lowerT = lower isa AlphaVectors{F} ? Matrix{F}(transpose(lower.alphas)) : Matrix{F}(undef, 0, 0)
    powers = [m.discount^d for d in 0:max_depth+1]
    K, D = Int(num_scenarios), Int(max_depth)
    return DESPOT(m, lower, upper, upper_state, votes, lowerT, K, D, Int(max_trials), Int(max_nodes),
                  Float64(max_time), F(lambda), F(xi), F(target_gap), powers, DESPOTTree{F}(),
                  DESPOTWorkspace{F}(S, A, K, D, size(lowerT, 1)), Xoshiro(seed))
end

function check_bound(V::AlphaVectors, S::Int, A::Int, what::String)
    size(V.alphas, 1) == S || throw(DimensionMismatch("the $what bound must have one row per state"))
    all(a -> 1 <= a <= A, V.actions) || throw(ArgumentError("the $what bound's actions must be in 1:$A"))
    return nothing
end

@inline function best_column(alphas::Matrix, s::Int)
    kbest = 1
    @inbounds for k in 2:size(alphas, 2)
        alphas[s, k] > alphas[s, kbest] && (kbest = k)
    end
    return kbest
end

function fork(p::DESPOT{F}, seed::Integer) where {F}
    S, A = nstates(p.model), nactions(p.model)
    return DESPOT(p.model, p.lower, p.upper, p.upper_state, p.votes, p.lowerT, p.num_scenarios, p.max_depth,
                  p.max_trials, p.max_nodes, p.max_time, p.lambda, p.xi, p.target_gap, p.powers, DESPOTTree{F}(),
                  DESPOTWorkspace{F}(S, A, p.num_scenarios, p.max_depth, size(p.lowerT, 1)), Xoshiro(seed))
end

action(p::DESPOT, b) = search(p, b)[1]

"""
    search(p::DESPOT, b) -> (action, info::DESPOTInfo)

Build the DESPOT from belief `b` and choose the action with the largest regularized lower bound
(without a tree, the lower bound's own choice for the root's scenarios).
"""
function search(p::DESPOT{F}, b) where {F}
    deadline = Deadline(p.max_time)
    t, A, K = p.tree, nactions(p.model), p.num_scenarios
    empty!(t)
    p.work.filled[] = 0
    sample_root!(p, b)
    lo, up = node_sums(p, 1, K, 0)
    L0, U0 = lo / K, up / K
    add_node!(t, 1, K, 0, 0, 0, max(L0, U0 - p.lambda), L0, U0)
    full = false
    trials = 0
    while t.mu[1] - t.l[1] > p.target_gap && trials < p.max_trials && !full && !expired(deadline)
        leaf, full = explore!(p)
        backup!(p, leaf)
        trials += 1
    end
    if t.child_ba[1] == 0
        return fallback_action(p), DESPOTInfo{F}(fill(F(NaN), A), fill(F(NaN), A), trials, nnodes(t), full,
                                                 elapsed(deadline))
    end
    la, mua = zeros(F, A), zeros(F, A)
    for a in 1:A
        ba = t.child_ba[1] + a - 1
        la[a] = t.ba_rho[ba] + child_sum(t, t.l, ba)
        mua[a] = t.ba_mu[ba]
    end
    return argmax(la), DESPOTInfo{F}(la, mua, trials, nnodes(t), full, elapsed(deadline))
end

# K root states drawn from b into the shared scenario arrays
function sample_root!(p::DESPOT{F}, b) where {F}
    t, w, rng = p.tree, p.work, p.rng
    idx, prob = support(b)
    resize!(w.cdf, length(prob))
    acc = zero(F)
    lastnz = 0
    @inbounds for k in eachindex(prob)
        acc += prob[k]
        w.cdf[k] = acc
        iszero(prob[k]) || (lastnz = k)
    end
    lastnz > 0 || throw(ArgumentError("the belief has no support"))
    @inbounds for i in 1:p.num_scenarios
        k = min(searchsortedlast(w.cdf, rand(rng, F)) + 1, lastnz)
        push!(t.scen_id, i)
        push!(t.scen_state, idx[k])
    end
    return nothing
end

# draw the random numbers of the depths up to d, if not drawn yet in this search
@inline function ensure_depth!(p::DESPOT, d::Int)
    w = p.work
    f = w.filled[]
    d < f && return nothing
    for j in f+1:d+1
        rand!(p.rng, view(w.unext, :, j))
        rand!(p.rng, view(w.uobs, :, j))
    end
    w.filled[] = d + 1
    return nothing
end

# Scenarios ids[j] step from states[j] under a at depth d, as fixed by their random numbers: the
# successors go to sp (which may be states itself), the observations to key as (o - 1) n + j - 1;
# returns the summed reward. All successors first, then all observations: the draws of different
# scenarios are independent, and two passes let their cache misses overlap.
function scenario_steps!(sp, key, p::DESPOT{F}, states, ids, a::Int, d::Int, n::Int) where {F}
    m, w = p.model, p.work
    r = zero(F)
    @inbounds for j in eachindex(sp, states, ids)
        s = states[j]
        r += m.reward[s, a]
        sp[j] = sample_successor(m, s, a, w.unext[ids[j], d+1])
    end
    @inbounds for j in eachindex(sp, key, ids)
        o = sample_observation(m, a, sp[j], w.uobs[ids[j], d+1])
        key[j] = (o - 1) * n + (j - 1)
    end
    return r
end

# (lower sum, upper sum) over the scenarios first : first + n - 1 of a node at depth `delta`,
# undiscounted and not normalized
function node_sums(p::DESPOT{F}, first::Int, n::Int, delta::Int) where {F}
    t, w = p.tree, p.work
    up = zero(F)
    @inbounds for j in first:first+n-1
        s = t.scen_state[j]
        up += p.upper_state[s]
        iszero(w.count[s]) && push!(w.touched, s)
        w.count[s] += 1
    end
    lo = lower_sum(p, p.lower, first, n, delta)
    @inbounds for s in w.touched
        w.count[s] = 0
    end
    empty!(w.touched)
    return lo, up
end

# alpha vectors: the best single vector for the node's states (counted by node_sums), all vectors
# at once along the rows of `lowerT`
function lower_sum(p::DESPOT{F}, ::AlphaVectors{F}, ::Int, ::Int, ::Int) where {F}
    w, At = p.work, p.lowerT
    resize!(w.tvals, length(w.touched))
    @inbounds for (j, s) in enumerate(w.touched)
        w.tvals[j] = w.count[s]
    end
    rowvalues!(w.acc, At, 1:size(At, 1), w.touched, w.tvals)
    return maximum(w.acc)
end

# a default policy: its discounted return from depth `delta`, summed over the node's scenarios.
# The scenarios with the same history act together; groups are contiguous ranges of `rs`.
function lower_sum(p::DESPOT{F}, dp::DefaultPolicy{F}, first::Int, n::Int, delta::Int) where {F}
    t, w, m = p.tree, p.work, p.model
    D = p.max_depth
    steps = dp.rollout_steps < 0 ? D : dp.rollout_steps
    ensure_depth!(p, D - 1)
    @inbounds for j in 1:n
        w.rs[j] = t.scen_state[first+j-1]
        w.rid[j] = t.scen_id[first+j-1]
    end
    empty!(w.groups)
    push!(w.groups, 1, n + 1)
    total, disc = zero(F), one(F)
    for i in 0:steps-1
        d = delta + i
        d < D || break
        empty!(w.newgroups)
        for g in 1:length(w.groups)-1
            lo, hi = w.groups[g], w.groups[g+1] - 1
            a = group_action(p, dp, lo, hi)
            rs = view(w.rs, lo:hi)
            r = scenario_steps!(rs, view(w.rkey, lo:hi), p, rs, view(w.rid, lo:hi), a, d, n)
            total += disc * r
            split_group!(w, lo, hi, n)
        end
        push!(w.newgroups, n + 1)
        copy!(w.groups, w.newgroups)
        disc *= m.discount
    end
    tail = dp.tail
    if tail !== nothing && dp.rollout_steps >= 0 && delta + steps < D
        for g in 1:length(w.groups)-1
            total += disc * group_sum(w, tail, w.groups[g], w.groups[g+1] - 1)[2]
        end
    end
    return total
end

# (index, sum) of the vector of V with the largest sum over the group's states
function group_sum(w::DESPOTWorkspace{F}, V::AlphaVectors{F}, lo::Int, hi::Int) where {F}
    α = V.alphas
    kbest, vbest = 1, typemin(F)
    @inbounds for k in axes(α, 2)
        v = zero(F)
        for j in lo:hi
            v += α[w.rs[j], k]
        end
        if v > vbest
            kbest, vbest = k, v
        end
    end
    return kbest, vbest
end

function group_action(p::DESPOT, dp::DefaultPolicy, lo::Int, hi::Int)
    w = p.work
    dp.majority || return dp.q.actions[group_sum(w, dp.q, lo, hi)[1]]
    fill!(w.votes, 0)
    @inbounds for j in lo:hi
        w.votes[p.votes[w.rs[j]]] += 1
    end
    return argmax(w.votes)
end

# sort the group lo:hi by observation (stably) and record where its subgroups start
function split_group!(w::DESPOTWorkspace, lo::Int, hi::Int, n::Int)
    len = hi - lo + 1
    keys = view(w.rkey, lo:hi)
    len > 1 && sort!(keys; scratch=w.scratch)
    prev = -1
    @inbounds for j in 1:len
        o, pos = divrem(keys[j], n)
        w.rtmp[j] = w.rs[lo+pos]
        w.rtmp2[j] = w.rid[lo+pos]
        if o != prev
            push!(w.newgroups, lo + j - 1)
            prev = o
        end
    end
    @inbounds for j in 1:len
        w.rs[lo+j-1] = w.rtmp[j]
        w.rid[lo+j-1] = w.rtmp2[j]
    end
    return nothing
end

# no tree: the vector of the lower bound (or of the default policy's q) best for the root's scenarios
fallback_action(p::DESPOT{F,M,AlphaVectors{F}}) where {F,M} = p.lower.actions[root_column(p, p.lower)]
fallback_action(p::DESPOT{F,M,DefaultPolicy{F}}) where {F,M} = p.lower.q.actions[root_column(p, p.lower.q)]

function root_column(p::DESPOT{F}, V::AlphaVectors{F}) where {F}
    t = p.tree
    kbest, vbest = 1, typemin(F)
    @inbounds for k in axes(V.alphas, 2)
        v = zero(F)
        for j in 1:p.num_scenarios
            v += V.alphas[t.scen_state[j], k]
        end
        if v > vbest
            kbest, vbest = k, v
        end
    end
    return kbest
end

@inline function child_sum(t::DESPOTTree{F}, x::Vector{F}, ba::Int) where {F}
    v = zero(F)
    @inbounds for c in t.ba_start[ba]:t.ba_start[ba]+t.ba_count[ba]-1
        v += x[c]
    end
    return v
end

@inline function excess(p::DESPOT, b::Int)
    t = p.tree
    return @inbounds t.mu[b] - t.l[b] - t.n[b] / p.num_scenarios * p.xi * (t.mu[1] - t.l[1])
end

# one trial's walk down from the root: (the node it stopped at, whether the tree is full)
function explore!(p::DESPOT)
    t, D = p.tree, p.max_depth
    b, full = 1, false
    while true
        go = t.delta[b] <= D && excess(p, b) > 0
        # as in ARDESPOT, blocking is checked (and acted on) only where the walk would go on
        go && prune!(p, b) && (go = false)
        if go && t.child_ba[b] == 0
            full = !expand!(p, b)
        end
        (go && t.child_ba[b] != 0) || break
        b = next_best(p, b)
    end
    t.delta[b] > D && make_default!(t, b)
    return b, full
end

# the child with the largest excess uncertainty under the action with the largest upper bound
function next_best(p::DESPOT, b::Int)
    t = p.tree
    first_ba = t.child_ba[b]
    bba = first_ba
    @inbounds for x in first_ba+1:first_ba+nactions(p.model)-1
        t.ba_mu[x] > t.ba_mu[bba] && (bba = x)
    end
    cbest = t.ba_start[bba]
    ebest = excess(p, cbest)
    for c in cbest+1:cbest+t.ba_count[bba]-1
        e = excess(p, c)
        if e > ebest
            cbest, ebest = c, e
        end
    end
    return cbest
end

@inline function make_default!(t::DESPOTTree, b::Int)
    @inbounds t.mu[b] = t.l0[b]
    @inbounds t.l[b] = t.l0[b]
    return nothing
end

function backup!(p::DESPOT{F}, b::Int) where {F}
    t, γ, A = p.tree, p.model.discount, nactions(p.model)
    @inbounds while b != 1
        ba, b = t.parent_ba[b], t.parent_b[b]
        t.ba_mu[ba] = t.ba_rho[ba] + child_sum(t, t.mu, ba)
        U, mu, l = typemin(F), typemin(F), typemin(F)
        for x in t.child_ba[b]:t.child_ba[b]+A-1
            wU = zero(F)
            for c in t.ba_start[x]:t.ba_start[x]+t.ba_count[x]-1
                wU += t.n[c] * t.U[c]
            end
            U = max(U, (t.ba_rsum[x] + γ * wU) / t.n[b])
            mu = max(mu, t.ba_rho[x] + child_sum(t, t.mu, x))
            l = max(l, t.ba_rho[x] + child_sum(t, t.l, x))
        end
        t.U[b] = U
        t.mu[b] = max(t.l0[b], mu)
        t.l[b] = max(t.l0[b], l)
    end
    return nothing
end

# the nearest proper ancestor of b, other than the root, whose regularized bounds block b; or 0
function find_blocker(p::DESPOT, b::Int)
    t = p.tree
    len, bp = 1, t.parent_b[b]
    @inbounds while bp > 1
        if t.n[bp] / p.num_scenarios * p.powers[t.delta[bp]+1] * t.U[bp] - t.l0[bp] <= p.lambda * len
            return bp
        end
        bp, len = t.parent_b[bp], len + 1
    end
    return 0
end

# while some ancestor blocks it, cut b back to its default bounds and move up; true if b was cut
function prune!(p::DESPOT, b::Int)
    t = p.tree
    x, blocked = b, false
    while x != 1
        find_blocker(p, x) == 0 && break
        make_default!(t, x)
        backup!(p, x)
        blocked = true
        x = t.parent_b[x]
    end
    return blocked
end

# add b's action nodes and their children; false, with nothing added, if they would not fit
function expand!(p::DESPOT{F}, b::Int) where {F}
    t, w, m = p.tree, p.work, p.model
    A, K, λ = nactions(m), p.num_scenarios, p.lambda
    first, n, d = t.first[b], t.n[b], t.delta[b]
    ensure_depth!(p, d)
    total = 0
    for a in 1:A
        off = (a - 1) * n
        keys = view(w.key, off+1:off+n)
        rsum = scenario_steps!(view(w.sp, off+1:off+n), keys, p, view(t.scen_state, first:first+n-1),
                               view(t.scen_id, first:first+n-1), a, d, n)
        n > 1 && sort!(keys; scratch=w.scratch)
        count, prev = 0, -1
        @inbounds for key in keys
            o = div(key, n)
            if o != prev
                count += 1
                prev = o
            end
        end
        w.nchildren[a] = count
        w.rsum[a] = rsum
        total += count
    end
    nnodes(t) + total <= p.max_nodes || return false
    weight = p.powers[d+2] / K
    t.child_ba[b] = length(t.ba_mu) + 1
    for a in 1:A
        off = (a - 1) * n
        ba = length(t.ba_mu) + 1
        rho = w.rsum[a] * p.powers[d+1] / K - λ
        push!(t.ba_rho, rho)
        push!(t.ba_rsum, w.rsum[a])
        push!(t.ba_start, nnodes(t) + 1)
        push!(t.ba_count, w.nchildren[a])
        mu_sum = zero(F)
        j = 1
        while j <= n
            o = div(w.key[off+j], n)
            cfirst = length(t.scen_id) + 1
            k = j
            @inbounds while k <= n && div(w.key[off+k], n) == o
                pos = rem(w.key[off+k], n) + 1
                id = t.scen_id[first+pos-1]
                push!(t.scen_id, id)
                push!(t.scen_state, w.sp[off+pos])
                k += 1
            end
            cn = k - j
            lo, up = node_sums(p, cfirst, cn, d + 1)
            l0 = weight * lo
            mu0 = max(l0, weight * up - λ)
            add_node!(t, cfirst, cn, b, ba, d + 1, mu0, l0, up / cn)
            mu_sum += mu0
            j = k
        end
        push!(t.ba_mu, rho + mu_sum)
    end
    return true
end
