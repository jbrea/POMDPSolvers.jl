export VOPP, VOPPInfo

# VOPP, the Vectorized Online POMDP Planner (Hoerger, Sudrajat and Kurniawati, ICRA 2026), on the
# CPU: a port of pomdp-jax's VOPP in which the batched episodes become a loop. VOPP solves the
# reference-based POMDP of PORPP (Kim and Kurniawati, IJCAI 2025): belief nodes carry action
# preferences Ψ(b, a), the policy is softmax(η Ψ(b, ·)), and a belief's value is the log-sum-exp
# V(b) = (1/η) log Σ_a exp(η Ψ(b, a)). Each iteration
#
# 1. walks `num_episodes` states drawn from the belief down the tree, sampling actions from the
#    softmax policies (fixed during the walk) and adding the nodes the episodes reach;
# 2. scores the leaves with a value per state;
# 3. backs the tree up from the deepest belief nodes to the root:
#    Q(b, a) = R̄(b, a) + γ Σ_o N(b′) V(b′) / Σ_o N(b′),  Ψ(b, a) += Q(b, a) - V(b),  V(b) = L_η Ψ(b).
#
# The search depth grows with the iterations, min(β i^α + 1, max_depth). The action is the root's
# largest preference.

# The search tree. Belief node `b` has `depth`, leaf value sum `C`, visits `N`, preferences
# `psi[(b - 1) A + a]` and action children `achild[(b - 1) A + a]` (0: none); action node `j` has
# its belief node `a_parent`, `a_action`, reward sum `a_C` and visits `a_N`. Belief nodes are found
# by (action node, observation) in `children` and listed by depth in `bydepth[depth + 1]`.
mutable struct VOPPTree{F}
    depth::Vector{Int}
    C::Vector{F}
    N::Vector{F}
    psi::Vector{F}
    achild::Vector{Int}
    parent::Vector{Int}
    V::Vector{F}
    bydepth::Vector{Vector{Int}}
    a_parent::Vector{Int}
    a_action::Vector{Int}
    a_C::Vector{F}
    a_N::Vector{F}
    nsum::Vector{F}
    vsum::Vector{F}
    children::ChildIndex
    root::RootSampler{F}
    weights::Vector{F}
    full::Bool
end

VOPPTree{F}() where {F} = VOPPTree{F}(Int[], F[], F[], F[], Int[], Int[], F[], Vector{Int}[], Int[], Int[],
                                      F[], F[], F[], F[], ChildIndex(1024), RootSampler{F}(), F[], false)

nbeliefs(t::VOPPTree) = length(t.depth)
nactionnodes(t::VOPPTree) = length(t.a_parent)

function reset!(t::VOPPTree{F}, A::Int) where {F}
    for v in (t.depth, t.parent, t.achild, t.a_parent, t.a_action)
        empty!(v)
    end
    for v in (t.C, t.N, t.psi, t.V, t.a_C, t.a_N, t.nsum, t.vsum)
        empty!(v)
    end
    foreach(empty!, t.bydepth)
    reset!(t.children, 1024)
    resize!(t.weights, A)
    t.full = false
    add_belief!(t, A, 0, 0)
    return t
end

function add_belief!(t::VOPPTree{F}, A::Int, parent::Int, depth::Int) where {F}
    push!(t.depth, depth)
    push!(t.C, zero(F))
    push!(t.N, zero(F))
    push!(t.parent, parent)
    push!(t.V, zero(F))
    for _ in 1:A
        push!(t.psi, one(F) / A)
        push!(t.achild, 0)
    end
    while length(t.bydepth) <= depth
        push!(t.bydepth, Int[])
    end
    id = nbeliefs(t)
    push!(t.bydepth[depth+1], id)
    return id
end

function add_action!(t::VOPPTree{F}, A::Int, b::Int, a::Int) where {F}
    push!(t.a_parent, b)
    push!(t.a_action, a)
    push!(t.a_C, zero(F))
    push!(t.a_N, zero(F))
    push!(t.nsum, zero(F))
    push!(t.vsum, zero(F))
    id = nactionnodes(t)
    @inbounds t.achild[(b-1)*A+a] = id
    return id
end

"""
    VOPP(m; num_episodes=16384, num_iterations=32, max_time=Inf, max_depth=50, eta=2.0,
         depth_alpha=0.5, depth_beta=1.0, max_belief_nodes=1 << 22, max_action_nodes=1 << 22,
         leaf=nothing, seed=0)

VOPP (Hoerger, Sudrajat and Kurniawati, ICRA 2026) as a [`Policy`](@ref): `action(p, b)` plans
from the exact belief `b` and returns the root's most preferred action. A search runs
`num_iterations` iterations of `num_episodes` episodes each, or fewer if `max_time` seconds run out
(at least one runs).

- `max_depth`: the deepest search; iteration `i` (from 0) searches to depth
  `min(depth_beta * i^depth_alpha + 1, max_depth)`
- `eta`: temperature of the softmax policies and the log-sum-exp values
- `max_belief_nodes`, `max_action_nodes`: node budgets, a memory limit (about 100 + 16A bytes a
  node). The tree grows as in the authors' implementation, which has no budget; once a budget
  runs out, episodes end at the frontier, scored with `leaf`, and later iterations only refine
  the tree they have, so a budget much smaller than the episodes a search runs hurts
- `leaf`: the value of the states episodes end in, a value per state or `AlphaVectors` (each
  state's best value). It should be optimistic: a pessimistic one hides rewards beyond the search
  depth. By default each state's value under the fast informed bound ([`fib`](@ref)).

The defaults are those of pomdp-jax's `VOPP`, except for the node budgets (32768 there) and
`num_episodes` (1024 there). The preferences add up each iteration's noisy Q - V, so many small
iterations accumulate noise: with 1024 episodes an iteration, Hallway2 and Tag play worse with 1 s
per step than with 0.1 s; with 16384, better. The authors' implementation runs 30000-60000 episodes
an iteration on a GPU.
"""
struct VOPP{F,M} <: Policy
    model::TabularPOMDP{F,M}
    num_episodes::Int
    num_iterations::Int
    max_time::Float64
    max_depth::Int
    eta::F
    depth_alpha::F
    depth_beta::F
    max_belief_nodes::Int
    max_action_nodes::Int
    leaf::Vector{F}
    rng::Xoshiro
    tree::VOPPTree{F}
end

function VOPP(m::TabularPOMDP{F,M}; num_episodes::Integer=16384, num_iterations::Integer=32,
              max_time::Real=Inf, max_depth::Integer=50, eta::Real=2.0, depth_alpha::Real=0.5,
              depth_beta::Real=1.0, max_belief_nodes::Integer=1 << 22, max_action_nodes::Integer=1 << 22,
              leaf=nothing, seed::Integer=0) where {F,M}
    for (name, x) in (("num_episodes", num_episodes), ("num_iterations", num_iterations), ("max_depth", max_depth),
                      ("max_belief_nodes", max_belief_nodes), ("max_action_nodes", max_action_nodes))
        x >= 1 || throw(ArgumentError("VOPP: $name must be at least 1"))
    end
    max_time > 0 || throw(ArgumentError("VOPP: max_time must be positive"))
    eta > 0 || throw(ArgumentError("VOPP: eta must be positive"))
    values = leaf === nothing ? state_values(m, fib(m)) : state_values(m, leaf)
    return VOPP{F,M}(m, Int(num_episodes), Int(num_iterations), Float64(max_time), Int(max_depth), F(eta),
                     F(depth_alpha), F(depth_beta), Int(max_belief_nodes), Int(max_action_nodes), values,
                     Xoshiro(seed), VOPPTree{F}())
end

fork(p::VOPP{F,M}, seed::Integer) where {F,M} =
    VOPP{F,M}(p.model, p.num_episodes, p.num_iterations, p.max_time, p.max_depth, p.eta, p.depth_alpha,
              p.depth_beta, p.max_belief_nodes, p.max_action_nodes, p.leaf, Xoshiro(seed), VOPPTree{F}())

"""
    VOPPInfo{F}

What a VOPP search found: the root's `preferences`, the tree's `belief_nodes` and `action_nodes`,
the `iterations` run, the `seconds` they took, and whether a node budget ran out (`full`).
"""
struct VOPPInfo{F}
    preferences::Vector{F}
    belief_nodes::Int
    action_nodes::Int
    iterations::Int
    seconds::Float64
    full::Bool
end

action(p::VOPP, b) = first(action_info(p, b))

function action_info(p::VOPP{F}, b) where {F}
    A = nactions(p.model)
    t = p.tree
    deadline = Deadline(p.max_time)
    reset!(t.root, b)
    reset!(t, A)
    iterations = 0
    while iterations < p.num_iterations
        limit = min(floor(Int, p.depth_beta * F(iterations)^p.depth_alpha + 1), p.max_depth)
        for _ in 1:p.num_episodes
            episode!(p, t, A, limit)
        end
        backup!(p, t, A)
        iterations += 1
        isfinite(p.max_time) && expired(deadline) && break
    end
    psi = t.psi[1:A]
    return argmax(psi), VOPPInfo{F}(psi, nbeliefs(t), nactionnodes(t), iterations, elapsed(deadline), t.full)
end

# an action drawn from softmax(η Ψ(b, ·))
function sample_action(p::VOPP{F}, t::VOPPTree{F}, b::Int, A::Int) where {F}
    base = (b - 1) * A
    mx = typemin(F)
    @inbounds for a in 1:A
        mx = max(mx, t.psi[base+a])
    end
    total = zero(F)
    @inbounds for a in 1:A
        total += t.weights[a] = exp(p.eta * (t.psi[base+a] - mx))
    end
    u = rand(p.rng, F) * total
    acc = zero(F)
    @inbounds for a in 1:A
        acc += t.weights[a]
        u < acc && return a
    end
    return A
end

# one episode down to depth `limit`, adding the nodes it reaches while the budgets allow
function episode!(p::VOPP{F}, t::VOPPTree{F}, A::Int, limit::Int) where {F}
    m, rng = p.model, p.rng
    s = rand(rng, t.root)
    b = 1
    for d in 0:limit-1
        @inbounds t.N[b] += 1
        a = sample_action(p, t, b, A)
        s0 = s
        s, o, r = sample_step(m, s, a, rng)
        j = @inbounds t.achild[(b-1)*A+a]
        if j == 0
            if nactionnodes(t) >= p.max_action_nodes
                # out of nodes: the episode ends here, scored as at the depth limit (a visit
                # without a leaf value would pull C/N towards 0)
                t.full = true
                @inbounds t.C[b] += p.leaf[s0]
                return nothing
            end
            j = add_action!(t, A, b, a)
        end
        @inbounds t.a_C[j] += r
        @inbounds t.a_N[j] += 1
        next = child(t.children, j, o)
        if next == 0
            if nbeliefs(t) >= p.max_belief_nodes
                # the action node keeps the reward; its value is that of its other children
                t.full = true
                return nothing
            end
            next = add_belief!(t, A, j, d + 1)
            add_child!(t.children, j, o, next)
        end
        b = next
    end
    @inbounds t.C[b] += p.leaf[s]
    @inbounds t.N[b] += 1
    return nothing
end

# L_η Ψ(b) = max Ψ + (1/η) log Σ_a exp(η (Ψ(b, a) - max Ψ))
function logsumexp(p::VOPP{F}, t::VOPPTree{F}, b::Int, A::Int) where {F}
    base = (b - 1) * A
    mx = typemin(F)
    @inbounds for a in 1:A
        mx = max(mx, t.psi[base+a])
    end
    total = zero(F)
    @inbounds for a in 1:A
        total += exp(p.eta * (t.psi[base+a] - mx))
    end
    return mx + log(total) / p.eta
end

# the backup, deepest belief nodes first: a belief node's value is final before its parent's
# action node collects it
function backup!(p::VOPP{F}, t::VOPPTree{F}, A::Int) where {F}
    γ = p.model.discount
    fill!(t.nsum, zero(F))
    fill!(t.vsum, zero(F))
    @inbounds for depth in length(t.bydepth):-1:1, b in t.bydepth[depth]
        base = (b - 1) * A
        haschild = false
        for a in 1:A
            haschild |= t.achild[base+a] != 0
        end
        if haschild
            v0 = logsumexp(p, t, b, A)
            for a in 1:A
                j = t.achild[base+a]
                j == 0 && continue
                W = t.nsum[j] > 0 ? t.vsum[j] / t.nsum[j] : zero(F)
                t.psi[base+a] += t.a_C[j] / max(t.a_N[j], one(F)) + γ * W - v0
            end
            t.V[b] = logsumexp(p, t, b, A)
        else
            t.V[b] = t.C[b] / max(t.N[b], one(F))
        end
        j = t.parent[b]
        if j != 0
            t.nsum[j] += t.N[b]
            t.vsum[j] += t.N[b] * t.V[b]
        end
    end
    return t
end
