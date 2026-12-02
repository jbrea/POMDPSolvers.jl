export POMCP, POMCPInfo, action_info

# POMCP (Silver and Veness, 2010) on the exact belief: each simulation draws a state from the
# root belief, descends the tree by UCB1, adds at most one node (the first history not yet in
# the tree), estimates the rest by a rollout plus an optional leaf value, and backs the return
# up the path. The tree is rebuilt at every search in the arrays of the previous one.

"""
    ChildIndex

An open-addressing hash table from `(parent, label)` pairs of positive integers below 2^32 to
child node ids: how the online planners find a history's children. `reset!` empties it without
freeing its memory.
"""
mutable struct ChildIndex
    keys::Vector{UInt64}   # 0 marks an empty slot
    vals::Vector{Int}
    count::Int
end

ChildIndex(capacity::Integer=16) = ChildIndex(zeros(UInt64, slots_for(capacity)), zeros(Int, slots_for(capacity)), 0)

# a power of two that holds `n` keys at a load factor of at most 1/2
slots_for(n::Integer) = max(16, nextpow(2, 2 * Int(n)))

@inline childkey(parent::Integer, label::Integer) = (UInt64(parent) << 32) | UInt64(label)

# the slot holding `key`, or the empty slot where it would go
@inline function slot(keys::Vector{UInt64}, key::UInt64)
    mask = length(keys) - 1
    h = key * 0x9e3779b97f4a7c15
    i = Int((h ⊻ (h >> 29)) & UInt64(mask))
    @inbounds while true
        k = keys[i+1]
        (k == key || k == 0) && return i + 1
        i = (i + 1) & mask
    end
end

"""
    reset!(index, capacity)

Empty `index`, with room for `capacity` keys before it grows.
"""
function reset!(t::ChildIndex, capacity::Integer)
    n = slots_for(capacity)
    if length(t.keys) < n
        resize!(t.keys, n)
        resize!(t.vals, n)
    end
    fill!(t.keys, 0)
    t.count = 0
    return t
end

"""
    child(index, parent, label) -> id

The child stored under `(parent, label)`, or 0.
"""
@inline function child(t::ChildIndex, parent::Integer, label::Integer)
    key = childkey(parent, label)
    i = slot(t.keys, key)
    return @inbounds t.keys[i] == key ? t.vals[i] : 0
end

"""
    add_child!(index, parent, label, id)

Store `id` under `(parent, label)`, which must not be stored yet.
"""
function add_child!(t::ChildIndex, parent::Integer, label::Integer, id::Int)
    2 * (t.count + 1) > length(t.keys) && grow!(t)
    key = childkey(parent, label)
    i = slot(t.keys, key)
    @inbounds t.keys[i] = key
    @inbounds t.vals[i] = id
    t.count += 1
    return t
end

function grow!(t::ChildIndex)
    oldkeys, oldvals = t.keys, t.vals
    t.keys = zeros(UInt64, 2 * length(oldkeys))
    t.vals = zeros(Int, 2 * length(oldkeys))
    @inbounds for j in eachindex(oldkeys)
        k = oldkeys[j]
        k == 0 && continue
        i = slot(t.keys, k)
        t.keys[i] = k
        t.vals[i] = oldvals[j]
    end
    return t
end

"""
    RootSampler{F}

Draws states from a belief by bisecting its cumulative distribution, built once per search.
"""
struct RootSampler{F}
    states::Vector{Int}
    cdf::Vector{F}
end
RootSampler{F}() where {F} = RootSampler{F}(Int[], F[])

function reset!(r::RootSampler{F}, b) where {F}
    empty!(r.states)
    empty!(r.cdf)
    idx, p = support(b)
    acc = zero(F)
    @inbounds for k in eachindex(idx, p)
        pk = p[k]
        iszero(pk) && continue
        acc += pk
        push!(r.states, idx[k])
        push!(r.cdf, acc)
    end
    isempty(r.states) && throw(ArgumentError("the belief has no support"))
    return r
end

@inline function Base.rand(rng::AbstractRNG, r::RootSampler{F}) where {F}
    k = searchsortedfirst(r.cdf, rand(rng, F) * @inbounds(r.cdf[end]))
    return @inbounds r.states[min(k, length(r.states))]
end

# The search tree. Node 1 is the root; node `h` has `n[h]` visits, and its action `a` has
# `n_a[k]` visits and value `q[k]` at k = (h - 1) A + a, which is also the action node's id in
# `children`. The path arrays record one simulation's walk.
mutable struct POMCPTree{F}
    n::Vector{Int}
    n_a::Vector{Int}
    q::Vector{F}
    children::ChildIndex
    count::Int
    path_node::Vector{Int}
    path_action::Vector{Int}
    path_reward::Vector{F}
    root::RootSampler{F}
end

function POMCPTree{F}(A::Int, capacity::Int, max_depth::Int) where {F}
    return POMCPTree{F}(zeros(Int, capacity), zeros(Int, A * capacity), zeros(F, A * capacity),
                        ChildIndex(capacity), 0, zeros(Int, max_depth), zeros(Int, max_depth),
                        zeros(F, max_depth), RootSampler{F}())
end

function reset!(t::POMCPTree, A::Int, capacity::Int)
    reset!(t.children, capacity)
    t.count = 0
    add_node!(t, A)
    return t
end

function add_node!(t::POMCPTree{F}, A::Int) where {F}
    t.count += 1
    id = t.count
    if id > length(t.n)
        newlen = 2 * length(t.n)
        resize!(t.n, newlen)
        resize!(t.n_a, A * newlen)
        resize!(t.q, A * newlen)
    end
    @inbounds t.n[id] = 0
    @inbounds for k in (id-1)*A+1:id*A
        t.n_a[k] = 0
        t.q[k] = zero(F)
    end
    return id
end

"""
    POMCP(m; num_simulations=1000, max_time=Inf, max_depth=50, exploration=nothing,
          rollout_steps=nothing, leaf=nothing, rollout=nothing, seed=0)

POMCP (Silver and Veness, 2010) as a [`Policy`](@ref): `action(p, b)` searches from the exact
belief `b` and returns the root action of highest value. A search stops after `num_simulations`
simulations or `max_time` seconds, whichever comes first (at least one simulation runs); each
simulation adds at most one node to the tree.

- `max_depth`: depth of the tree walk plus the rollout
- `exploration`: the UCB1 constant; by default the range of returns over the search horizon,
  `(max R - min R) (1 - γ^max_depth) / (1 - γ)`
- `rollout_steps`: rollout steps below a new node (default: down to `max_depth`)
- `leaf`: the value added, discounted, where a rollout stops: a value per state, or
  `AlphaVectors` (each state's best value); zero by default
- `rollout`: the rollout policy, an action per state, or `AlphaVectors` (each state's best
  action); uniformly random by default

The defaults are those of pomdp-jax's `POMCP`.
"""
struct POMCP{F,M} <: Policy
    model::TabularPOMDP{F,M}
    num_simulations::Int
    max_time::Float64
    max_depth::Int
    exploration::F
    rollout_steps::Int
    leaf::Vector{F}
    rollout::Vector{Int}      # empty: uniformly random
    rng::Xoshiro
    tree::POMCPTree{F}
end

function POMCP(m::TabularPOMDP{F,M}; num_simulations::Integer=1000, max_time::Real=Inf,
               max_depth::Integer=50, exploration::Union{Nothing,Real}=nothing,
               rollout_steps::Union{Nothing,Integer}=nothing, leaf=nothing, rollout=nothing,
               seed::Integer=0) where {F,M}
    num_simulations >= 1 || throw(ArgumentError("POMCP: num_simulations must be at least 1"))
    max_depth >= 1 || throw(ArgumentError("POMCP: max_depth must be at least 1"))
    max_time > 0 || throw(ArgumentError("POMCP: max_time must be positive"))
    steps = rollout_steps === nothing ? Int(max_depth) : Int(rollout_steps)
    steps >= 0 || throw(ArgumentError("POMCP: rollout_steps must be at least 0"))
    γ = m.discount
    c = exploration === nothing ? (maximum(m.reward) - minimum(m.reward)) * (1 - γ^max_depth) / (1 - γ) :
        F(exploration)
    n = min(Int(num_simulations), typemax(Int) - 1)  # typemax(Int): no count limit, only max_time
    capacity = isfinite(max_time) ? min(n + 1, 4096) : n + 1
    tree = POMCPTree{F}(nactions(m), capacity, Int(max_depth))
    return POMCP{F,M}(m, n, Float64(max_time), Int(max_depth), F(c), steps,
                      state_values(m, leaf), rollout_actions(m, rollout), Xoshiro(seed), tree)
end

fork(p::POMCP{F,M}, seed::Integer) where {F,M} =
    POMCP{F,M}(p.model, p.num_simulations, p.max_time, p.max_depth, p.exploration, p.rollout_steps,
               p.leaf, p.rollout, Xoshiro(seed), POMCPTree{F}(nactions(p.model), length(p.tree.n), p.max_depth))

"""
    state_values(m, values) -> Vector

A value per state: zeros for `nothing`, each state's best value for `AlphaVectors`, else `values`.
"""
state_values(m::TabularPOMDP{F}, ::Nothing) where {F} = zeros(F, nstates(m))
state_values(::TabularPOMDP{F}, V::AlphaVectors) where {F} = Vector{F}(vec(maximum(V.alphas; dims=2)))
function state_values(m::TabularPOMDP{F}, v::AbstractVector{<:Real}) where {F}
    length(v) == nstates(m) || throw(DimensionMismatch("expected one value per state"))
    return Vector{F}(v)
end

rollout_actions(::TabularPOMDP, ::Nothing) = Int[]
rollout_actions(m::TabularPOMDP, V::AlphaVectors) = [V.actions[argmax(view(V.alphas, s, :))] for s in 1:nstates(m)]
function rollout_actions(m::TabularPOMDP, a::AbstractVector{<:Integer})
    length(a) == nstates(m) && all(x -> 1 <= x <= nactions(m), a) ||
        throw(ArgumentError("expected one valid action per state"))
    return Vector{Int}(a)
end

"""
    POMCPInfo{F}

What a POMCP search found: the root's action values `q` and `visits`, the tree's `nodes`, the
`simulations` run and the `seconds` they took.
"""
struct POMCPInfo{F}
    q::Vector{F}
    visits::Vector{Int}
    nodes::Int
    simulations::Int
    seconds::Float64
end

action(p::POMCP, b) = first(action_info(p, b))

"""
    action_info(planner, b) -> (action, info)

Search from belief `b`: the action, and what the search found ([`POMCPInfo`](@ref),
[`VOPPInfo`](@ref)).
"""
function action_info(p::POMCP{F}, b) where {F}
    A = nactions(p.model)
    t = p.tree
    deadline = Deadline(p.max_time)
    timed = isfinite(p.max_time)
    reset!(t.root, b)
    reset!(t, A, timed ? length(t.n) : p.num_simulations + 1)
    sims = 0
    while sims < p.num_simulations
        simulate!(p, t, A)
        sims += 1
        timed && expired(deadline) && break
    end
    best, bestq = 0, typemin(F)
    @inbounds for a in 1:A
        if t.n_a[a] > 0 && (best == 0 || t.q[a] > bestq)
            best, bestq = a, t.q[a]
        end
    end
    return best, POMCPInfo{F}(t.q[1:A], t.n_a[1:A], t.count, sims, elapsed(deadline))
end

# UCB1; untried actions first, in order (as their infinite scores in pomdp-jax), ties at random
@inline function ucb_action(p::POMCP{F}, t::POMCPTree{F}, node::Int, A::Int) where {F}
    base = (node - 1) * A
    @inbounds for a in 1:A
        t.n_a[base+a] == 0 && return a
    end
    logn = log(F(@inbounds t.n[node]))
    best, bestscore = 1, typemin(F)
    @inbounds for a in 1:A
        score = t.q[base+a] + p.exploration * sqrt(logn / t.n_a[base+a]) + F(1e-6) * rand(p.rng, F)
        if score > bestscore
            best, bestscore = a, score
        end
    end
    return best
end

# one simulation: walk down by UCB1, add the first new history, roll out from it, back up
function simulate!(p::POMCP{F}, t::POMCPTree{F}, A::Int) where {F}
    m, rng, D = p.model, p.rng, p.max_depth
    s = rand(rng, t.root)
    node, d = 1, 0
    G = zero(F)
    while true
        a = ucb_action(p, t, node, A)
        s, o, r = sample_step(m, s, a, rng)
        d += 1
        @inbounds t.path_node[d], t.path_action[d], t.path_reward[d] = node, a, r
        d >= D && break
        k = (node - 1) * A + a
        next = child(t.children, k, o)
        if next == 0
            add_child!(t.children, k, o, add_node!(t, A))
            G = rollout(p, s, d)
            break
        end
        node = next
    end
    γ = m.discount
    @inbounds for j in d:-1:1
        node, a = t.path_node[j], t.path_action[j]
        G = t.path_reward[j] + γ * G
        k = (node - 1) * A + a
        t.n[node] += 1
        n_a = t.n_a[k] += 1
        t.q[k] += (G - t.q[k]) / n_a
    end
    return nothing
end

# the discounted return of a rollout from `s` at depth `d`, plus the leaf value where it stops
function rollout(p::POMCP{F}, s::Int, d::Int) where {F}
    m, rng = p.model, p.rng
    A = nactions(m)
    total, disc = zero(F), one(F)
    for _ in 1:min(p.rollout_steps, p.max_depth - d)
        a = isempty(p.rollout) ? rand(rng, 1:A) : @inbounds(p.rollout[s])
        total += disc * @inbounds(m.reward[s, a])
        s = sample_successor(m, s, a, rand(rng, F))  # no observation: the rollout ignores it
        disc *= m.discount
    end
    return total + disc * @inbounds(p.leaf[s])
end
