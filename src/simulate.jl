"""
    Policy

Anything that chooses an action at a belief: `action(policy, b)`. Online planners keep a random
number generator and scratch space, so one policy object serves one thread; [`fork`](@ref) makes the
copies [`evaluate`](@ref) hands to other threads.
"""
abstract type Policy end

"""
    fork(policy, seed)

A copy of `policy` safe to use on another thread, seeded with `seed`. Stateless policies return
themselves.
"""
fork(p::Policy, ::Integer) = p

"""
    AlphaVectorPolicy(V)

Acts by the best alpha vector at the current belief. The vectors are kept as rows as well, so that
all are valued at once along contiguous memory ([`rowvalues!`](@ref)); with many states this is much
faster than one dot product per vector. A [`fork`](@ref) shares them and has its own scratch.
"""
struct AlphaVectorPolicy{F} <: Policy
    values::AlphaVectors{F}
    rows::Matrix{F}     # the vectors as rows (K × S)
    acc::Vector{F}      # scratch: each vector's value at the belief
end

AlphaVectorPolicy(V::AlphaVectors{F}) where {F} =
    AlphaVectorPolicy{F}(V, Matrix{F}(transpose(V.alphas)), zeros(F, length(V)))

fork(p::AlphaVectorPolicy{F}, ::Integer) where {F} = AlphaVectorPolicy{F}(p.values, p.rows, zeros(F, length(p.values)))

function action(p::AlphaVectorPolicy, b)
    idx, pr = support(b)
    rowvalues!(p.acc, p.rows, 1:size(p.rows, 1), idx, pr)
    return p.values.actions[argmax(p.acc)]
end

"""
    simulate(policy, m, rng; steps=100, belief=initial_belief(m), workspace=BeliefWorkspace(m))

The discounted return of one episode: the state is drawn from `belief`, the policy acts on the exact
Bayes belief.
"""
function simulate(policy::Policy, m::TabularPOMDP{F}, rng::AbstractRNG; steps::Integer=100,
                  belief=initial_belief(m), workspace::BeliefWorkspace{F}=BeliefWorkspace(m)) where {F}
    b = belief
    s = sample_state(b, rng)
    total, disc = zero(F), one(F)
    for _ in 1:steps
        a = action(policy, b)
        s, o, r = sample_step(m, s, a, rng)
        total += disc * r
        disc *= m.discount
        b, p = update(workspace, m, b, a, o)
        iszero(p) && break   # an observation the model says is impossible: stop rather than guess
    end
    return total
end

"""
    evaluate(policy, m; episodes=1000, steps=100, seed=0) -> (mean, standard error)

The mean discounted return of `episodes` simulated episodes, run on all threads. Episode `i` uses
its own random stream for the world, so an alpha-vector policy's result does not depend on the
number of threads; an online planner keeps one random stream per thread, so its result does.
"""
function evaluate(policy::Policy, m::TabularPOMDP{F}; episodes::Integer=1000, steps::Integer=100,
                  seed::Integer=0) where {F}
    returns = zeros(F, episodes)
    nchunks = min(Threads.nthreads(), episodes)
    Threads.@threads :static for c in 1:nchunks
        p = fork(policy, seed + c)
        w = BeliefWorkspace(m)
        for i in c:nchunks:episodes
            rng = Xoshiro(hash(i, UInt(seed)))
            returns[i] = simulate(p, m, rng; steps, workspace=w)
        end
    end
    μ = sum(returns) / episodes
    se = episodes > 1 ? sqrt(sum(abs2, returns .- μ) / (episodes - 1) / episodes) : zero(F)
    return μ, se
end
