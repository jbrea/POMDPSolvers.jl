# DESPOT, with cases and tolerances from pomdp-jax's tests/test_planners.py.

using POMDPSolvers: search, DESPOTInfo
using JET

const TIGER_VALUE = 19.37   # the optimal value at the uniform belief

belief_like(m, p) = issparse(m.trans[1]) ? sparsevec(p) : p

function dense_copy(m::TabularPOMDP)
    return TabularPOMDP(map(Matrix, m.trans), map(Matrix, m.obs), m.reward, m.discount, m.initial)
end

tiger_despot(m; kw...) = DESPOT(m; upper=fib(m), lower=blind(m), num_scenarios=100, max_depth=40,
                                max_trials=300, kw...)

# the most frequent action over three seeds
function vote(make, m, prob)
    acts = [action(make(seed), belief_like(m, [prob, 1 - prob])) for seed in 0:2]
    return argmax([count(==(a), acts) for a in 1:nactions(m)])
end

@testset "DESPOT" begin
    @testset "tiger: optimal actions ($(sparse ? "sparse" : "dense"))" for sparse in (false, true)
        m = tiger(; sparse)
        for (prob, want) in ((0.5, 1), (0.85, 1), (0.15, 1), (0.995, 3), (0.005, 2))
            @test vote(seed -> tiger_despot(m; seed), m, prob) == want
        end
        qd = DefaultPolicy(qmdp(m); tail=blind(m), rollout_steps=20)
        for (prob, want) in ((0.5, 1), (0.85, 1), (0.995, 3), (0.005, 2))
            @test vote(seed -> tiger_despot(m; lower=qd, seed), m, prob) == want
        end
    end

    @testset "reproducible, forks independent" begin
        m = tiger()
        b = initial_belief(m)
        a1, i1 = search(tiger_despot(m; seed=7), b)
        a2, i2 = search(tiger_despot(m; seed=7), b)
        @test a1 == a2 && i1.l == i2.l && i1.mu == i2.mu && i1.nodes == i2.nodes
        p = tiger_despot(m; seed=1)
        f = POMDPSolvers.fork(p, 7)
        @test search(f, b)[2].l == i1.l
        @test search(p, b)[2].l != i1.l   # the parent's stream is its own
        # repeated searches draw new scenarios
        @test search(f, b)[2].l != i1.l
    end

    @testset "dense and sparse models search alike" begin
        ms = load_problem("hallway2")
        md = dense_copy(ms)
        for lower in (blind(ms), DefaultPolicy(qmdp(ms); belief=:scenarios),
                      DefaultPolicy(qmdp(ms); tail=blind(ms), rollout_steps=10, belief=:majority))
            ps = DESPOT(ms; lower, upper=fib(ms), num_scenarios=200, max_trials=30, seed=3)
            pd = DESPOT(md; lower, upper=fib(ms), num_scenarios=200, max_trials=30, seed=3)
            as, is = search(ps, initial_belief(ms))
            ad, id = search(pd, initial_belief(md))
            @test as == ad
            @test isequal(is.l, id.l) && isequal(is.mu, id.mu)
            @test is.nodes == id.nodes && is.trials == id.trials
            if lower isa DefaultPolicy && !lower.majority
                # rollouts that all but see the state: the "lower" bound exceeds the upper one at
                # the root, so the search stops at once
                @test ps.tree.l0[1] > ps.tree.U[1] && is.trials == 0
            else
                @test is.trials == 30 && all(is.l .<= is.mu)
            end
        end
    end

    @testset "bounds" begin
        m = tiger()
        b = initial_belief(m)
        # the rollouts give a tighter lower bound than the blind vectors (after one trial each)
        qd = DefaultPolicy(qmdp(m); tail=blind(m), rollout_steps=20)
        rolled = search(tiger_despot(m; lower=qd, max_trials=1), b)[2]
        blind_only = search(tiger_despot(m; max_trials=1), b)[2]
        @test maximum(rolled.l) > maximum(blind_only.l) - 1e-9
        # on the scenarios' beliefs the default policy all but sees the tiger: an optimistic bound
        root_l(belief) = sum(1:5) do seed
            lower = DefaultPolicy(qmdp(m); tail=blind(m), rollout_steps=30, belief)
            maximum(search(tiger_despot(m; lower, num_scenarios=200, max_trials=1, seed), b)[2].l)
        end / 5
        @test root_l(:scenarios) > TIGER_VALUE
        # the majority rule commits to opening
        lower = DefaultPolicy(qmdp(m); tail=blind(m), rollout_steps=30, belief=:majority)
        @test action(tiger_despot(m; lower, num_scenarios=200, max_trials=200), [0.995, 0.005]) == 3
        @test_throws ArgumentError DefaultPolicy(qmdp(m); belief=:exakt)
        @test_throws ArgumentError DefaultPolicy(qmdp(m); rollout_steps=-1)
        @test_throws DimensionMismatch DESPOT(m; lower=blind(load_problem("hallway2")), upper=fib(m))
    end

    @testset "budgets" begin
        m = load_problem("hallway2")
        b = initial_belief(m)
        p = DESPOT(m; lower=blind(m), upper=fib(m), max_trials=7)
        @test search(p, b)[2].trials == 7
        info = search(DESPOT(m; lower=blind(m), upper=fib(m), max_trials=10^6, max_nodes=500), b)[2]
        @test info.full && info.nodes <= 500
        tag = load_problem("tag")
        info = search(DESPOT(tag; lower=blind(tag), upper=fib(tag), max_trials=10^6, max_nodes=10^7, max_time=0.05),
                      initial_belief(tag))[2]
        @test 0.05 <= info.seconds < 0.5 && !info.full
        info = search(DESPOT(m; lower=blind(m), upper=fib(m), max_trials=10^6, target_gap=10.0), b)[2]
        @test info.trials == 0 && all(isnan, info.l)   # no tree: the lower bound's action
        a, info = search(DESPOT(m; lower=blind(m), upper=fib(m), max_time=0.0), b)
        @test info.trials == 0 && a == AlphaVectorPolicy(blind(m)).values.actions[best(blind(m), b)[1]]
    end

    @testset "returns" begin
        m = tiger()
        μ, se = evaluate(tiger_despot(m), m; episodes=300, steps=90, seed=1)
        # truncated at 90 steps: within 0.95^90 * 200 of the optimal value
        @test μ > TIGER_VALUE - 4se - 2
        h = load_problem("hallway2")
        μh, _ = evaluate(DESPOT(h; lower=blind(h), upper=fib(h), max_trials=10), h; episodes=8, steps=60, seed=1)
        @test μh > 0.2   # the blind bound is 0.03
    end

    @testset "type stability ($(sparse ? "sparse" : "dense"))" for sparse in (false, true)
        m = tiger(; sparse)
        b = initial_belief(m)
        for lower in (blind(m), DefaultPolicy(qmdp(m); tail=blind(m), rollout_steps=5, belief=:majority))
            p = DESPOT(m; lower, upper=fib(m), num_scenarios=50, max_trials=20)
            @test_opt target_modules = (POMDPSolvers,) search(p, b)
            @test_opt target_modules = (POMDPSolvers,) action(p, b)
            @test_opt target_modules = (POMDPSolvers,) POMDPSolvers.fork(p, 1)
            @test_opt target_modules = (POMDPSolvers,) simulate(p, m, Xoshiro(1); steps=5)
        end
    end
end
