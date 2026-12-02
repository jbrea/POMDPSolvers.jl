# POMCP: the cases of pomdp-jax's test_planners.py, budgets, reproducibility, type stability.

using JET
using POMDPSolvers: action_info, fork, ChildIndex, child, add_child!, reset!

const TIGER_VALUE = 19.37   # the tiger's optimal value from the uniform belief

tiger_pomcp(m; kw...) = POMCP(m; leaf=blind(m), num_simulations=3000, max_depth=40, exploration=50.0,
                              rollout_steps=0, kw...)

belief_of(m, p) = issparse(m) ? sparsevec([p, 1 - p]) : [p, 1 - p]

@testset "POMCP" begin
    @testset "child index" begin
        t = ChildIndex(4)
        for k in 1:1000
            add_child!(t, k, 3k, 7k)
        end
        @test all(child(t, k, 3k) == 7k for k in 1:1000)
        @test child(t, 5, 1) == 0
        reset!(t, 10)
        @test t.count == 0 && child(t, 1, 3) == 0
    end

    for sparse in (false, true)
        m = tiger(; sparse)
        @testset "tiger actions (sparse=$sparse)" begin
            # listen (1) while unsure, open the other door (3: right, 2: left) when sure
            for (prob, want) in ((0.5, 1), (0.85, 1), (0.15, 1), (0.995, 3), (0.005, 2))
                votes = [action(tiger_pomcp(m; seed), belief_of(m, prob)) for seed in 0:2]
                @test count(==(want), votes) >= 2
            end
            # the default planner listens at the start too
            @test action(POMCP(m; num_simulations=10_000), initial_belief(m)) == 1
        end
    end

    @testset "dense and sparse agree, reproducible" begin
        md, ms = tiger(), tiger(; sparse=true)
        _, id = action_info(tiger_pomcp(md; seed=7), initial_belief(md))
        _, is = action_info(tiger_pomcp(ms; seed=7), initial_belief(ms))
        @test id.q == is.q && id.visits == is.visits
        p = tiger_pomcp(md; seed=3)
        q = fork(p, 3)
        @test [action(p, belief_of(md, x)) for x in 0:0.1:1] == [action(q, belief_of(md, x)) for x in 0:0.1:1]
    end

    @testset "budgets" begin
        m = tiger()
        b = initial_belief(m)
        _, info = action_info(POMCP(m; num_simulations=500), b)
        @test info.simulations == 500
        @test sum(info.visits) == 500
        @test 1 < info.nodes <= 501
        # the time budget stops a search with a huge simulation budget
        p = POMCP(m; num_simulations=typemax(Int), max_time=0.05)
        _, info = action_info(p, b)
        @test 0.05 <= info.seconds < 0.2
        @test info.nodes > 1000     # the tree grew past its first allocation
        _, info = action_info(POMCP(m; num_simulations=200, max_time=10.0), b)
        @test info.simulations == 200
        @test_throws ArgumentError POMCP(m; num_simulations=0)
        @test_throws ArgumentError POMCP(m; max_depth=0)
        @test_throws ArgumentError POMCP(m; rollout_steps=-1)
        @test_throws ArgumentError POMCP(m; rollout=[1, 4])
    end

    @testset "exploration default and rollout policies" begin
        m = tiger()
        γ = m.discount
        @test POMCP(m).exploration ≈ 110 * (1 - γ^50) / (1 - γ)
        # rolling out the QMDP actions instead of random ones
        p = POMCP(m; rollout=qmdp(m), num_simulations=2000)
        @test p.rollout == [3, 2]   # open the door without the tiger
        @test action(p, initial_belief(m)) == 1
    end

    @testset "near-optimal returns on the tiger" begin
        m = tiger()
        μ, se = evaluate(tiger_pomcp(m), m; episodes=300, steps=90, seed=1)
        @test μ > TIGER_VALUE - 4se - 2
    end

    @testset "type stability (sparse=$sparse)" for sparse in (false, true)
        m = tiger(; sparse)
        b = initial_belief(m)
        p = POMCP(m; num_simulations=100)
        @test_opt target_modules = (POMDPSolvers,) POMCP(m; num_simulations=100, leaf=blind(m))
        @test_opt target_modules = (POMDPSolvers,) action_info(p, b)
        @test_opt target_modules = (POMDPSolvers,) simulate(p, m, Xoshiro(1))
    end
end
