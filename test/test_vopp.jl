# VOPP: the cases of pomdp-jax's test_planners.py, budgets, reproducibility, type stability.

using JET
using POMDPSolvers: action_info, fork

tiger_vopp(m; kw...) = VOPP(m; leaf=blind(m), num_episodes=512, num_iterations=32, max_depth=20, eta=0.2,
                            max_belief_nodes=8192, max_action_nodes=8192, kw...)

@testset "VOPP" begin
    for sparse in (false, true)
        m = tiger(; sparse)
        @testset "tiger actions (sparse=$sparse)" begin
            for (prob, want) in ((0.5, 1), (0.85, 1), (0.15, 1), (0.995, 3), (0.005, 2))
                votes = [action(tiger_vopp(m; seed), belief_of(m, prob)) for seed in 0:2]
                @test count(==(want), votes) >= 2
            end
            @test action(VOPP(m; num_iterations=8), initial_belief(m)) == 1
        end
    end

    @testset "leaf values default to the fast informed bound" begin
        m = tiger()
        @test VOPP(m; num_iterations=4).leaf ≈ vec(maximum(fib(m).alphas; dims=2))
        @test VOPP(m; leaf=zeros(2)).leaf == zeros(2)
    end

    @testset "dense and sparse agree, reproducible" begin
        md, ms = tiger(), tiger(; sparse=true)
        _, id = action_info(tiger_vopp(md; seed=7), initial_belief(md))
        _, is = action_info(tiger_vopp(ms; seed=7), initial_belief(ms))
        @test id.preferences == is.preferences
        p = tiger_vopp(md; seed=3, num_iterations=8)
        q = fork(p, 3)
        @test [action(p, belief_of(md, x)) for x in 0:0.1:1] == [action(q, belief_of(md, x)) for x in 0:0.1:1]
    end

    @testset "budgets" begin
        m = tiger()
        b = initial_belief(m)
        _, info = action_info(VOPP(m; num_iterations=5, num_episodes=64), b)
        @test info.iterations == 5 && !info.full
        _, info = action_info(VOPP(m; num_iterations=10^6, max_time=0.05), b)
        @test 0.05 <= info.seconds < 0.3
        _, info = action_info(VOPP(m; max_belief_nodes=50, max_action_nodes=30), b)
        @test info.full && info.belief_nodes <= 50 && info.action_nodes <= 30
        @test_throws ArgumentError VOPP(m; num_iterations=0)
        @test_throws ArgumentError VOPP(m; eta=0)
    end

    @testset "near-optimal returns on the tiger" begin
        m = tiger()
        μ, se = evaluate(tiger_vopp(m), m; episodes=300, steps=90, seed=1)
        @test μ > TIGER_VALUE - 4se - 2
    end

    @testset "type stability (sparse=$sparse)" for sparse in (false, true)
        m = tiger(; sparse)
        b = initial_belief(m)
        p = VOPP(m; num_iterations=4, num_episodes=32)
        @test_opt target_modules = (POMDPSolvers,) VOPP(m; num_iterations=4)
        @test_opt target_modules = (POMDPSolvers,) action_info(p, b)
        @test_opt target_modules = (POMDPSolvers,) simulate(p, m, Xoshiro(1))
    end
end
