using JET

const TIGER_VALUE = 19.3714

# V*(b) by expectimax over all histories up to `horizon` (0 beyond): for tiny models only
function exact_value(m::TabularPOMDP, b::Vector{Float64}, horizon::Int)
    horizon == 0 && return 0.0
    w = BeliefWorkspace(m)
    best = -Inf
    for a in 1:nactions(m)
        v = sum(b[s] * m.reward[s, a] for s in eachindex(b))
        for (_, p, b′) in branches(w, m, b, a)
            p > 1e-12 && (v += m.discount * p * exact_value(m, b′, horizon - 1))
        end
        best = max(best, v)
    end
    return best
end

# a random dense model with Dirichlet(1) rows and rewards in [-1, 1]
function small_pomdp(S, A, O, discount; seed=0)
    rng = Xoshiro(seed)
    dirichlet(n) = (x = -log.(rand(rng, n)); x ./ sum(x))
    T = zeros(S, A, S)
    Z = zeros(A, S, O)
    for s in 1:S, a in 1:A
        T[s, a, :] = dirichlet(S)
        Z[a, s, :] = dirichlet(O)
    end
    return TabularPOMDP(T, Z, 2 .* rand(rng, S, A) .- 1, discount)
end

@testset "hsvi" begin
    @testset "tiger converges to the optimal value ($(sparse ? "sparse" : "dense"))" for sparse in (false, true)
        m = tiger(; sparse)
        sol = solve_hsvi(m; precision=1e-3, max_time=60)
        @test sol.converged
        @test sol.lower_value[1] <= TIGER_VALUE + 1e-3 <= sol.upper_value[1] + 2e-3
        @test sol.upper_value[1] - sol.lower_value[1] <= 1e-3
        @test value(sol.lower, initial_belief(m)) ≈ sol.lower_value[1]
        @test value(sol.upper, initial_belief(m)) ≈ sol.upper_value[1]
        policy = AlphaVectorPolicy(sol.lower)
        beliefs = [[p, 1 - p] for p in (0.5, 0.85, 0.97, 0.03)]
        @test [action(policy, sparse ? SparseVector(b) : b) for b in beliefs] == [1, 1, 3, 2]
        μ, se = evaluate(policy, m; episodes=20_000, steps=200, seed=3)
        @test μ >= sol.lower_value[1] - 4se
        @test sol.trials > 0 && sol.backups >= sol.trials
        @test issorted(first.(sol.trace)) && sol.trace[end][2] ≈ sol.lower_value[1]
    end

    @testset "dense and sparse agree" begin
        for (md, ms) in ((tiger(), tiger(; sparse=true)),
                         (random_pomdp(5, 3, 3), random_pomdp(5, 3, 3; sparse=true)))
            sd = solve_hsvi(md; max_trials=30)
            ss = solve_hsvi(ms; max_trials=30)
            @test sd.trials == ss.trials
            @test sd.lower_value ≈ ss.lower_value rtol = 1e-8
            @test sd.upper_value ≈ ss.upper_value rtol = 1e-8
        end
    end

    @testset "bounds bracket the exact value (seed $seed)" for seed in (0, 1)
        m = small_pomdp(3, 2, 2, 0.6; seed)
        b = fill(1 / 3, 3)
        exact = exact_value(m, b, 10)
        err = 0.6^10 * maximum(abs, m.reward) / 0.4
        sol = solve_hsvi(m; precision=1e-4, max_time=60)
        @test sol.converged
        @test sol.lower_value[1] - 1e-6 <= exact + err
        @test sol.upper_value[1] + 1e-6 >= exact - err
        @test value(sol.lower, b) ≈ sol.lower_value[1]
    end

    @testset "the lower bound is a policy's value" begin
        for (m, budget) in ((random_pomdp(8, 3, 4; sparse=true), 0.5), (load_problem("hallway2"), 1.0))
            sol = solve_hsvi(m; max_time=budget)
            steps = 200
            truncation = m.discount^steps * maximum(abs, m.reward) / (1 - m.discount)
            μ, se = evaluate(AlphaVectorPolicy(sol.lower), m; episodes=2000, steps, seed=5)
            @test μ >= sol.lower_value[1] - 4se - truncation
            @test sol.lower_value[1] <= sol.upper_value[1]
        end
    end

    @testset "several roots" begin
        m = tiger()
        roots = [[0.5, 0.5], [0.9, 0.1]]
        sol = solve_hsvi(m; roots, precision=1e-3)
        @test sol.converged
        @test length(sol.lower_value) == length(sol.upper_value) == 2
        @test all(sol.upper_value .- sol.lower_value .<= 1e-3)
        @test sol.lower_value[1] <= TIGER_VALUE + 1e-3 <= sol.upper_value[1] + 2e-3
        single = solve_hsvi(m; roots=roots[2:2], precision=1e-4)
        @test sol.lower_value[2] <= single.upper_value[1] && single.lower_value[1] <= sol.upper_value[2]
        @test sol.roots[2] == roots[2]
        # sparse roots for a sparse model, given dense
        ss = solve_hsvi(tiger(; sparse=true); roots, precision=1e-3)
        @test ss.lower_value ≈ sol.lower_value rtol = 1e-6
    end

    @testset "budgets" begin
        m = load_problem("tag")
        sol = solve_hsvi(m; max_time=0.5)
        @test !sol.converged
        @test 0.5 <= sol.seconds < 1.5
        @test sol.lower_value[1] <= sol.upper_value[1]
        @test solve_hsvi(m; max_trials=7).trials == 7
        # stagnation: a tolerance no solve can beat stops after the window
        st = solve_hsvi(m; stagnation_tol=1e9, stagnation_window=0.3, max_time=5)
        @test 0.3 <= st.seconds < 1.5
        @test st.stop_reason === :stagnated
        @test sol.stop_reason === :max_time
        @test solve_hsvi(m; max_trials=7).stop_reason === :max_trials
        rp = solve_hsvi(m; max_time=300, relative_precision=0.6)  # ~10 s here; slow CI runners need more
        @test rp.stop_reason === :relative_precision
        @test solve_hsvi(m; max_time=30, stall_tolerance=1e9).stop_reason === :stalled
        h = solve_hsvi(m; max_trials=20, snapshot_trials=[10])
        @test only(h.snapshots).trial == 10
        @test solve_hsvi(m; max_trials=10).lower.alphas == only(h.snapshots).policy.alphas
        @test solve_hsvi(m; max_time=30, interrupted=() -> true).stop_reason === :interrupted
        @test length(solve_hsvi(m; max_time=1).trace) >= 5
        # without room to keep branches, the tree is rebuilt each trial, with the same result
        t = tiger(; sparse=true)
        @test solve_hsvi(t; max_entries=0).lower_value ≈ solve_hsvi(t).lower_value rtol = 1e-6
        @test_throws ArgumentError solve_hsvi(t; roots=Vector{Float64}[])
    end

    @testset "Float32" begin
        T = zeros(2, 3, 2)
        T[:, 1, :] = [1 0; 0 1]
        T[:, 2:3, :] .= 0.5
        Z = fill(0.5, 3, 2, 2)
        Z[1, :, :] = [0.85 0.15; 0.15 0.85]
        m = TabularPOMDP(T, Z, [-1.0 -100.0 10.0; -1.0 10.0 -100.0], 0.95; initial=[0.5, 0.5], float=Float32)
        sol = solve_hsvi(m; precision=1e-2)
        @test sol isa OfflineSolution{Float32}
        @test sol.lower_value[1] <= TIGER_VALUE + 1e-2 <= sol.upper_value[1] + 2e-2
    end

    @testset "benchmark problems, short budgets" begin
        for name in ("hallway2", "tag")
            m = load_problem(name)
            sol = solve_hsvi(m; max_time=2)
            b = initial_belief(m)
            @test sol.trials > 0
            @test value(blind(m), b) - 1e-9 <= sol.lower_value[1] <= sol.upper_value[1]
            @test sol.upper_value[1] <= maximum(fib(m).alphas; dims=2)[:] ⋅ m.initial + 1e-9
        end
    end

    @testset "alpha storage" begin
        m = load_problem("tag")
        s32 = solve_hsvi(m; max_time=3)
        s64 = solve_hsvi(m; max_time=3, alpha_storage=Float64)
        @test all(Float32.(s32.lower.alphas) .== s32.lower.alphas)
        @test value(s32.lower, s32.roots[1]) >= s32.lower_value[1] - 1e-9
        @test s32.lower_value[1] <= s64.upper_value[1] && s64.lower_value[1] <= s32.upper_value[1]
        μ, se = evaluate(AlphaVectorPolicy(s32.lower), m; episodes=2000, steps=300, seed=1)
        @test μ + 4se >= s32.lower_value[1]
        @test_throws ArgumentError solve_hsvi(tiger(; float=Float32); alpha_storage=Float64)
    end

    @testset "type stability" begin
        for sparse in (false, true)
            m = tiger(; sparse)
            @test_opt target_modules = (POMDPSolvers,) solve_hsvi(m; max_trials=5)
            @test_opt target_modules = (POMDPSolvers,) solve_hsvi(m; roots=[initial_belief(m)], max_time=1.0,
                                                                  stagnation_tol=0.1, max_entries=0)
        end
    end
end
