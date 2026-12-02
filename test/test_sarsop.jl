using JET

# the tiger's optimal value at the uniform belief, discount 0.95
const TIGER_VALUE = 19.3713

@testset "sarsop" begin
    @testset "tiger converges, dense and sparse agree" begin
        sols = [solve_sarsop(tiger(; sparse); precision=1e-3) for sparse in (false, true)]
        for sol in sols
            @test sol.converged
            @test sol.upper_value[1] - sol.lower_value[1] < 1e-3
            @test sol.lower_value[1] <= TIGER_VALUE + 1e-3 <= sol.upper_value[1] + 2e-3
            @test sol.lower_value[1] ≈ TIGER_VALUE atol = 2e-3
            # the returned bounds hold at the root
            b = sol.roots[1]
            @test value(sol.lower, b) >= sol.lower_value[1] - 1e-9
            @test value(sol.upper, b) >= sol.upper_value[1] - 1e-9
        end
        @test sols[1].lower_value ≈ sols[2].lower_value
        @test sols[1].upper_value ≈ sols[2].upper_value
        @test sols[1].trials == sols[2].trials

        md, ms = random_pomdp(6, 2, 3), random_pomdp(6, 2, 3; sparse=true)
        sd, ss = solve_sarsop(md; precision=1e-2, max_time=20), solve_sarsop(ms; precision=1e-2, max_time=20)
        @test sd.converged && ss.converged
        @test sd.lower_value[1] ≈ ss.lower_value[1] atol = 1e-2
        @test sd.upper_value[1] ≈ ss.upper_value[1] atol = 1e-2
    end

    @testset "bounds are valid" begin
        for m in (tiger(), random_pomdp(6, 2, 3; sparse=true))
            sol = solve_sarsop(m; max_trials=5)       # far from converged
            μ, se = evaluate(AlphaVectorPolicy(sol.lower), m; episodes=20_000, steps=300, seed=3)
            @test μ + 4se >= sol.lower_value[1]
            # the value lies between the bounds of a converged solve
            ref = solve_sarsop(m; precision=1e-2, max_time=20)
            @test sol.lower_value[1] <= ref.upper_value[1] + 1e-9
            @test sol.upper_value[1] >= ref.lower_value[1] - 1e-9
        end
    end

    @testset "several roots" begin
        m = tiger(; sparse=true)
        roots = [[0.5, 0.5], [0.85, 0.15], [0.03, 0.97]]
        sol = solve_sarsop(m; roots, precision=1e-3)
        @test sol.converged
        @test length(sol.lower_value) == length(sol.upper_value) == 3
        @test all(sol.upper_value .- sol.lower_value .< 1e-3)
        for (i, b) in enumerate(roots)
            @test value(sol.lower, sparsevec(b)) >= sol.lower_value[i] - 1e-9
            single = solve_sarsop(m; roots=[b], precision=1e-3)
            @test single.lower_value[1] ≈ sol.lower_value[i] atol = 2e-3
        end
        @test sol.lower_value[1] ≈ TIGER_VALUE atol = 2e-3
        @test sol.lower_value[3] > sol.lower_value[1]       # knowing where the tiger is helps
    end

    @testset "stopping" begin
        m = load_problem("tag")
        sol = solve_sarsop(m; max_time=1.0)
        @test !sol.converged
        @test sol.seconds < 1.3
        @test sol.trace[end][1] <= sol.seconds
        times = first.(sol.trace)
        @test issorted(times)
        @test issorted(getindex.(sol.trace, 2))                  # the mean lower bound only rises
        @test issorted(getindex.(sol.trace, 3); rev=true)        # the mean upper bound only falls
        @test all(diff(times[1:end-2]) .>= 0.1 - 1e-9)     # a point per 0.1 s or per trial, the rarer
        @test length(sol.trace) >= 5

        @test solve_sarsop(m; max_trials=3).trials == 3
        # a lower bound that stops rising: here, any rise below 1e9 counts as none
        st = solve_sarsop(m; max_time=30, stagnation_window=0.5, stagnation_tol=1e9)
        @test !st.converged
        @test 0.5 <= st.seconds < 2
        @test st.stop_reason === :stagnated
        @test sol.stop_reason === :max_time
        @test solve_sarsop(m; max_trials=3).stop_reason === :max_trials
        @test solve_sarsop(tiger(); precision=1e-3).stop_reason === :precision
    end

    @testset "convergence tests" begin
        m = load_problem("tag")
        # the mean gap within 60% of the value
        rp = solve_sarsop(m; max_time=30, relative_precision=0.6)
        @test rp.stop_reason === :relative_precision && !rp.converged
        _, lo, hi = rp.trace[end]
        @test hi - lo <= 0.6 * max(abs(lo), abs(hi)) + 1e-9
        # a gap that must close by more than the value in the last half of the time: from 1 s on
        st = solve_sarsop(m; max_time=30, stall_tolerance=1e9)
        @test st.stop_reason === :stalled
        @test 1.0 <= st.seconds < 2
        # no copy unless one is asked for; after trial counts, or times
        @test isempty(solve_sarsop(m; max_trials=5).snapshots)
        h = solve_sarsop(m; max_trials=20, snapshot_trials=[10, 5])
        @test [x.trial for x in h.snapshots] == [5, 10]
        @test all(x -> x.seconds <= h.seconds && length(x.policy) <= length(h.lower), h.snapshots)
        ht = solve_sarsop(m; max_time=1.0, snapshot_seconds=[0.5])
        @test length(ht.snapshots) == 1
        @test 0.5 <= ht.snapshots[1].seconds < 0.7 && 0 < ht.snapshots[1].trial < ht.trials
        # the copy is the policy as it was: a rerun stopped there (with the same earlier snapshot,
        # whose complete prune is part of the solve) has the same vectors
        again = solve_sarsop(m; max_trials=10, snapshot_trials=[5])
        @test again.lower.alphas == h.snapshots[2].policy.alphas
        @test again.lower.actions == h.snapshots[2].policy.actions
        # stopped from outside, at the next look
        calls = Ref(0)
        int = solve_sarsop(m; max_time=30, interrupted=() -> (calls[] += 1) >= 3)
        @test int.stop_reason === :interrupted && int.seconds < 2
    end

    @testset "replaying a solve" begin
        # at 1e-9 prunings are cut short, and the point pruning after a cut checks the slice again
        for (name, precision) in (("tag", 1e-3), ("tag", 1e-9), ("hallway2", 1e-3))
            has_problem(name) || continue
            m = load_problem(name)
            sol = solve_sarsop(m; max_time=3.0, precision, snapshot_seconds=[1.5])
            @test any(>=(0), sol.replay.prunes)            # it pruned
            # the same trials and prunings, without the clock: the same policies
            re = solve_sarsop(m; precision, replay=sol.replay, snapshot_trials=[sol.snapshots[1].trial])
            @test re.trials == sol.trials && re.stop_reason === :max_trials
            @test re.lower.alphas == sol.lower.alphas && re.lower.actions == sol.lower.actions
            @test re.lower_value == sol.lower_value && re.upper_value == sol.upper_value
            @test re.snapshots[1].policy.alphas == sol.snapshots[1].policy.alphas
            @test re.replay.prunes == sol.replay.prunes && re.replay.trials == sol.replay.trials
        end
    end

    @testset "final prune" begin
        m = load_problem("hallway2")
        a = solve_sarsop(m; max_time=3.0, final_prune=false)
        b = solve_sarsop(m; replay=a.replay)                 # the same solve, then pruned completely
        @test length(b.lower) <= length(a.lower)  # Hallway2 may keep every vector
        @test b.lower_value == a.lower_value && b.upper_value == a.upper_value
        for r in b.roots
            @test value(b.lower, r) ≈ value(a.lower, r) atol = 1e-9
        end
        # every kept vector is still a lower bound: the policy's value does not fall below the root's
        μ, se = evaluate(AlphaVectorPolicy(b.lower), m; episodes=1000, steps=1000, seed=2)
        @test μ + 4se >= b.lower_value[1] - 0.01         # γ = 0.99: 1000 steps leave out 4e-5 of the value
        # a snapshot's complete prune is in the log, so a replay that asks for no snapshot repeats it
        c = solve_sarsop(m; max_time=3.0, snapshot_seconds=[1.0])
        @test length(c.replay.full_prunes) == 1
        @test length(only(c.snapshots).policy) <= length(c.lower) + 100
        d = solve_sarsop(m; replay=c.replay)
        @test d.lower.alphas == c.lower.alphas && d.replay.full_prunes == c.replay.full_prunes
        @test_throws ArgumentError solve_sarsop(m; prune_share=2.0)
        # the share can be set
        @test solve_sarsop(m; max_trials=50, prune_share=0.0).trials == 50
    end

    @testset "benchmark problems" begin
        # name => (a lower bound on the optimal value, an upper bound), from APPL's long runs
        known = Dict("hallway2" => (0.2, 1.0), "tag" => (-7.0, -5.0))
        for (name, (lo, hi)) in known
            has_problem(name) || continue
            m = load_problem(name)
            sol = solve_sarsop(m; max_time=5)
            L, U = sol.lower_value[1], sol.upper_value[1]
            @test lo <= L <= U
            @test U >= hi - 4      # loose: the upper bound converges slowly
            @test sol.backups > 100
            μ, se = evaluate(AlphaVectorPolicy(sol.lower), m; episodes=2000, steps=300, seed=1)
            @test μ + 4se >= L
        end
    end

    @testset "alpha storage" begin
        m = load_problem("tag")
        s32 = solve_sarsop(m; max_time=3)                          # Float32 storage, the default
        s64 = solve_sarsop(m; max_time=3, alpha_storage=Float64)
        @test eltype(s32.lower.alphas) == Float64                   # handed back in the model's type
        @test all(Float32.(s32.lower.alphas) .== s32.lower.alphas)  # ... with Float32 values
        b = s32.roots[1]
        @test value(s32.lower, b) >= s32.lower_value[1] - 1e-9
        @test s32.lower_value[1] <= s64.upper_value[1] && s64.lower_value[1] <= s32.upper_value[1]
        @test s32.lower_value[1] ≈ s64.lower_value[1] atol = 0.2
        μ, se = evaluate(AlphaVectorPolicy(s32.lower), m; episodes=2000, steps=300, seed=1)
        @test μ + 4se >= s32.lower_value[1]
        @test_throws ArgumentError solve_sarsop(tiger(; float=Float32); alpha_storage=Float64)
    end

    @testset "an alpha prune in many short slices" begin
        using POMDPSolvers: SarsopTree, node!, isfringe, backup!, trial!, prune_alphas!, refresh_lower!
        m = load_problem("tag")
        t = SarsopTree(m, blind(m), fib(m), true, Float32)
        root = node!(t, initial_belief(m))
        isfringe(t, root) && backup!(t, root)
        for _ in 1:40
            trial!(t, root, 0.5, 0.5, Deadline(Inf))
        end
        refresh_lower!(t, root)
        before, K = t.lower[root], t.nalpha
        t.last_prune_alphas = 0
        calls = 0
        while true
            prune_alphas!(t, [root], 0.1, Deadline(0.0))           # one node a call
            calls += 1
            t.prune_active || break
            calls % 5 == 0 && trial!(t, root, 0.5, 0.5, Deadline(Inf))   # vectors added mid-walk
        end
        @test calls > 10
        @test t.prunes == 1
        @test t.nalpha < t.next_id - 1                              # vectors were removed
        @test K > 0
        @test refresh_lower!(t, root) >= before - 1e-9             # the root keeps its bound
        for n in eachindex(t.beliefs)
            isfringe(t, n) && continue
            @test refresh_lower!(t, n) <= t.upper[n] + 1e-6
        end
    end

    @testset "type stability" begin
        for sparse in (false, true)
            m = tiger(; sparse)
            @test_opt target_modules = (POMDPSolvers,) solve_sarsop(m; max_trials=2)
            @test_opt target_modules = (POMDPSolvers,) solve_sarsop(m; roots=[initial_belief(m)], max_time=0.1,
                                                                      stagnation_window=1.0, stagnation_tol=1e-3)
        end
    end
end
