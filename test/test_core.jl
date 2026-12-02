@testset "model" begin
    m = tiger()
    @test (nstates(m), nactions(m), nobservations(m)) == (2, 3, 2)
    @test m isa TabularPOMDP{Float64,Matrix{Float64}}
    @test tiger(; sparse=true) isa TabularPOMDP{Float64,SparseMatrixCSC{Float64,Int}}

    bad = zeros(2, 3, 2)
    @test_throws ArgumentError TabularPOMDP(bad, ones(3, 2, 2) ./ 2, zeros(2, 3), 0.95)
    @test_throws ArgumentError TabularPOMDP(tiger().trans, tiger().obs, zeros(2, 3), 1.0, [0.5, 0.5])
    @test_throws DimensionMismatch TabularPOMDP(tiger().trans, tiger().obs, zeros(3, 3), 0.95, [0.5, 0.5])

    # padded lists, zero-based, with zero-probability padding
    succ = zeros(Int32, 1, 2, 2)
    succ[1, 1, :] = [0, 1]
    succ[1, 2, :] = [1, 0]
    succ_p = zeros(1, 2, 2)
    succ_p[1, 1, :] = [0.25, 0.75]
    succ_p[1, 2, :] = [1.0, 0.0]
    obs = zeros(Int32, 1, 2, 1)
    obs_p = ones(1, 2, 1)
    ml = from_lists(succ, succ_p, obs, obs_p, zeros(2, 1), 0.9, 1)
    @test Matrix(ml.trans[1]) == [0.25 0.0; 0.75 1.0]

    # sampling: zero entries are never drawn, u beyond the total gives the last entry
    for P in ([0.0 0.5; 0.3 0.0; 0.7 0.5], sparse([0.0 0.5; 0.3 0.0; 0.7 0.5]))
        c = POMDPSolvers.ColumnSampler(P)
        @test [POMDPSolvers.draw(c, 1, u) for u in (0.0, 0.29, 0.31, 0.99, 1.0)] == [2, 2, 3, 3, 3]
        @test [POMDPSolvers.draw(c, 2, u) for u in (0.0, 0.49, 0.51, 1.0)] == [1, 1, 3, 3]
    end
    rng = Xoshiro(1)
    counts = zeros(Int, 2)
    for _ in 1:100_000
        counts[sample_successor(ml, 1, 1, rand(rng))] += 1
    end
    @test counts[2] / 100_000 ≈ 0.75 atol = 0.01
end

@testset "beliefs, dense and sparse" begin
    for sparse in (false, true)
        m = tiger(; sparse)
        w = BeliefWorkspace(m)
        b = initial_belief(m)
        @test b isa (sparse ? SparseVector{Float64,Int} : Vector{Float64})
        b1, p = update(w, m, b, 1, 1)
        @test p ≈ 0.5
        @test collect(b1) ≈ [0.85, 0.15]
        b2, p2 = update(w, m, b1, 1, 1)
        @test b2[1] ≈ 0.85^2 / (0.85^2 + 0.15^2)
        @test p2 ≈ 0.85 * 0.85 + 0.15 * 0.15
        br = branches(w, m, b1, 1)
        @test [o for (o, _, _) in br] == [1, 2]
        @test sum(p for (_, p, _) in br) ≈ 1
        @test collect(br[1][3]) ≈ collect(b2)
    end

    # dense and sparse agree on a model with full support
    md, ms = random_pomdp(6, 3, 4), random_pomdp(6, 3, 4; sparse=true)
    wd, ws = BeliefWorkspace(md), BeliefWorkspace(ms)
    bd, bs = initial_belief(md), initial_belief(ms)
    for (a, o) in ((1, 2), (3, 4), (2, 1))
        bd, pd = update(wd, md, bd, a, o)
        bs, ps = update(ws, ms, bs, a, o)
        @test pd ≈ ps
        @test bd ≈ collect(bs)
    end
    @test sum(p for (_, p, _) in branches(wd, md, bd, 2)) ≈ 1
end

@testset "bounds" begin
    for sparse in (false, true)
        m = tiger(; sparse)
        b = initial_belief(m)
        vq, vf, vb = value(qmdp(m), b), value(fib(m), b), value(blind(m), b)
        @test vb <= vf <= vq
        # the tiger's optimal value from the uniform belief is about 19.37 (Cassandra's solution)
        @test vb < 19.37 < vf
    end
    m = random_pomdp(8, 3, 3)
    ms = random_pomdp(8, 3, 3; sparse=true)
    @test qmdp(m).alphas ≈ qmdp(ms).alphas
    @test fib(m).alphas ≈ fib(ms).alphas
    @test blind(m).alphas ≈ blind(ms).alphas
    @test all(fib(m).alphas .<= qmdp(m).alphas .+ 1e-9)

    # iterates cut short stay valid bounds: above the converged FIB, below the converged blind values
    # (NativeSARSOP's FIB, stopped after its default 1 s, falls below the optimal value)
    for name in ("hallway2", "tag")
        mp = load_problem(name)
        full_fib, full_blind = fib(mp).alphas, blind(mp).alphas
        for k in (1, 3, 10)
            @test all(fib(mp; maxiter=k).alphas .>= full_fib .- 1e-9)
            @test all(blind(mp; maxiter=k).alphas .<= full_blind .+ 1e-9)
        end
    end
end

@testset "sawtooth" begin
    U = Sawtooth([10.0, 10.0], Vector{Float64})
    @test value(U, [0.5, 0.5]) ≈ 10
    @test add_point!(U, [0.5, 0.5], 6.0)
    @test value(U, [0.5, 0.5]) ≈ 6
    @test value(U, [1.0, 0.0]) ≈ 10          # corners stay
    @test value(U, [0.75, 0.25]) ≈ 8         # halfway along the tooth
    @test !add_point!(U, [1.0, 0.0], 12.0)   # does not lower the bound
end

@testset "simulation" begin
    m = tiger()
    policy = AlphaVectorPolicy(qmdp(m))
    μ1, se1 = evaluate(policy, m; episodes=2000, steps=60, seed=3)
    μ2, _ = evaluate(policy, m; episodes=2000, steps=60, seed=3)
    @test μ1 == μ2
    @test se1 > 0
    # QMDP listens until it is sure enough, which on the tiger is nearly optimal (19.37), and no
    # policy beats the upper bound
    @test 15 < μ1 < value(qmdp(m), initial_belief(m))
end

@testset "benchmark problems load" begin
    for name in ("tiger", "hallway2", "tag")
        m = load_problem(name)
        @test m isa TabularPOMDP{Float64,SparseMatrixCSC{Float64,Int}}
        b = initial_belief(m)
        @test value(blind(m), b) <= value(fib(m), b) <= value(qmdp(m), b) + 1e-9
    end
end
