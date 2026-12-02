# Type stability: JET reports any runtime dispatch reachable from these calls. Every function the
# C interface reaches belongs here, since `juliac --trim` cannot compile dynamic dispatch.

using JET

@testset "type stability" begin
    rng = Xoshiro(1)
    for sparse in (false, true)
        m = tiger(; sparse)
        w = BeliefWorkspace(m)
        b = initial_belief(m)
        @test_opt target_modules = (POMDPSolvers,) update(w, m, b, 1, 1)
        @test_opt target_modules = (POMDPSolvers,) branches(w, m, b, 1)
        @test_opt target_modules = (POMDPSolvers,) qmdp(m)
        @test_opt target_modules = (POMDPSolvers,) fib(m)
        @test_opt target_modules = (POMDPSolvers,) blind(m)
        @test_opt target_modules = (POMDPSolvers,) value(qmdp(m), b)
        @test_opt target_modules = (POMDPSolvers,) simulate(AlphaVectorPolicy(qmdp(m)), m, rng)
    end
end
