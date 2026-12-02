using POMDPSolvers
using POMDPSolvers: add_point!
using LinearAlgebra, Random, SparseArrays, Test

include("problems.jl")

@testset "POMDPSolvers" begin
    include("test_core.jl")
    include("test_stability.jl")
    include("test_sarsop.jl")
    include("test_hsvi.jl")
    include("test_pomcp.jl")
    include("test_despot.jl")
    include("test_vopp.jl")
end
