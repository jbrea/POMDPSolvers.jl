"""
    POMDPSolvers

Offline (SARSOP, HSVI2) and online (POMCP, DESPOT, VOPP) solvers for discrete POMDPs with dense or
sparse tables, written to compile into a trimmed shared library (`juliac --trim`): every function
reachable from the C interface is type-stable.
"""
module POMDPSolvers

using LinearAlgebra
using Random
using SparseArrays
using SparseArrays: nonzeroinds

export TabularPOMDP, from_lists, nstates, nactions, nobservations
export BeliefWorkspace, initial_belief, update, branches, sample_state
export AlphaVectors, Sawtooth, best, value, OfflineSolution, ReplayLog, Snapshot, Deadline
export qmdp, fib, blind
export Policy, AlphaVectorPolicy, action, fork, simulate, evaluate
export sample_successor, sample_observation

include("model.jl")
include("beliefs.jl")
include("values.jl")
include("bounds.jl")
include("simulate.jl")

# offline
include("sarsop.jl")
include("hsvi.jl")

# online
include("pomcp.jl")
include("despot.jl")
include("vopp.jl")

end
