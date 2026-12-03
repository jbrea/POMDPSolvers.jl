# POMDPs.jl's solvers (NativeSARSOP, BasicPOMCP, ARDESPOT) on the benchmark problems:
#
#   julia --project=benchmark/pomdpsjl benchmark/pomdpsjl/pomdpsjl.jl sarsop|sarsop_full <problem> <seconds> <out.json>
#   julia --project=benchmark/pomdpsjl benchmark/pomdpsjl/pomdpsjl.jl pomcp|despot <problem> <seconds per step> <episodes> <out.json>
#
# NativeSARSOP's policy is saved next to the result and simulated later with every other solver's
# (`python external.py evaluate`). "sarsop" uses NativeSARSOP's defaults, which stop each initial
# bound after 1 s; "sarsop_full" runs the initial bounds to convergence.

using POMDPs, POMDPTools, NativeSARSOP, BasicPOMCP, ARDESPOT
using NPZ, JSON, Random, SparseArrays, Statistics

const PROBLEMS = joinpath(@__DIR__, "..", "problems")

# A problem from its padded lists, through the explicit POMDPs.jl interface.
struct NPZPOMDP <: POMDP{Int,Int,Int}
    T::Vector{SparseMatrixCSC{Float64,Int}}   # T[a][s′, s]
    Z::Vector{SparseMatrixCSC{Float64,Int}}   # Z[a][o, s′]
    R::Matrix{Float64}
    b0::Vector{Float64}
    discount::Float64
end

function lists_to_csc(idx, p, nrows)
    I, J, V = Int[], Int[], Float64[]
    for j in axes(idx, 1), k in axes(idx, 2)
        p[j, k] == 0 && continue
        push!(I, idx[j, k] + 1); push!(J, j); push!(V, p[j, k])
    end
    return sparse(I, J, V, nrows, size(idx, 1))
end

function NPZPOMDP(name::AbstractString)
    d = npzread(joinpath(PROBLEMS, "$name.npz"))
    A, S = size(d["succ"], 1), size(d["succ"], 2)
    O = Int(d["num_observations"])
    T = [lists_to_csc(d["succ"][a, :, :], d["succ_p"][a, :, :], S) for a in 1:A]
    Z = [lists_to_csc(d["obs"][a, :, :], d["obs_p"][a, :, :], O) for a in 1:A]
    b0 = Vector{Float64}(d["start"])
    return NPZPOMDP(T, Z, Matrix{Float64}(d["reward"]), b0 ./ sum(b0), Float64(d["discount"]))
end

column(A, j) = (r = nzrange(A, j); SparseCat(rowvals(A)[r], nonzeros(A)[r]))

POMDPs.states(m::NPZPOMDP) = 1:size(m.R, 1)
POMDPs.actions(m::NPZPOMDP) = 1:size(m.R, 2)
POMDPs.observations(m::NPZPOMDP) = 1:size(first(m.Z), 1)
POMDPs.stateindex(::NPZPOMDP, s::Int) = s
POMDPs.actionindex(::NPZPOMDP, a::Int) = a
POMDPs.obsindex(::NPZPOMDP, o::Int) = o
POMDPs.discount(m::NPZPOMDP) = m.discount
POMDPs.isterminal(::NPZPOMDP, ::Int) = false
POMDPs.transition(m::NPZPOMDP, s::Int, a::Int) = column(m.T[a], s)
POMDPs.observation(m::NPZPOMDP, a::Int, sp::Int) = column(m.Z[a], sp)
POMDPs.reward(m::NPZPOMDP, s::Int, a::Int) = m.R[s, a]
POMDPs.initialstate(m::NPZPOMDP) = SparseCat(findall(>(0), m.b0), m.b0[m.b0 .> 0])

function episode_returns(m, planner, episodes, steps; seed=1)
    up = DiscreteUpdater(m)
    rets = Float64[]
    for i in 1:episodes
        sim = RolloutSimulator(max_steps=steps, rng=MersenneTwister(seed + i))
        push!(rets, simulate(sim, m, planner, up))
    end
    return rets
end

# NativeSARSOP's loop, recording the root bounds at checkpoints
# full_init: the initial blind and FIB bounds run to convergence; by default NativeSARSOP stops each
# after 1 s, and a FIB iterate cut short need not bound the optimal value from above
function run_sarsop(name, max_time, out; full_init=false)
    m = NPZPOMDP(name)
    t0 = time()
    solver = if full_init
        SARSOPSolver(max_time=max_time, verbose=false, precision=1e-3,
                     init_lower=NativeSARSOP.BlindLowerBound(bel_res=1e-2, max_time=Inf),
                     init_upper=NativeSARSOP.FastInformedBound(bel_res=1e-2, max_time=Inf))
    else
        SARSOPSolver(max_time=max_time, verbose=false, precision=1e-3)
    end
    tree = NativeSARSOP.SARSOPTree(solver, m)
    init_seconds = time() - t0
    checkpoints = filter(<=(max_time), [1.0, 3.0, 10.0, 30.0, 60.0, 100.0, 300.0, 600.0, 1000.0])
    trace = Any[]
    iter = 0
    next = 1
    while time() - t0 < max_time && NativeSARSOP.root_diff(tree) > solver.precision
        NativeSARSOP.sample!(solver, tree)
        NativeSARSOP.backup!(tree)
        NativeSARSOP.prune!(solver, tree)
        iter += 1
        while next <= length(checkpoints) && time() - t0 >= checkpoints[next]
            push!(trace, (checkpoints[next], tree.V_lower[1], tree.V_upper[1], iter))
            next += 1
        end
    end
    seconds = time() - t0
    push!(trace, (seconds, tree.V_lower[1], tree.V_upper[1], iter))
    alphas = reduce(hcat, getproperty.(tree.Γ, :alpha))
    policy = replace(out, r"\.json$" => ".npz")
    mkpath(dirname(out))
    npzwrite(policy, Dict("alphas" => permutedims(alphas), "actions" => getproperty.(tree.Γ, :action) .- 1))
    result = Dict("problem" => name, "solver" => full_init ? "NativeSARSOP (full initial bounds)" : "NativeSARSOP",
                  "budget" => max_time, "init_seconds" => init_seconds, "seconds" => seconds, "iterations" => iter,
                  "lower" => tree.V_lower[1], "upper" => tree.V_upper[1], "alphas" => length(tree.Γ),
                  "trace" => trace, "policy" => basename(policy))
    mkpath(dirname(out))
    write(out, JSON.json(result, 1))
    println(result)
end

function run_online(kind, name, seconds_per_step, episodes, out)
    m = NPZPOMDP(name)
    g = discount(m)
    depth = min(ceil(Int, log(1e-3) / log(g)), 90)
    span = maximum(m.R) - minimum(m.R)
    planner = if kind == "pomcp"
        c = span * (1 - g^depth) / (1 - g)
        solve(POMCPSolver(tree_queries=typemax(Int), max_time=seconds_per_step, c=c, max_depth=depth,
                          rng=MersenneTwister(7), estimate_value=RolloutEstimator(RandomSolver(MersenneTwister(8))),
                          tree_in_info=false), m)
    else
        # bounds as ARDESPOT's documentation suggests: a random default policy below, the MDP value above
        lb = DefaultPolicyLB(RandomPolicy(m; rng=MersenneTwister(10)))
        ub = (pomdp, b) -> maximum(m.R) / (1 - g)
        solve(DESPOTSolver(K=500, D=depth, lambda=0.01, T_max=seconds_per_step, bounds=IndependentBounds(lb, ub; check_terminal=false),
                           rng=MersenneTwister(9), bounds_warnings=false, default_action=1), m)
    end
    t = time()
    rets = episode_returns(m, planner, episodes, depth)
    result = Dict("problem" => name, "planner" => kind == "pomcp" ? "BasicPOMCP" : "ARDESPOT", "seconds_per_step" => seconds_per_step,
                  "episodes" => episodes, "steps" => depth, "mean" => mean(rets), "se" => std(rets) / sqrt(length(rets)),
                  "wall" => time() - t)
    mkpath(dirname(out))
    write(out, JSON.json(result, 1))
    println(result)
end

if abspath(PROGRAM_FILE) == @__FILE__
    kind = ARGS[1]
    if kind == "sarsop" || kind == "sarsop_full"
        run_sarsop(ARGS[2], parse(Float64, ARGS[3]), ARGS[4]; full_init=kind == "sarsop_full")
    else
        run_online(kind, ARGS[2], parse(Float64, ARGS[3]), parse(Int, ARGS[4]), ARGS[5])
    end
end
