# Shared by offline.jl and online.jl: a benchmark problem from benchmark/problems/<name>.npz
# (written by `python external.py prepare`), and the result files.

using POMDPSolvers, NPZ, JSON

const PROBLEMS = joinpath(@__DIR__, "problems")

function load_problem(name::AbstractString)
    d = npzread(joinpath(PROBLEMS, "$name.npz"))
    return from_lists(d["succ"], d["succ_p"], d["obs"], d["obs_p"], d["reward"], d["discount"],
                      Int(d["num_observations"]); initial=d["start"])
end

"""Steps of an evaluation episode: the effective horizon (discount^t < 1e-3), at most `cap`."""
horizon(m; cap=1000) = min(ceil(Int, log(1e-3) / log(m.discount)), cap)

function write_result(out, result)
    mkpath(dirname(out))
    write(out, JSON.json(result, 1))
    println(JSON.json(result))
end
