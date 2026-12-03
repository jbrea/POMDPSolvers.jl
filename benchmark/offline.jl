# POMDPSolvers.jl's offline solvers with a time budget: the bounds at the start belief, and the
# final policy's alpha vectors (evaluated later, as every solver's, by `python external.py evaluate`).
#
#   julia --project=benchmark benchmark/offline.jl sarsop|hsvi <problem> <seconds> <out.json>

include("common.jl")

function main(algorithm, name, budget, out)
    m = load_problem(name)
    solve = algorithm == "sarsop" ? solve_sarsop : solve_hsvi
    solve(load_problem("tiger"); max_time=1.0)  # compile first
    t0 = time()
    sol = solve(m; max_time=budget, precision=1e-3)
    seconds = time() - t0
    policy = replace(out, r"\.json$" => ".npz")
    mkpath(dirname(out))
    npzwrite(policy, Dict("alphas" => permutedims(sol.lower.alphas), "actions" => sol.lower.actions .- 1))
    write_result(out, Dict("problem" => name, "solver" => "POMDPSolvers.jl $(uppercase(algorithm))",
                           "budget" => budget, "seconds" => seconds, "lower" => sol.lower_value[1],
                           "upper" => sol.upper_value[1], "alphas" => length(sol.lower.actions),
                           "trials" => sol.trials, "stop" => String(sol.stop_reason), "policy" => basename(policy)))
end

main(ARGS[1], ARGS[2], parse(Float64, ARGS[3]), ARGS[4])
