# POMDPSolvers.jl's online planners with a time budget per step: the mean discounted return over
# episodes of min(horizon, 90) steps from the start belief, on one thread.
#
#   julia --project=benchmark benchmark/online.jl pomcp|despot|vopp <problem> <seconds per step> <episodes> <out.json>
#
# DESPOT gets the fast informed bound above and the alpha vectors of a 10 s SARSOP solve below,
# computed once before the episodes (outside the per-step budget).

include("common.jl")

function planner(kind, m, seconds, depth)
    if kind == "pomcp"
        return POMCP(m; num_simulations=typemax(Int), max_time=seconds, max_depth=depth)
    elseif kind == "despot"
        lower = solve_sarsop(m; max_time=10.0).lower
        return DESPOT(m; lower, upper=fib(m), max_trials=typemax(Int), max_nodes=1 << 18, max_time=seconds,
                      max_depth=depth)
    else
        return VOPP(m; num_iterations=typemax(Int) >> 4, max_time=seconds, max_depth=depth)
    end
end

function main(kind, name, seconds, episodes, out)
    tiger = load_problem("tiger")
    evaluate(planner(kind, tiger, 0.01, 10), tiger; episodes=2, steps=3)  # compile first
    m = load_problem(name)
    depth = horizon(m; cap=90)
    setup = @elapsed p = planner(kind, m, seconds, depth)
    wall = @elapsed μ, se = evaluate(p, m; episodes, steps=depth, seed=1)
    write_result(out, Dict("problem" => name, "planner" => "POMDPSolvers.jl $(uppercase(kind))",
                           "seconds_per_step" => seconds, "episodes" => episodes, "steps" => depth, "mean" => μ,
                           "se" => se, "setup" => setup, "wall" => wall))
end

main(ARGS[1], ARGS[2], parse(Float64, ARGS[3]), parse(Int, ARGS[4]), ARGS[5])
