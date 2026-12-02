# A C entry point over DESPOT, to check it compiles with juliac --trim.
using POMDPSolvers

wrap(p::Ptr{T}, dims...) where {T} = unsafe_wrap(Array, p, dims; own=false)

# padded lists in C order: succ (A, S, W) arrives as (W, S, A). `rollout` 0: blind lower bound,
# 1: default policy on the scenarios, 2: majority default policy. out: the action at b0, its root
# lower and upper bounds, trials, nodes, and the mean and standard error of `episodes` episodes.
Base.@ccallable function ps_despot(A::Cint, S::Cint, O::Cint, W::Cint, Wo::Cint, succ::Ptr{Int32},
        succ_p::Ptr{Float64}, obs::Ptr{Int32}, obs_p::Ptr{Float64}, R::Ptr{Float64}, discount::Cdouble,
        b0::Ptr{Float64}, rollout::Cint, num_scenarios::Cint, max_trials::Cint, max_time::Cdouble,
        episodes::Cint, seed::Cint, out::Ptr{Float64})::Cint
    stage = 0
    try
        su = permutedims(wrap(succ, Int(W), Int(S), Int(A)), (3, 2, 1))
        sp = permutedims(wrap(succ_p, Int(W), Int(S), Int(A)), (3, 2, 1))
        ob = permutedims(wrap(obs, Int(Wo), Int(S), Int(A)), (3, 2, 1))
        op = permutedims(wrap(obs_p, Int(Wo), Int(S), Int(A)), (3, 2, 1))
        r = permutedims(wrap(R, Int(A), Int(S)), (2, 1))
        stage = 1
        m = from_lists(su, sp, ob, op, r, discount, Int(O); initial=copy(wrap(b0, Int(S))))
        stage = 2
        upper, bl = fib(m), blind(m)
        b = initial_belief(m)
        o = wrap(out, 7)
        stage = 3
        if rollout == 0
            run_despot!(o, m, b, bl, upper, num_scenarios, max_trials, max_time, episodes, seed)
        else
            lower = DefaultPolicy(qmdp(m); tail=bl, rollout_steps=30, belief=rollout == 2 ? :majority : :scenarios)
            run_despot!(o, m, b, lower, upper, num_scenarios, max_trials, max_time, episodes, seed)
        end
        return Cint(0)
    catch
        return Cint(-10 - stage)
    end
end

function run_despot!(o, m, b, lower, upper, num_scenarios, max_trials, max_time, episodes, seed)
    p = DESPOT(m; lower, upper, num_scenarios=Int(num_scenarios), max_trials=Int(max_trials),
               max_time=Float64(max_time), seed=Int(seed))
    a, info = search(p, b)
    o[1] = a
    o[2] = maximum(info.l)
    o[3] = maximum(info.mu)
    o[4] = info.trials
    o[5] = info.nodes
    μ, se = evaluate(p, m; episodes=Int(episodes), steps=90, seed=Int(seed))
    o[6], o[7] = μ, se
    return nothing
end
