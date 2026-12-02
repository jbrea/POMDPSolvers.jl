# A C entry point for VOPP, to check it compiles with juliac --trim.
using POMDPSolvers

wrap(p::Ptr{T}, dims...) where {T} = unsafe_wrap(Array, p, dims; own=false)

# padded lists in C order: succ (A, S, W) arrives as (W, S, A). Writes the action searched from
# b0 (1-based), its iterations and belief nodes, and the mean and standard error of `episodes` episodes.
Base.@ccallable function ps_vopp(A::Cint, S::Cint, O::Cint, W::Cint, Wo::Cint, succ::Ptr{Int32},
        succ_p::Ptr{Float64}, obs::Ptr{Int32}, obs_p::Ptr{Float64}, R::Ptr{Float64}, discount::Cdouble,
        b0::Ptr{Float64}, num_iterations::Cint, max_time::Cdouble, max_depth::Cint, episodes::Cint,
        seed::Cint, out::Ptr{Float64})::Cint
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
        p = VOPP(m; num_iterations=Int(num_iterations), max_time=Float64(max_time),
                 max_depth=Int(max_depth), seed=Int(seed))
        stage = 3
        a, info = action_info(p, initial_belief(m))
        o = wrap(out, 6)
        o[1], o[2], o[3], o[4] = a, info.iterations, info.belief_nodes, info.seconds
        stage = 4
        μ, se = evaluate(p, m; episodes=Int(episodes), steps=Int(max_depth), seed=Int(seed))
        o[5], o[6] = μ, se
        return Cint(0)
    catch
        return Cint(-10 - stage)
    end
end
