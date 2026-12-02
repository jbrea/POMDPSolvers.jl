# A minimal C entry point over the core, to check it compiles with juliac --trim.
using POMDPSolvers

wrap(p::Ptr{T}, dims...) where {T} = unsafe_wrap(Array, p, dims; own=false)

# padded lists in C order: succ (A, S, W) arrives as (W, S, A)
Base.@ccallable function ps_trimcheck(A::Cint, S::Cint, O::Cint, W::Cint, Wo::Cint, succ::Ptr{Int32},
        succ_p::Ptr{Float64}, obs::Ptr{Int32}, obs_p::Ptr{Float64}, R::Ptr{Float64}, discount::Cdouble,
        b0::Ptr{Float64}, out::Ptr{Float64})::Cint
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
        b = initial_belief(m)
        stage = 3
        o = wrap(out, 5)
        o[1] = value(qmdp(m), b)
        stage = 4
        o[2] = value(fib(m), b)
        stage = 5
        o[3] = value(blind(m), b)
        stage = 6
        μ, se = evaluate(AlphaVectorPolicy(fib(m)), m; episodes=1000, steps=100, seed=1)
        o[4], o[5] = μ, se
        return Cint(0)
    catch
        return Cint(-10 - stage)
    end
end
