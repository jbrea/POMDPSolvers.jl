# A C entry point for HSVI2, to check it compiles with juliac --trim.
using POMDPSolvers

wrap(p::Ptr{T}, dims...) where {T} = unsafe_wrap(Array, p, dims; own=false)

# Model as padded lists in C order (succ (A, S, W) arrives as (W, S, A)), `nroots` starting beliefs
# (nroots, S) in C order. Writes the root bounds into lower and upper (nroots each), and into
# stats: trials, backups, seconds, converged, number of alpha vectors. The alpha vectors go into
# alphas (capacity, S) in C order with their actions (0-based), if they fit. Returns 0, or a
# negative code: -1 if the vectors did not fit, -10 - stage on an error.
Base.@ccallable function ps_hsvi(A::Cint, S::Cint, O::Cint, W::Cint, Wo::Cint, succ::Ptr{Int32},
        succ_p::Ptr{Float64}, obs::Ptr{Int32}, obs_p::Ptr{Float64}, R::Ptr{Float64}, discount::Cdouble,
        nroots::Cint, roots::Ptr{Float64}, precision::Cdouble, max_time::Cdouble, max_trials::Cint,
        lower::Ptr{Float64}, upper::Ptr{Float64}, stats::Ptr{Float64}, capacity::Cint, alphas::Ptr{Float64},
        actions::Ptr{Int32})::Cint
    stage = 0
    try
        su = permutedims(wrap(succ, Int(W), Int(S), Int(A)), (3, 2, 1))
        sp = permutedims(wrap(succ_p, Int(W), Int(S), Int(A)), (3, 2, 1))
        ob = permutedims(wrap(obs, Int(Wo), Int(S), Int(A)), (3, 2, 1))
        op = permutedims(wrap(obs_p, Int(Wo), Int(S), Int(A)), (3, 2, 1))
        r = permutedims(wrap(R, Int(A), Int(S)), (2, 1))
        rs = wrap(roots, Int(S), Int(nroots))
        stage = 1
        m = from_lists(su, sp, ob, op, r, discount, Int(O); initial=rs[:, 1])
        stage = 2
        bs = [rs[:, i] for i in 1:Int(nroots)]
        sol = solve_hsvi(m; roots=bs, precision, max_time, max_trials=Int(max_trials))
        stage = 3
        lo, up, st = wrap(lower, Int(nroots)), wrap(upper, Int(nroots)), wrap(stats, 5)
        lo .= sol.lower_value
        up .= sol.upper_value
        K = length(sol.lower)
        st .= (sol.trials, sol.backups, sol.seconds, sol.converged, K)
        K <= capacity || return Cint(-1)
        α, acts = wrap(alphas, Int(S), Int(capacity)), wrap(actions, Int(capacity))
        for k in 1:K
            α[:, k] .= view(sol.lower.alphas, :, k)
            acts[k] = sol.lower.actions[k] - 1
        end
        return Cint(0)
    catch
        return Cint(-10 - stage)
    end
end
