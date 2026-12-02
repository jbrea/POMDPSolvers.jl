# A C entry point for SARSOP, to check that it compiles with juliac --trim.
using POMDPSolvers
using SparseArrays

wrap(p::Ptr{T}, dims...) where {T} = unsafe_wrap(Array, p, dims; own=false)

# Model as padded lists in C order: succ (A, S, W) arrives as (W, S, A). `roots` holds `nroots`
# beliefs of S entries each. Writes each root's bounds to `lower` and `upper`, and
# (trials, backups, number of alpha vectors, seconds, converged) to `stats`; the alpha vectors go
# to `alphas` (S × cap, a vector per column) and their 1-based actions to `actions` if they fit.
# Returns 0, 1 if the vectors did not fit, or a negative code for the stage that failed.
Base.@ccallable function ps_sarsop(A::Cint, S::Cint, O::Cint, W::Cint, Wo::Cint, succ::Ptr{Int32},
        succ_p::Ptr{Float64}, obs::Ptr{Int32}, obs_p::Ptr{Float64}, R::Ptr{Float64}, discount::Cdouble,
        nroots::Cint, roots::Ptr{Float64}, precision::Cdouble, max_time::Cdouble, max_trials::Clong,
        stagnation_window::Cdouble, stagnation_tol::Cdouble, lower::Ptr{Float64}, upper::Ptr{Float64},
        stats::Ptr{Float64}, cap::Cint, alphas::Ptr{Float64}, actions::Ptr{Int32})::Cint
    stage = 0
    try
        su = permutedims(wrap(succ, Int(W), Int(S), Int(A)), (3, 2, 1))
        sp = permutedims(wrap(succ_p, Int(W), Int(S), Int(A)), (3, 2, 1))
        ob = permutedims(wrap(obs, Int(Wo), Int(S), Int(A)), (3, 2, 1))
        op = permutedims(wrap(obs_p, Int(Wo), Int(S), Int(A)), (3, 2, 1))
        r = permutedims(wrap(R, Int(A), Int(S)), (2, 1))
        rb = wrap(roots, Int(S), Int(nroots))
        stage = 1
        m = from_lists(su, sp, ob, op, r, discount, Int(O); initial=rb[:, 1])
        stage = 2
        bs = [sparsevec(rb[:, i]) for i in 1:Int(nroots)]
        sol = solve_sarsop(m; roots=bs, precision, max_time, max_trials=Int(max_trials),
                           stagnation_window, stagnation_tol)
        stage = 3
        lo, hi = wrap(lower, Int(nroots)), wrap(upper, Int(nroots))
        lo .= sol.lower_value
        hi .= sol.upper_value
        st = wrap(stats, 5)
        K = length(sol.lower)
        st[1], st[2], st[3], st[4], st[5] = sol.trials, sol.backups, K, sol.seconds, sol.converged
        K > cap && return Cint(1)
        wrap(alphas, Int(S), K) .= sol.lower.alphas
        wrap(actions, K) .= sol.lower.actions
        return Cint(0)
    catch
        return Cint(-10 - stage)
    end
end
