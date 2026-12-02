# The C interface of the shared library, built with
#
#   juliac --output-lib build/bundle/lib/libpomdpsolvers --project . --trim=safe --compile-ccallable \
#          --experimental --bundle build/bundle --privatize --jl-option threads=1 lib/libpomdpsolvers.jl
#
# (see the README; the Python package `pomdp-solvers` in python/ finds the library in build/bundle).
#
# Conventions:
# - Models, results (alpha vectors with bounds) and planners live in the library and are referred to
#   by positive integer handles; free them with the matching `_free` call.
# - Arrays are C-ordered and owned by the caller; the library copies what it keeps.
# - States, actions and observations are 0-based at this interface; integers are 64-bit (int64_t)
#   on every platform, indices into the model's tables 32-bit.
# - Every call returns a nonnegative value on success (a handle, an action, 0) and a negative code
#   on failure; `ps_last_error` copies the message. Calls must not run concurrently: the library is
#   single-threaded (Julia threads crash when an embedded runtime collects garbage), so callers
#   serialize calls and run processes for parallelism.

using POMDPSolvers
using SparseArrays

const SparseModel = TabularPOMDP{Float64,SparseMatrixCSC{Float64,Int}}
const DenseModel = TabularPOMDP{Float64,Matrix{Float64}}

# what ended an offline solve, as the code `ps_result_info` reports
const STOP_CODES = (:precision, :relative_precision, :stalled, :stagnated, :max_trials, :max_time, :interrupted)
stop_code(reason::Symbol) = something(findfirst(==(reason), STOP_CODES), 0) - 1

"""Alpha vectors with what produced them: a bound (no roots) or an offline solve, with its snapshots
and its replay log, flattened as `ps_solve` takes it back (empty if none)."""
struct Result
    alphas::AlphaVectors{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    trace::Vector{NTuple{3,Float64}}
    trials::Int
    backups::Int
    seconds::Float64
    converged::Bool
    stop::Int
    snapshots::Vector{Snapshot{Float64}}
    replay::Vector{Int}
end
Result(alphas::AlphaVectors{Float64}) = Result(alphas, Float64[], Float64[], NTuple{3,Float64}[], 0, 0, 0.0, true, 0,
                                               Snapshot{Float64}[], Int[])
Result(sol::OfflineSolution{Float64}) = Result(sol.lower, sol.lower_value, sol.upper_value, sol.trace, sol.trials,
                                               sol.backups, sol.seconds, sol.converged, stop_code(sol.stop_reason),
                                               sol.snapshots, flatten(sol.replay))

# a replay log as [trials, last_trial_stop, number of full prunes, full_prunes..., prunes...]
flatten(::Nothing) = Int[]
flatten(log::ReplayLog) = [log.trials; log.last_trial_stop; length(log.full_prunes); log.full_prunes; log.prunes]
function unflatten(v::Vector{Int})
    isempty(v) && return nothing
    length(v) >= 3 && 0 <= v[3] <= length(v) - 3 || throw(ArgumentError("not a replay log of this library version"))
    nfull = v[3]
    return ReplayLog(v[1], v[2], v[4+nfull:end], v[4:3+nfull])
end

"""The caller's interrupt: a byte the caller sets to nonzero (from another thread, e.g. on Ctrl-C)
to stop the solve. A null pointer never interrupts."""
struct InterruptFlag
    flag::Ptr{UInt8}
end
(p::InterruptFlag)() = p.flag != C_NULL && unsafe_load(p.flag) != 0x00

const SPARSE_MODELS = Dict{Int,SparseModel}()
const DENSE_MODELS = Dict{Int,DenseModel}()
const RESULTS = Dict{Int,Result}()
const POMCP_S = Dict{Int,POMCP{Float64,SparseMatrixCSC{Float64,Int}}}()
const POMCP_D = Dict{Int,POMCP{Float64,Matrix{Float64}}}()
const VOPP_S = Dict{Int,VOPP{Float64,SparseMatrixCSC{Float64,Int}}}()
const VOPP_D = Dict{Int,VOPP{Float64,Matrix{Float64}}}()
const DESPOT_AS = Dict{Int,DESPOT{Float64,SparseMatrixCSC{Float64,Int},AlphaVectors{Float64}}}()
const DESPOT_AD = Dict{Int,DESPOT{Float64,Matrix{Float64},AlphaVectors{Float64}}}()
const DESPOT_PS = Dict{Int,DESPOT{Float64,SparseMatrixCSC{Float64,Int},DefaultPolicy{Float64}}}()
const DESPOT_PD = Dict{Int,DESPOT{Float64,Matrix{Float64},DefaultPolicy{Float64}}}()
const NEXT_HANDLE = Ref(0)
const LAST_ERROR = Ref("")

next_handle() = (NEXT_HANDLE[] += 1)

# run f, turning an exception into the code -1 and a message
function guarded(f)::Int64
    try
        return Int64(f())
    catch e
        # branch on the exception's type here: a call taking it untyped would dispatch at run time
        # (and on its message's: `msg` fields are abstractly typed)
        msg = e isa ArgumentError ? e.msg : e isa DimensionMismatch ? e.msg : e isa ErrorException ? e.msg :
              e isa KeyError ? "unknown handle" : e isa BoundsError ? "index out of bounds" : "internal error"
        LAST_ERROR[] = msg isa String ? msg : "invalid argument"
        return Int64(-1)
    end
end

wrap(p::Ptr{T}, dims::Int...) where {T} = unsafe_wrap(Array, p, dims; own=false)

Base.@ccallable function ps_last_error(buf::Ptr{UInt8}, n::Int64)::Int64
    bytes = codeunits(LAST_ERROR[])
    k = min(length(bytes), Int(n) - 1)
    k < 0 && return Int64(length(bytes))
    out = wrap(buf, Int(n))
    for i in 1:k
        out[i] = bytes[i]
    end
    out[k+1] = 0x00
    return Int64(length(bytes))
end

Base.@ccallable function ps_version()::Int64
    return Int64(5)
end

# ── models ─────────────────────────────────────────────────────────────────────────────────────

# padded lists in C order: succ, succ_p (A, S, W); obs, obs_p (A, S, Wo), 0-based; R (S, A); b0 (S)
Base.@ccallable function ps_model_sparse(A::Int64, S::Int64, O::Int64, W::Int64, Wo::Int64, succ::Ptr{Int32},
        succ_p::Ptr{Float64}, obs::Ptr{Int32}, obs_p::Ptr{Float64}, R::Ptr{Float64}, discount::Cdouble,
        b0::Ptr{Float64})::Int64
    return guarded() do
        a, s, w, wo = Int(A), Int(S), Int(W), Int(Wo)
        su = permutedims(wrap(succ, w, s, a), (3, 2, 1))
        sp = permutedims(wrap(succ_p, w, s, a), (3, 2, 1))
        ob = permutedims(wrap(obs, wo, s, a), (3, 2, 1))
        op = permutedims(wrap(obs_p, wo, s, a), (3, 2, 1))
        r = permutedims(wrap(R, a, s), (2, 1))
        m = from_lists(su, sp, ob, op, r, discount, Int(O); initial=copy(wrap(b0, s)))
        h = next_handle()
        SPARSE_MODELS[h] = m
        return h
    end
end

# dense tables in C order: T (S, A, S′), Z (A, S′, O), R (S, A), b0 (S)
Base.@ccallable function ps_model_dense(A::Int64, S::Int64, O::Int64, T::Ptr{Float64}, Z::Ptr{Float64},
        R::Ptr{Float64}, discount::Cdouble, b0::Ptr{Float64})::Int64
    return guarded() do
        a, s, o = Int(A), Int(S), Int(O)
        t = permutedims(wrap(T, s, a, s), (3, 2, 1))
        z = permutedims(wrap(Z, o, s, a), (3, 2, 1))
        r = permutedims(wrap(R, a, s), (2, 1))
        m = TabularPOMDP(t, z, r, discount; initial=copy(wrap(b0, s)))
        h = next_handle()
        DENSE_MODELS[h] = m
        return h
    end
end

Base.@ccallable function ps_model_free(h::Int64)::Int64
    delete!(SPARSE_MODELS, Int(h))
    delete!(DENSE_MODELS, Int(h))
    return Int64(0)
end

# call f with the model behind handle h, specialized on its type
function with_model(f, h::Int64)
    haskey(SPARSE_MODELS, Int(h)) && return f(SPARSE_MODELS[Int(h)])
    haskey(DENSE_MODELS, Int(h)) && return f(DENSE_MODELS[Int(h)])
    throw(ArgumentError("unknown model handle $h"))
end

# a caller's dense belief as the model's belief type
as_belief(::DenseModel, b::Vector{Float64}) = b
as_belief(::SparseModel, b::Vector{Float64}) = sparsevec(b)

function read_roots(m, nroots::Int64, roots::Ptr{Float64})
    S = nstates(m)
    nroots <= 0 && return [initial_belief(m)]
    rs = wrap(roots, S, Int(nroots))
    return [as_belief(m, rs[:, i]) for i in 1:Int(nroots)]
end

# ── offline solves and bounds ──────────────────────────────────────────────────────────────────

const SARSOP_ALGORITHM = 1
const HSVI_ALGORITHM = 2

# The options of an offline solve, in this order; a caller passes the first `nopts` of them, the
# rest keep these defaults. A max_trials of 0 or less means none; a bound_tol of 0, the solver's;
# final_prune is 0 or 1 (SARSOP only).
const SOLVE_OPTIONS = (precision=1e-3, max_time=Inf, max_trials=0.0, stagnation_tol=0.0, stagnation_window=Inf,
                       relative_precision=0.0, stall_tolerance=0.0, epsilon=0.5, kappa=0.5, delta=0.1,
                       bound_tol=0.0, prune_share=0.1, final_prune=1.0)

function read_options(nopts::Int64, opts::Ptr{Float64})
    0 <= nopts <= length(SOLVE_OPTIONS) || throw(ArgumentError("at most $(length(SOLVE_OPTIONS)) options"))
    given = nopts == 0 ? Float64[] : wrap(opts, Int(nopts))
    v = ntuple(i -> i <= length(given) ? given[i] : Float64(SOLVE_OPTIONS[i]), length(SOLVE_OPTIONS))
    return (precision=v[1], max_time=v[2], max_trials=v[3] <= 0 ? typemax(Int) : Int(v[3]), stagnation_tol=v[4],
            stagnation_window=v[5], relative_precision=v[6], stall_tolerance=v[7], epsilon=v[8], kappa=v[9],
            delta=v[10], bound_tol=v[11], prune_share=v[12], final_prune=v[13] != 0)
end

# nroots starting beliefs (nroots, S) in C order, or the model's initial belief if nroots == 0; the
# options as SOLVE_OPTIONS lists them; policies copied at the nseconds `seconds` and after the
# ntrials `trials`; a SARSOP replay log as a result returned it (nreplay == 0: none); a pointer to
# the caller's interrupt flag (one byte, nonzero stops the solve), or null
Base.@ccallable function ps_solve(model::Int64, algorithm::Int64, nroots::Int64, roots::Ptr{Float64},
        nopts::Int64, opts::Ptr{Float64}, nseconds::Int64, seconds::Ptr{Float64}, ntrials::Int64,
        trials::Ptr{Int64}, nreplay::Int64, replay::Ptr{Int64}, interrupt::Ptr{UInt8})::Int64
    return guarded() do
        with_model(model) do m
            bs = read_roots(m, nroots, roots)
            o = read_options(nopts, opts)
            snapshot_seconds = nseconds > 0 ? copy(wrap(seconds, Int(nseconds))) : Float64[]
            snapshot_trials = ntrials > 0 ? Int[Int(x) for x in wrap(trials, Int(ntrials))] : Int[]
            log = unflatten(nreplay > 0 ? Int[Int(x) for x in wrap(replay, Int(nreplay))] : Int[])
            interrupted = InterruptFlag(interrupt)
            sol = if algorithm == SARSOP_ALGORITHM
                solve_sarsop(m; roots=bs, o.precision, o.max_time, o.max_trials, o.stagnation_tol, o.stagnation_window,
                             o.relative_precision, o.stall_tolerance, o.epsilon, o.kappa, o.delta,
                             bound_tol=o.bound_tol > 0 ? o.bound_tol : o.precision / 100, snapshot_seconds,
                             snapshot_trials, replay=log, o.prune_share, o.final_prune, interrupted)
            elseif algorithm == HSVI_ALGORITHM
                log === nothing || throw(ArgumentError("HSVI2 solves are not replayed"))
                solve_hsvi(m; roots=bs, o.precision, o.max_time, o.max_trials, o.stagnation_tol,
                           stagnation_window=isfinite(o.stagnation_window) ? o.stagnation_window : 10.0,
                           o.relative_precision, o.stall_tolerance, o.epsilon,
                           fib_tol=o.bound_tol > 0 ? o.bound_tol : 1e-6, snapshot_seconds, snapshot_trials, interrupted)
            else
                throw(ArgumentError("unknown algorithm $algorithm"))
            end
            h = next_handle()
            RESULTS[h] = Result(sol)
            return h
        end
    end
end

const QMDP_BOUND = 1
const FIB_BOUND = 2
const BLIND_BOUND = 3

Base.@ccallable function ps_bound(model::Int64, kind::Int64, max_time::Cdouble)::Int64
    return guarded() do
        with_model(model) do m
            V = kind == QMDP_BOUND ? qmdp(m) : kind == FIB_BOUND ? fib(m; max_time) : kind == BLIND_BOUND ? blind(m) :
                throw(ArgumentError("unknown bound $kind"))
            h = next_handle()
            RESULTS[h] = Result(V)
            return h
        end
    end
end

# alpha vectors from the caller: alphas (K, S) in C order, actions (K) 0-based
Base.@ccallable function ps_result_from_alphas(S::Int64, K::Int64, alphas::Ptr{Float64}, actions::Ptr{Int32})::Int64
    return guarded() do
        α = copy(wrap(alphas, Int(S), Int(K)))
        acts = [Int(a) + 1 for a in wrap(actions, Int(K))]
        h = next_handle()
        RESULTS[h] = Result(AlphaVectors(α, acts))
        return h
    end
end

# info: K, S, number of roots, trials, backups, seconds, converged, trace length, stop code (an
# index into STOP_CODES, 0-based), number of snapshots, length of the replay log, 0
Base.@ccallable function ps_result_info(h::Int64, info::Ptr{Float64})::Int64
    return guarded() do
        r = RESULTS[Int(h)]
        out = wrap(info, 12)
        out[1], out[2], out[3] = length(r.alphas), size(r.alphas.alphas, 1), length(r.lower)
        out[4], out[5], out[6], out[7], out[8] = r.trials, r.backups, r.seconds, r.converged, length(r.trace)
        out[9], out[10], out[11], out[12] = r.stop, length(r.snapshots), length(r.replay), 0
        return 0
    end
end

# alphas (K, S) in C order and actions (K) 0-based; lower and upper (number of roots); trace (n, 3)
Base.@ccallable function ps_result_read(h::Int64, alphas::Ptr{Float64}, actions::Ptr{Int32}, lower::Ptr{Float64},
        upper::Ptr{Float64}, trace::Ptr{Float64})::Int64
    return guarded() do
        r = RESULTS[Int(h)]
        S, K = size(r.alphas.alphas)
        alphas == C_NULL || copyto!(wrap(alphas, S, K), r.alphas.alphas)
        if actions != C_NULL
            acts = wrap(actions, K)
            for k in 1:K
                acts[k] = Int32(r.alphas.actions[k] - 1)
            end
        end
        lower == C_NULL || copyto!(wrap(lower, length(r.lower)), r.lower)
        upper == C_NULL || copyto!(wrap(upper, length(r.upper)), r.upper)
        if trace != C_NULL
            tr = wrap(trace, 3, length(r.trace))
            for (i, (t, l, u)) in enumerate(r.trace)
                tr[1, i], tr[2, i], tr[3, i] = t, l, u
            end
        end
        return 0
    end
end

# snapshot i (1-based): info gets K, trial, seconds; with alphas and actions not null, also its
# alphas (K, S) in C order and actions (K) 0-based
Base.@ccallable function ps_result_snapshot(h::Int64, i::Int64, info::Ptr{Float64}, alphas::Ptr{Float64},
        actions::Ptr{Int32})::Int64
    return guarded() do
        snap = RESULTS[Int(h)].snapshots[Int(i)]
        S, K = size(snap.policy.alphas)
        out = wrap(info, 3)
        out[1], out[2], out[3] = K, snap.trial, snap.seconds
        alphas == C_NULL || copyto!(wrap(alphas, S, K), snap.policy.alphas)
        if actions != C_NULL
            acts = wrap(actions, K)
            for k in 1:K
                acts[k] = Int32(snap.policy.actions[k] - 1)
            end
        end
        return 0
    end
end

# the replay log, its length from ps_result_info
Base.@ccallable function ps_result_replay(h::Int64, out::Ptr{Int64})::Int64
    return guarded() do
        log = RESULTS[Int(h)].replay
        dest = wrap(out, length(log))
        for i in eachindex(log)
            dest[i] = Int64(log[i])
        end
        return 0
    end
end

Base.@ccallable function ps_result_free(h::Int64)::Int64
    delete!(RESULTS, Int(h))
    return Int64(0)
end

# ── online planners ────────────────────────────────────────────────────────────────────────────

store!(p::POMCP{Float64,SparseMatrixCSC{Float64,Int}}) = (h = next_handle(); POMCP_S[h] = p; h)
store!(p::POMCP{Float64,Matrix{Float64}}) = (h = next_handle(); POMCP_D[h] = p; h)
store!(p::VOPP{Float64,SparseMatrixCSC{Float64,Int}}) = (h = next_handle(); VOPP_S[h] = p; h)
store!(p::VOPP{Float64,Matrix{Float64}}) = (h = next_handle(); VOPP_D[h] = p; h)
store!(p::DESPOT{Float64,SparseMatrixCSC{Float64,Int},AlphaVectors{Float64}}) = (h = next_handle(); DESPOT_AS[h] = p; h)
store!(p::DESPOT{Float64,Matrix{Float64},AlphaVectors{Float64}}) = (h = next_handle(); DESPOT_AD[h] = p; h)
store!(p::DESPOT{Float64,SparseMatrixCSC{Float64,Int},DefaultPolicy{Float64}}) = (h = next_handle(); DESPOT_PS[h] = p; h)
store!(p::DESPOT{Float64,Matrix{Float64},DefaultPolicy{Float64}}) = (h = next_handle(); DESPOT_PD[h] = p; h)

# call f with the planner behind handle h, specialized on its type
function with_planner(f, h::Int64)
    k = Int(h)
    haskey(POMCP_S, k) && return f(POMCP_S[k])
    haskey(POMCP_D, k) && return f(POMCP_D[k])
    haskey(VOPP_S, k) && return f(VOPP_S[k])
    haskey(VOPP_D, k) && return f(VOPP_D[k])
    haskey(DESPOT_AS, k) && return f(DESPOT_AS[k])
    haskey(DESPOT_AD, k) && return f(DESPOT_AD[k])
    haskey(DESPOT_PS, k) && return f(DESPOT_PS[k])
    haskey(DESPOT_PD, k) && return f(DESPOT_PD[k])
    throw(ArgumentError("unknown planner handle $h"))
end

nothing_if_nan(x::Float64) = isnan(x) ? nothing : x
nothing_if_negative(x::Int64) = x < 0 ? nothing : Int(x)

# exploration NaN and rollout_steps < 0 mean the defaults
Base.@ccallable function ps_pomcp(model::Int64, num_simulations::Int64, max_time::Cdouble, max_depth::Int64,
        exploration::Cdouble, rollout_steps::Int64, seed::Int64)::Int64
    return guarded() do
        with_model(model) do m
            store!(POMCP(m; num_simulations=Int(num_simulations), max_time, max_depth=Int(max_depth),
                         exploration=nothing_if_nan(exploration), rollout_steps=nothing_if_negative(rollout_steps),
                         seed=Int(seed)))
        end
    end
end

Base.@ccallable function ps_vopp(model::Int64, num_episodes::Int64, num_iterations::Int64, max_time::Cdouble,
        max_depth::Int64, eta::Cdouble, seed::Int64)::Int64
    return guarded() do
        with_model(model) do m
            store!(VOPP(m; num_episodes=Int(num_episodes), num_iterations=Int(num_iterations), max_time,
                        max_depth=Int(max_depth), eta, seed=Int(seed)))
        end
    end
end

# lower and upper are result handles (0: blind below, FIB above); rollout 0 uses the lower alpha
# vectors, 1 the majority-vote and 2 the scenario default policy on top of them
Base.@ccallable function ps_despot(model::Int64, lower::Int64, upper::Int64, rollout::Int64, num_scenarios::Int64,
        max_depth::Int64, max_trials::Int64, max_nodes::Int64, max_time::Cdouble, lambda::Cdouble, xi::Cdouble,
        seed::Int64)::Int64
    return guarded() do
        with_model(model) do m
            lo = lower == 0 ? blind(m) : RESULTS[Int(lower)].alphas
            up = upper == 0 ? fib(m) : RESULTS[Int(upper)].alphas
            kw = (num_scenarios=Int(num_scenarios), max_depth=Int(max_depth), max_trials=Int(max_trials),
                  max_nodes=Int(max_nodes), max_time, lambda, xi, seed=Int(seed))
            if rollout == 0
                store!(DESPOT(m; lower=lo, upper=up, kw...))
            elseif rollout == 1 || rollout == 2
                belief = rollout == 1 ? :majority : :scenarios
                store!(DESPOT(m; lower=DefaultPolicy(lo; tail=lo, belief), upper=up, kw...))
            else
                throw(ArgumentError("unknown rollout $rollout"))
            end
        end
    end
end

# the planner's action (0-based) at a dense belief (S)
Base.@ccallable function ps_planner_action(h::Int64, belief::Ptr{Float64})::Int64
    return guarded() do
        with_planner(h) do p
            m = p.model
            return action(p, as_belief(m, copy(wrap(belief, nstates(m))))) - 1
        end
    end
end

Base.@ccallable function ps_planner_free(h::Int64)::Int64
    k = Int(h)
    delete!(POMCP_S, k); delete!(POMCP_D, k); delete!(VOPP_S, k); delete!(VOPP_D, k)
    delete!(DESPOT_AS, k); delete!(DESPOT_AD, k); delete!(DESPOT_PS, k); delete!(DESPOT_PD, k)
    return Int64(0)
end

# ── evaluation ─────────────────────────────────────────────────────────────────────────────────

# mean and standard error of the discounted return over episodes from the model's initial belief,
# acting by a result's alpha vectors on a model; out (2)
Base.@ccallable function ps_evaluate_result(model::Int64, h::Int64, episodes::Int64, steps::Int64, seed::Int64,
        out::Ptr{Float64})::Int64
    return guarded() do
        o = wrap(out, 2)
        μ, se = with_model(model) do m
            evaluate(AlphaVectorPolicy(RESULTS[Int(h)].alphas), m; episodes=Int(episodes), steps=Int(steps), seed=Int(seed))
        end
        o[1], o[2] = μ, se
        return 0
    end
end

# the same for a planner, on the model it plans for
Base.@ccallable function ps_evaluate_planner(h::Int64, episodes::Int64, steps::Int64, seed::Int64,
        out::Ptr{Float64})::Int64
    return guarded() do
        o = wrap(out, 2)
        μ, se = with_planner(h) do p
            evaluate(p, p.model; episodes=Int(episodes), steps=Int(steps), seed=Int(seed))
        end
        o[1], o[2] = μ, se
        return 0
    end
end
