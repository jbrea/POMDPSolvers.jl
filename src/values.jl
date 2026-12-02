"""
    AlphaVectors{F}

A value function as a set of alpha vectors, the columns of `alphas` (S × K), each the value of a
plan that starts with `actions[k]`. Its value at a belief is the best vector's: a lower bound on the
optimal value when the vectors come from a lower-bound solver.
"""
struct AlphaVectors{F<:AbstractFloat}
    alphas::Matrix{F}
    actions::Vector{Int}

    function AlphaVectors{F}(alphas::Matrix{F}, actions::Vector{Int}) where {F<:AbstractFloat}
        size(alphas, 2) == length(actions) || throw(DimensionMismatch("one action per alpha vector"))
        isempty(actions) && throw(ArgumentError("an empty set of alpha vectors has no value"))
        return new{F}(alphas, actions)
    end
end
AlphaVectors(alphas::Matrix{F}, actions::AbstractVector{<:Integer}) where {F} = AlphaVectors{F}(alphas, Vector{Int}(actions))

Base.length(V::AlphaVectors) = length(V.actions)

"""
    best(V, b) -> (k, value)

The index of the best alpha vector at belief `b` and its value there.
"""
function best(V::AlphaVectors{F}, b) where {F}
    kbest, vbest = 0, typemin(F)
    for k in axes(V.alphas, 2)
        v = belief_dot(b, view(V.alphas, :, k))
        if v > vbest
            kbest, vbest = k, v
        end
    end
    return kbest, vbest
end

value(V::AlphaVectors, b) = best(V, b)[2]

"""
    Sawtooth{F}

An upper bound on the optimal value: `corners[s]` bounds the value of knowing the state is `s`, and
each point `(b_i, v_i)` lowers the bound around `b_i` by the sawtooth interpolation of HSVI and
SARSOP. The points are dense vectors of `values` at `beliefs`.
"""
struct Sawtooth{F<:AbstractFloat,B}
    corners::Vector{F}
    beliefs::Vector{B}
    values::Vector{F}
    gaps::Vector{F}          # v_i - corners ⋅ b_i, cached; always ≤ 0 for a useful point
    scratch::Vector{F}       # dense copy of the queried belief
end

Sawtooth(corners::Vector{F}, ::Type{B}) where {F,B} = Sawtooth{F,B}(corners, B[], F[], F[], zeros(F, length(corners)))

"""
    value(U::Sawtooth, b)

The sawtooth upper bound at `b`: the corner interpolation, lowered by the point that lowers it most.
"""
function value(U::Sawtooth{F}, b) where {F}
    base = belief_dot(b, U.corners)
    isempty(U.beliefs) && return base
    idx, p = support(b)
    @inbounds for k in eachindex(idx, p)
        U.scratch[idx[k]] = p[k]
    end
    v = base
    @inbounds for i in eachindex(U.beliefs)
        gap = U.gaps[i]
        gap >= 0 && continue
        ratio = sawtooth_ratio(U.scratch, U.beliefs[i], (v - base) / gap)
        v = min(v, base + ratio * gap)
    end
    @inbounds for k in eachindex(idx, p)
        U.scratch[idx[k]] = zero(F)
    end
    return v
end

# min over the point's support of b(s) / b_i(s): how much of b_i fits in b. The point lowers a
# bound v at b only if base + ratio * gap < v, that is ratio > floor = (v - base) / gap; the minimum
# only falls, so once it is at or below the floor the point cannot help, and 0 (no help) comes back
# at once. (Not the partial minimum: it overstates the ratio and would understate the bound.)
@inline function sawtooth_ratio(dense_b::Vector{F}, bi, floor::F=zero(F)) where {F}
    idx, p = support(bi)
    r = typemax(F)
    @inbounds for k in eachindex(idx, p)
        pk = p[k]
        iszero(pk) && continue
        r = min(r, dense_b[idx[k]] / pk)
        r <= floor && return zero(F)
    end
    return r
end

"""
    add_point!(U, b, v)

Record the upper bound `v` at belief `b` (kept only if it lowers the bound there).
"""
function add_point!(U::Sawtooth{F,B}, b::B, v::F) where {F,B}
    gap = v - belief_dot(b, U.corners)
    gap < 0 || return false
    push!(U.beliefs, b)
    push!(U.values, v)
    push!(U.gaps, gap)
    return true
end

"""
    Snapshot{F}

A copy of an offline solve's policy, `policy`, taken after `trial` trials and `seconds` seconds.
"""
struct Snapshot{F}
    policy::AlphaVectors{F}
    trial::Int
    seconds::Float64
end

"""
    ReplayLog(trials, last_trial_stop, prunes, full_prunes)

How the clock steered a SARSOP solve: it started `trials` trials, the last of which stopped at its
`last_trial_stop`-th check of the time (0 if it finished); `prunes[i]` says where the `i`-th
chance to prune stopped: at that check of its share of the time, 0 if the pruning finished, -1 if
there was no time for one; and after the trials numbered in `full_prunes` a complete pruning ran
(for a snapshot taken by the clock). `solve_sarsop(m; replay=log)` repeats the solve without the
clock.
"""
struct ReplayLog
    trials::Int
    last_trial_stop::Int
    prunes::Vector{Int}
    full_prunes::Vector{Int}
end

"""
    OfflineSolution{F,B}

What an offline solver returns. `lower` is a policy's value as alpha vectors (act with
`AlphaVectorPolicy(sol.lower)`), `upper` bounds the optimal value from above. At each starting
belief `roots[i]`, the optimal value lies in `[lower_value[i], upper_value[i]]`.

`trace` records `(seconds, mean lower value, mean upper value)` over the roots as the solve
progresses, `trials` and `backups` count the search's work, and `converged` says whether the gap
closed to the requested precision (rather than the time or iteration budget running out).
`stop_reason` says what ended the solve: `:precision`, `:relative_precision`, `:stalled`,
`:stagnated`, `:max_trials`, `:max_time` or `:interrupted` (see [`Convergence`](@ref)).

`snapshots` are the copies of the policy asked for during the solve (see [`Snapshots`](@ref)), and
`replay` how the clock steered SARSOP's solve, which repeats it exactly (see [`ReplayLog`](@ref));
`nothing` for HSVI2.
"""
struct OfflineSolution{F<:AbstractFloat,B}
    lower::AlphaVectors{F}
    upper::Sawtooth{F,B}
    roots::Vector{B}
    lower_value::Vector{F}
    upper_value::Vector{F}
    trace::Vector{NTuple{3,Float64}}
    trials::Int
    backups::Int
    seconds::Float64
    converged::Bool
    stop_reason::Symbol
    snapshots::Vector{Snapshot{F}}
    replay::Union{Nothing,ReplayLog}
end

"""
    Convergence(relative_precision=0, stall_tolerance=0)

The convergence tests of an offline solve besides its `precision`, on the mean bounds over the
roots; 0 turns a test off. `relative_precision` stops once
the mean gap is at most that share of the value, `max(|lower|, |upper|)`, checked after every
trial; `stall_tolerance` once the mean gap closed by less than that share of the value over the
last half of the elapsed time, checked on the trace from one second on.
"""
struct Convergence
    relative_precision::Float64
    stall_tolerance::Float64
end
Convergence(; relative_precision::Real=0.0, stall_tolerance::Real=0.0) =
    Convergence(Float64(relative_precision), Float64(stall_tolerance))

const MIN_STALL_SECONDS = 1.0

relative_scale(lo::Real, hi::Real) = max(abs(lo), abs(hi))

# whether the mean bounds lo and hi are within the relative precision
function relatively_precise(c::Convergence, lo::Real, hi::Real)
    c.relative_precision > 0 && isfinite(lo) && isfinite(hi) || return false
    return hi - lo <= c.relative_precision * relative_scale(lo, hi)
end

# whether the gap at the trace's last entry closed too little over the last half of the time
function stalled(c::Convergence, trace::Vector{NTuple{3,Float64}})
    now, lo, hi = trace[end]
    c.stall_tolerance > 0 && isfinite(lo) && isfinite(hi) || return false
    (now >= MIN_STALL_SECONDS && trace[1][1] <= now / 2) || return false
    for i in reverse(eachindex(trace))
        t, l, h = trace[i]
        t <= now / 2 && return (h - l) - (hi - lo) < c.stall_tolerance * relative_scale(lo, hi)
    end
    return false
end

"""
    Snapshots{F}(seconds=Float64[], trials=Int[])

Asks an offline solve for copies of its policy: one once each of `seconds` has passed and one after
each of `trials` trials. A copy serves every request due when it is taken. Comparing a copy from
halfway through with the final policy tells whether the second half of the solve mattered.
"""
mutable struct Snapshots{F}
    const seconds::Vector{Float64}
    const trials::Vector{Int}
    next_second::Int
    next_trial::Int
    const taken::Vector{Snapshot{F}}
end
Snapshots{F}(seconds::AbstractVector{<:Real}=Float64[], trials::AbstractVector{<:Integer}=Int[]) where {F} =
    Snapshots{F}(sort!(Vector{Float64}(seconds)), sort!(Vector{Int}(trials)), 1, 1, Snapshot{F}[])

function due(s::Snapshots, trials::Int, seconds::Float64)
    return (s.next_second <= length(s.seconds) && seconds >= s.seconds[s.next_second]) ||
           (s.next_trial <= length(s.trials) && trials >= s.trials[s.next_trial])
end

function keep!(s::Snapshots{F}, policy::AlphaVectors{F}, trials::Int, seconds::Float64) where {F}
    push!(s.taken, Snapshot(policy, trials, seconds))
    while s.next_second <= length(s.seconds) && seconds >= s.seconds[s.next_second]
        s.next_second += 1
    end
    while s.next_trial <= length(s.trials) && trials >= s.trials[s.next_trial]
        s.next_trial += 1
    end
    return s
end

"""
    Deadline(seconds)

A wall-clock budget: `expired(d)` once `seconds` have passed since construction (never for `Inf`).
"""
struct Deadline
    start::UInt64
    limit::UInt64
end
Deadline(seconds::Real) = Deadline(time_ns(), isfinite(seconds) ? UInt64(round(1e9 * seconds)) : typemax(UInt64))
expired(d::Deadline) = time_ns() - d.start >= d.limit
elapsed(d::Deadline) = (time_ns() - d.start) / 1e9

"""
    Slice(deadline, stop_at=0)

A pruning's share of the time that counts its `expired` checks, so that the check at which it ran
out (`stopped`, 0 if it did not) can be logged and replayed without the clock: with `stop_at > 0`
the slice ends at that check instead of at `deadline`.
"""
mutable struct Slice
    const deadline::Deadline
    const stop_at::Int
    checks::Int
    stopped::Int
end
Slice(deadline::Deadline, stop_at::Integer=0) = Slice(deadline, Int(stop_at), 0, 0)

function expired(s::Slice)
    s.checks += 1
    out = s.stop_at > 0 ? s.checks >= s.stop_at : expired(s.deadline)
    out && s.stopped == 0 && (s.stopped = s.checks)
    return out
end

"""
    rowvalues!(acc, A, rows, idx, p)

`acc[r - first(rows) + 1] = Σ_j p[j] A[r, idx[j]]` for `r` in `rows`: the values at a belief with
support `idx` and probabilities `p` (zeros are skipped) of the vectors stored as the rows of `A`.
Four columns go through `acc` at a time, which saves three quarters of its loads and stores
(1.3-1.8x over one column at a time).
"""
function rowvalues!(acc::AbstractVector{F}, A::AbstractMatrix, rows::UnitRange{Int},
                    idx::AbstractVector{<:Integer}, p::AbstractVector) where {F}
    off = first(rows) - 1
    n = length(rows)
    @inbounds for k in 1:n
        acc[k] = zero(F)
    end
    # collect nonzero entries; every fourth one sends the four through acc
    held = 0
    i1 = i2 = i3 = 0
    x1 = x2 = x3 = zero(F)
    @inbounds for j in eachindex(idx, p)
        x = F(p[j])
        iszero(x) && continue
        i = Int(idx[j])
        if held == 0
            i1, x1, held = i, x, 1
        elseif held == 1
            i2, x2, held = i, x, 2
        elseif held == 2
            i3, x3, held = i, x, 3
        else
            @simd for k in 1:n
                r = off + k
                acc[k] = muladd(x, A[r, i], muladd(x3, A[r, i3], muladd(x2, A[r, i2], muladd(x1, A[r, i1], acc[k]))))
            end
            held = 0
        end
    end
    held >= 1 && addcolumn!(acc, A, off, n, x1, i1)
    held >= 2 && addcolumn!(acc, A, off, n, x2, i2)
    held >= 3 && addcolumn!(acc, A, off, n, x3, i3)
    return acc
end

@inline function addcolumn!(acc::AbstractVector{F}, A::AbstractMatrix, off::Int, n::Int, x::F, i::Int) where {F}
    @inbounds @simd for k in 1:n
        acc[k] = muladd(x, A[off+k, i], acc[k])
    end
    return acc
end

# whether `new` exceeds `old` by more than rounding: a bound computed twice in different orders
# must not count as an improvement (SARSOP would add duplicate vectors that are never pruned)
@inline improves(new::F, old::F) where {F} = new > old + 100 * eps(F) * (1 + abs(old))
