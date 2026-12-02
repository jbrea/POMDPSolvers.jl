"""
    ColumnSampler(A)

Draws an index from each column of a probability table `A`, by binary search in the column's
cumulative probabilities. An entry packs the cumulative probability (`Float32`) with its index
(`Int32`), so that a draw reads one array; half the memory traffic of separate `Float64` and `Int`
arrays, which matters because sampling large models is bound by memory latency. The rounding moves
each probability by at most about 1e-7. Zero entries are left out.
"""
struct ColumnSampler
    colstart::Vector{Int}
    entries::Vector{Tuple{Float32,Int32}}
end

function ColumnSampler(A::AbstractMatrix)
    size(A, 1) <= typemax(Int32) || throw(ArgumentError("a ColumnSampler holds at most typemax(Int32) rows"))
    colstart = Vector{Int}(undef, size(A, 2) + 1)
    entries = Tuple{Float32,Int32}[]
    colstart[1] = 1
    for j in axes(A, 2)
        idx, p = nzcol(A, j)
        acc = 0.0
        for k in eachindex(idx, p)
            iszero(p[k]) && continue
            acc += p[k]
            push!(entries, (Float32(acc), Int32(idx[k])))
        end
        colstart[j+1] = length(entries) + 1
    end
    return ColumnSampler(colstart, entries)
end

# the index drawn from column j with u ~ U[0, 1): the first entry whose cumulative probability
# exceeds u; u beyond the column's total (rounding) gives the last entry
@inline function draw(c::ColumnSampler, j::Integer, u::Real)
    lo, hi = @inbounds c.colstart[j], c.colstart[j+1] - 1
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        if c.entries[mid][1] > u
            hi = mid
        else
            lo = mid + 1
        end
    end
    return Int(@inbounds c.entries[lo][2])
end

"""
    TabularPOMDP{F,M}

A discrete POMDP with values of float type `F`. Its tables are matrices of type `M`, either dense
(`Matrix{F}`) or sparse (`SparseMatrixCSC{F,Int}`), stored by column, so that every distribution
the solvers sample from or sum over is one contiguous column:

- `trans[a][s′, s] = T(s′ | s, a)`
- `obs[a][o, s′] = Z(o | s′, a)`, the observation after action `a` lands in `s′`
- `reward[s, a]`, the expected immediate reward
- `discount` in (0, 1), and `initial`, the starting belief

It also keeps a [`ColumnSampler`](@ref) per table (`transsampler`, `obssampler`), so that sampling
is a binary search however many successors a state has.

Build one with [`TabularPOMDP(T, Z, R, discount)`](@ref) from dense arrays or with
[`from_lists`](@ref) from padded successor lists.
"""
struct TabularPOMDP{F<:AbstractFloat,M<:AbstractMatrix{F}}
    trans::Vector{M}
    obs::Vector{M}
    reward::Matrix{F}
    discount::F
    initial::Vector{F}
    transsampler::Vector{ColumnSampler}
    obssampler::Vector{ColumnSampler}

    function TabularPOMDP{F,M}(trans::Vector{M}, obs::Vector{M}, reward::Matrix{F}, discount::F,
                               initial::Vector{F}) where {F<:AbstractFloat,M<:AbstractMatrix{F}}
        S, A = size(reward)
        length(trans) == A == length(obs) || throw(DimensionMismatch("expected one transition and one observation table per action"))
        all(t -> size(t) == (S, S), trans) || throw(DimensionMismatch("each transition table must be S × S"))
        O = size(first(obs), 1)
        all(z -> size(z) == (O, S), obs) || throw(DimensionMismatch("each observation table must be O × S"))
        length(initial) == S || throw(DimensionMismatch("the initial belief must have S entries"))
        0 < discount < 1 || throw(ArgumentError("the discount must be in (0, 1)"))
        for a in 1:A
            check_columns(trans[a], "transition", a)
            check_columns(obs[a], "observation", a)
        end
        all(>=(0), initial) && isapprox(sum(initial), 1; atol=1e-6) ||
            throw(ArgumentError("the initial belief must be a probability distribution"))
        return new{F,M}(trans, obs, reward, discount, initial, map(ColumnSampler, trans), map(ColumnSampler, obs))
    end
end

function TabularPOMDP(trans::Vector{M}, obs::Vector{M}, reward::AbstractMatrix, discount::Real,
                      initial::AbstractVector) where {F,M<:AbstractMatrix{F}}
    return TabularPOMDP{F,M}(trans, obs, Matrix{F}(reward), F(discount), Vector{F}(initial))
end

"""
    TabularPOMDP(T, Z, R, discount; initial=uniform, sparse=false, float=Float64)

From dense arrays `T[s, a, s′]`, `Z[a, s′, o]` and `R[s, a]` (the layout of pomdp-jax's `from_dense`).
With `sparse=true` the tables are stored sparse.
"""
function TabularPOMDP(T::AbstractArray{<:Real,3}, Z::AbstractArray{<:Real,3}, R::AbstractMatrix{<:Real},
                      discount::Real; initial=nothing, sparse::Bool=false, float::Type{F}=Float64) where {F<:AbstractFloat}
    S, A = size(T, 1), size(T, 2)
    size(T, 3) == S && size(Z, 1) == A && size(Z, 2) == S ||
        throw(DimensionMismatch("expected T as (S, A, S) and Z as (A, S, O)"))
    trans = [Matrix{F}(transpose(T[:, a, :])) for a in 1:A]
    obs = [Matrix{F}(transpose(Z[a, :, :])) for a in 1:A]
    b0 = initial === nothing ? fill(one(F) / S, S) : Vector{F}(initial)
    if sparse
        return TabularPOMDP(map(SparseMatrixCSC{F,Int}, trans), map(SparseMatrixCSC{F,Int}, obs), R, discount, b0)
    end
    return TabularPOMDP(trans, obs, R, discount, b0)
end

"""
    from_lists(succ, succ_p, obs, obs_p, R, discount, nobs; initial=uniform, zero_based=true, float=Float64)

A sparse model from padded lists shaped `(A, S, W)`: `succ[a, s, k]` is a successor of `s` under `a`
with probability `succ_p[a, s, k]`; `obs[a, s′, k]` an observation of `s′` with probability
`obs_p[a, s′, k]`. Entries with probability 0 are padding. This is the layout the Python
package passes.
"""
function from_lists(succ::AbstractArray{<:Integer,3}, succ_p::AbstractArray{<:Real,3},
                    obs::AbstractArray{<:Integer,3}, obs_p::AbstractArray{<:Real,3},
                    R::AbstractMatrix{<:Real}, discount::Real, nobs::Integer;
                    initial=nothing, zero_based::Bool=true, float::Type{F}=Float64) where {F<:AbstractFloat}
    A, S = size(succ, 1), size(succ, 2)
    shift = zero_based ? 1 : 0
    trans = [lists_to_csc(view(succ, a, :, :), view(succ_p, a, :, :), S, shift, F) for a in 1:A]
    obsm = [lists_to_csc(view(obs, a, :, :), view(obs_p, a, :, :), Int(nobs), shift, F) for a in 1:A]
    b0 = initial === nothing ? fill(one(F) / S, S) : Vector{F}(initial)
    return TabularPOMDP(trans, obsm, R, discount, b0)
end

# column j of the result holds idx[j, k] + shift => p[j, k] for the nonzero p, duplicates summed
function lists_to_csc(idx::AbstractMatrix{<:Integer}, p::AbstractMatrix{<:Real}, nrows::Int, shift::Int,
                      ::Type{F}) where {F}
    I, J, V = Int[], Int[], F[]
    for j in axes(idx, 1), k in axes(idx, 2)
        pk = p[j, k]
        iszero(pk) && continue
        push!(I, Int(idx[j, k]) + shift)
        push!(J, j)
        push!(V, F(pk))
    end
    return sparse(I, J, V, nrows, size(idx, 1))
end

function check_columns(A::AbstractMatrix, what::String, a::Int)
    for j in axes(A, 2)
        _, p = nzcol(A, j)
        total = zero(eltype(A))
        for x in p
            x < 0 && throw(ArgumentError("negative $what probability (action $a, column $j)"))
            total += x
        end
        isapprox(total, 1; atol=1e-6) ||
            throw(ArgumentError("$what probabilities of action $a, column $j sum to $total, not 1"))
    end
    return nothing
end

nstates(m::TabularPOMDP) = size(m.reward, 1)
nactions(m::TabularPOMDP) = size(m.reward, 2)
nobservations(m::TabularPOMDP) = size(first(m.obs), 1)
floattype(::TabularPOMDP{F}) where {F} = F
SparseArrays.issparse(::TabularPOMDP{F,M}) where {F,M} = M <: AbstractSparseMatrix

"""
    nzcol(A, j) -> (indices, values)

The entries of column `j` worth visiting: the stored ones of a sparse matrix, all of a dense one.
Callers skip zeros themselves.
"""
@inline function nzcol(A::SparseMatrixCSC, j::Integer)
    r = nzrange(A, j)
    return view(rowvals(A), r), view(nonzeros(A), r)
end
@inline nzcol(A::Matrix, j::Integer) = axes(A, 1), view(A, :, j)

"""
    sample_successor(m, s, a, u) and sample_observation(m, a, s′, u)

The next state, or the observation, that the uniform random number `u` selects: a deterministic
step, as DESPOT's scenarios need.
"""
@inline sample_successor(m::TabularPOMDP{F}, s::Integer, a::Integer, u::F) where {F} =
    draw(m.transsampler[a], s, u)
@inline sample_observation(m::TabularPOMDP{F}, a::Integer, s′::Integer, u::F) where {F} =
    draw(m.obssampler[a], s′, u)

"""
    sample_step(m, s, a, rng) -> (s′, o, r)

One simulated step: the next state, its observation and the expected reward.
"""
@inline function sample_step(m::TabularPOMDP{F}, s::Integer, a::Integer, rng::AbstractRNG) where {F}
    s′ = sample_successor(m, s, a, rand(rng, F))
    o = sample_observation(m, a, s′, rand(rng, F))
    return s′, o, @inbounds m.reward[s, a]
end

@inline observation_probability(m::TabularPOMDP, a::Integer, s′::Integer, o::Integer) = @inbounds m.obs[a][o, s′]
