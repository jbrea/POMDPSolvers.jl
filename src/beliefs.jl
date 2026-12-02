# Beliefs follow the model: a dense model has dense beliefs (`Vector{F}`), a sparse one sparse
# beliefs (`SparseVector{F,Int}`). Both are updated through a `BeliefWorkspace`, which keeps the
# dense scratch arrays a sparse update needs, so that an update allocates only its result.

belieftype(::TabularPOMDP{F,Matrix{F}}) where {F} = Vector{F}
belieftype(::TabularPOMDP{F,<:AbstractSparseMatrix}) where {F} = SparseVector{F,Int}

"""
    initial_belief(m)

The model's starting belief, dense or sparse like the model.
"""
initial_belief(m::TabularPOMDP{F,Matrix{F}}) where {F} = copy(m.initial)
initial_belief(m::TabularPOMDP{F,<:AbstractSparseMatrix}) where {F} = sparsevec(m.initial)

"""
    support(b) -> (indices, probabilities)

The entries of a belief worth visiting; dense beliefs return all of them (callers skip zeros).
"""
@inline support(b::SparseVector) = nonzeroinds(b), nonzeros(b)
@inline support(b::Vector) = eachindex(b), b

"""
    BeliefWorkspace(m)

Scratch space for belief updates on model `m`. Not thread-safe: one per thread.
"""
struct BeliefWorkspace{F}
    pred::Vector{F}        # predicted next-state probabilities, zero outside `touched`
    touched::Vector{Int}   # states with nonzero prediction, in order of first touch
    oprob::Vector{F}       # P(o | b, a), zero outside `otouched`
    otouched::Vector{Int}
    triples::Vector{Tuple{Int,Int,F}}  # (o, s′, joint probability) for branching
end

function BeliefWorkspace(m::TabularPOMDP{F}) where {F}
    S, O = nstates(m), nobservations(m)
    return BeliefWorkspace{F}(zeros(F, S), Int[], zeros(F, O), Int[], Tuple{Int,Int,F}[])
end

# pred = T(· | b, a); positive probabilities only accumulate, so pred[s′] == 0 means untouched
function predict!(w::BeliefWorkspace{F}, m::TabularPOMDP{F}, b, a::Integer) where {F}
    clear_prediction!(w)
    Ta = m.trans[a]
    idx, p = support(b)
    @inbounds for k in eachindex(idx, p)
        pb = p[k]
        iszero(pb) && continue
        s = idx[k]
        succ, t = nzcol(Ta, s)
        for l in eachindex(succ, t)
            tl = t[l]
            iszero(tl) && continue
            s′ = succ[l]
            iszero(w.pred[s′]) && push!(w.touched, s′)
            w.pred[s′] += pb * tl
        end
    end
    return w
end

function clear_prediction!(w::BeliefWorkspace{F}) where {F}
    @inbounds for s in w.touched
        w.pred[s] = zero(F)
    end
    empty!(w.touched)
    return w
end

"""
    update(w, m, b, a, o) -> (b′, p)

Bayes' rule: the belief after acting `a` from `b` and observing `o`, and the probability `p` of
that observation. If `p == 0` the returned belief is `b` unchanged.
"""
function update(w::BeliefWorkspace{F}, m::TabularPOMDP{F}, b::Vector{F}, a::Integer, o::Integer) where {F}
    predict!(w, m, b, a)
    b′ = zeros(F, length(b))
    total = zero(F)
    @inbounds for s′ in w.touched
        x = w.pred[s′] * observation_probability(m, a, s′, o)
        b′[s′] = x
        total += x
    end
    iszero(total) && return copy(b), total
    b′ ./= total
    return b′, total
end

function update(w::BeliefWorkspace{F}, m::TabularPOMDP{F}, b::SparseVector{F,Int}, a::Integer,
                o::Integer) where {F}
    predict!(w, m, b, a)
    sort!(w.touched; alg=QuickSort)   # in place: the default sort allocates scratch every call
    idx, val = sizehint!(Int[], length(w.touched)), sizehint!(F[], length(w.touched))
    total = zero(F)
    @inbounds for s′ in w.touched
        x = w.pred[s′] * observation_probability(m, a, s′, o)
        iszero(x) && continue
        push!(idx, s′)
        push!(val, x)
        total += x
    end
    iszero(total) && return copy(b), total
    val ./= total
    return SparseVector(length(b), idx, val), total
end

"""
    branches(w, m, b, a) -> Vector{Tuple{Int,F,B}}

Every observation `o` possible after acting `a` from `b`, with its probability and the next
belief, sorted by observation. Visits only the observations some reachable state can emit.
"""
function branches(w::BeliefWorkspace{F}, m::TabularPOMDP{F}, b::B, a::Integer) where {F,B}
    predict!(w, m, b, a)
    empty!(w.triples)
    Za = m.obs[a]
    @inbounds for s′ in w.touched
        ps = w.pred[s′]
        os, z = nzcol(Za, s′)
        for k in eachindex(os, z)
            zk = z[k]
            iszero(zk) && continue
            push!(w.triples, (os[k], s′, ps * zk))
        end
    end
    sort!(w.triples; alg=QuickSort)   # (o, s′) are unique, so stability does not matter
    out = Tuple{Int,F,B}[]
    i, n = 1, length(w.triples)
    @inbounds while i <= n
        o = w.triples[i][1]
        j = i
        total = zero(F)
        while j <= n && w.triples[j][1] == o
            total += w.triples[j][3]
            j += 1
        end
        push!(out, (o, total, branch_belief(B, w.triples, i, j - 1, total, length(b))))
        i = j
    end
    return out
end

function branch_belief(::Type{Vector{F}}, triples, lo, hi, total, S) where {F}
    b = zeros(F, S)
    @inbounds for k in lo:hi
        _, s′, x = triples[k]
        b[s′] += x / total
    end
    return b
end

function branch_belief(::Type{SparseVector{F,Int}}, triples, lo, hi, total, S) where {F}
    idx = Vector{Int}(undef, hi - lo + 1)
    val = Vector{F}(undef, hi - lo + 1)
    @inbounds for k in lo:hi
        _, s′, x = triples[k]
        idx[k-lo+1] = s′
        val[k-lo+1] = x / total
    end
    return SparseVector(S, idx, val)
end

"""
    sample_state(b, rng)

A state drawn from belief `b`.
"""
function sample_state(b, rng::AbstractRNG)
    idx, p = support(b)
    u = rand(rng, eltype(p))
    acc = zero(eltype(p))
    s = 0                     # the last state with mass, should rounding leave u above the total
    @inbounds for k in eachindex(idx, p)
        pk = p[k]
        iszero(pk) && continue
        acc += pk
        s = idx[k]
        u < acc && return s
    end
    return s
end

"""
    expected_reward(m, b, a)

The immediate reward expected from acting `a` at belief `b`.
"""
function expected_reward(m::TabularPOMDP{F}, b, a::Integer) where {F}
    idx, p = support(b)
    r = zero(F)
    @inbounds for k in eachindex(idx, p)
        r += p[k] * m.reward[idx[k], a]
    end
    return r
end

# b ⋅ α over the belief's support
@inline function belief_dot(b, α::AbstractVector{F}) where {F}
    idx, p = support(b)
    v = zero(F)
    @inbounds for k in eachindex(idx, p)
        v = muladd(p[k], α[idx[k]], v)
    end
    return v
end

# a dense belief: a plain dot product, which `@simd` may reorder into vector lanes (6-9x)
@inline function belief_dot(b::Vector{F}, α::AbstractVector{F}) where {F}
    v = zero(F)
    @inbounds @simd for k in eachindex(b, α)
        v = muladd(b[k], α[k], v)
    end
    return v
end
