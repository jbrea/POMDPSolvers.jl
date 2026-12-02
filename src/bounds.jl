# Cheap bounds: QMDP and the fast informed bound from above, blind policies from below. Each
# starts on the safe side of its fixed point and moves monotonically toward it, so every iterate
# is a valid bound, whenever the iteration stops.

# r_min / (1 - γ) and r_max / (1 - γ): the trivial bounds
trivial_lower(m::TabularPOMDP) = minimum(m.reward) / (1 - m.discount)
trivial_upper(m::TabularPOMDP) = maximum(m.reward) / (1 - m.discount)

"""
    qmdp(m; tol=1e-6, maxiter=10_000) -> AlphaVectors

The QMDP upper bound: one vector per action, `Q(s, a)` of the fully observable problem.
"""
function qmdp(m::TabularPOMDP{F}; tol::Real=1e-6, maxiter::Integer=10_000) where {F}
    S, A, γ = nstates(m), nactions(m), m.discount
    Q = fill(trivial_upper(m), S, A)
    V = vec(maximum(Q; dims=2))
    for _ in 1:maxiter
        for a in 1:A
            q = view(Q, :, a)
            mul!(q, transpose(m.trans[a]), V)
            q .= view(m.reward, :, a) .+ γ .* q
        end
        change = zero(F)
        @inbounds for s in 1:S
            v = maximum(view(Q, s, :))
            change = max(change, abs(v - V[s]))
            V[s] = v
        end
        change < tol && break
    end
    return AlphaVectors(Q, collect(1:A))
end

"""
    fib(m; tol=1e-6, maxiter=10_000, max_time=Inf) -> AlphaVectors

The fast informed bound: an upper bound between QMDP and the optimal value, one vector per action,
`Q(s, a) = R(s, a) + γ Σ_o max_k Σ_s′ T(s′ | s, a) Z(o | s′, a) Q(s′, k)`. Iterated in place
(Gauss-Seidel) from QMDP; every iterate is a valid bound, so `max_time` may cut it short.
"""
function fib(m::TabularPOMDP{F}; tol::Real=1e-6, maxiter::Integer=10_000, max_time::Real=Inf) where {F}
    deadline = Deadline(max_time)
    S, A, O, γ = nstates(m), nactions(m), nobservations(m), m.discount
    Q = copy(qmdp(m; tol, maxiter).alphas)
    acc = zeros(F, A, O)    # acc[k, o] = Σ_s′ T Z Q(s′, k), for the observations in `seen`
    seen = Int[]
    isseen = falses(O)
    for _ in 1:maxiter
        change = zero(F)
        for a in 1:A
            Ta, Za = m.trans[a], m.obs[a]
            for s in 1:S
                succ, t = nzcol(Ta, s)
                @inbounds for l in eachindex(succ, t)
                    tl = t[l]
                    iszero(tl) && continue
                    s′ = succ[l]
                    os, z = nzcol(Za, s′)
                    for j in eachindex(os, z)
                        zj = z[j]
                        iszero(zj) && continue
                        o = os[j]
                        if !isseen[o]
                            isseen[o] = true
                            push!(seen, o)
                        end
                        w = tl * zj
                        for k in 1:A
                            acc[k, o] += w * Q[s′, k]
                        end
                    end
                end
                total = zero(F)
                @inbounds for o in seen
                    total += maximum(view(acc, :, o))
                    acc[:, o] .= zero(F)
                    isseen[o] = false
                end
                empty!(seen)
                @inbounds q = m.reward[s, a] + γ * total
                @inbounds change = max(change, abs(q - Q[s, a]))
                @inbounds Q[s, a] = q
            end
        end
        (change < tol || expired(deadline)) && break
    end
    return AlphaVectors(Q, collect(1:A))
end

"""
    blind(m; tol=1e-6, maxiter=10_000) -> AlphaVectors

The blind-policy lower bound: one vector per action, the value of repeating that action forever.
"""
function blind(m::TabularPOMDP{F}; tol::Real=1e-6, maxiter::Integer=10_000) where {F}
    S, A, γ = nstates(m), nactions(m), m.discount
    α = fill(trivial_lower(m), S, A)
    next = zeros(F, S)
    for a in 1:A
        αa = view(α, :, a)
        for _ in 1:maxiter
            mul!(next, transpose(m.trans[a]), αa)
            next .= view(m.reward, :, a) .+ γ .* next
            change = maximum(abs(x - y) for (x, y) in zip(next, αa))
            αa .= next
            change < tol && break
        end
    end
    return AlphaVectors(α, collect(1:A))
end
