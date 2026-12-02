# Test problems: the tiger built by hand, and benchmark files as padded lists: Tiger, Tag, Hallway
# and Hallway2 (Cassandra's POMDP collection) in test/problems.

using NPZ

const PROBLEMS = (joinpath(@__DIR__, "problems"),)

function problem_file(name)
    files = filter(isfile, [joinpath(dir, "$name.npz") for dir in PROBLEMS])
    return isempty(files) ? nothing : first(files)
end

"""Whether the benchmark problem `name` is at hand."""
has_problem(name) = problem_file(name) !== nothing

"""The benchmark problems among `names` that are at hand."""
available(names) = filter(has_problem, collect(names))

"""The tiger: listen (1), open left (2), open right (3); the tiger is left (1) or right (2)."""
function tiger(; sparse::Bool=false, accuracy::Float64=0.85, discount::Float64=0.95, float::Type=Float64)
    T = zeros(2, 3, 2)
    T[:, 1, :] = [1 0; 0 1]
    T[:, 2, :] .= 0.5
    T[:, 3, :] .= 0.5
    Z = zeros(3, 2, 2)
    Z[1, :, :] = [accuracy 1-accuracy; 1-accuracy accuracy]
    Z[2, :, :] .= 0.5
    Z[3, :, :] .= 0.5
    R = [-1.0 -100.0 10.0; -1.0 10.0 -100.0]
    return TabularPOMDP(T, Z, R, discount; initial=[0.5, 0.5], sparse, float)
end

"""A benchmark problem by name, as a sparse model."""
function load_problem(name::AbstractString)
    file = problem_file(name)
    file === nothing && error("benchmark problem $name not found in $(PROBLEMS)")
    d = npzread(file)
    return from_lists(d["succ"], d["succ_p"], d["obs"], d["obs_p"], d["reward"], d["discount"],
                      Int(d["num_observations"]); initial=d["start"])
end

"""A random dense model with full support (`S` states, `A` actions, `O` observations)."""
function random_pomdp(S, A, O; seed=1, sparse=false)
    rng = Xoshiro(seed)
    T = rand(rng, S, A, S)
    T ./= sum(T; dims=3)
    Z = rand(rng, A, S, O)
    Z ./= sum(Z; dims=3)
    R = randn(rng, S, A)
    return TabularPOMDP(T, Z, R, 0.9; sparse)
end
