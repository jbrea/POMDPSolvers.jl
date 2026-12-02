# POMDPSolvers.jl

Offline (SARSOP, HSVI2) and online (POMCP, DESPOT, VOPP) solvers for discrete POMDPs with dense or
sparse tables. Every function reachable from the C interface is type-stable, so the package compiles
with `juliac --trim` into a shared library; the Python package `pomdp-solvers` ships that library in
its wheels, so it runs without Julia (see [Python](@ref)).

## Example

```julia
using POMDPSolvers
# Tiger: T[s, a, s′], Z[a, s′, o], R[s, a]; listen, open left, open right
T = zeros(2, 3, 2); T[:, 1, :] = [1 0; 0 1]; T[:, 2:3, :] .= 0.5
Z = fill(0.5, 3, 2, 2); Z[1, :, :] = [0.85 0.15; 0.15 0.85]
R = [-1.0 -100.0 10.0; -1.0 10.0 -100.0]
m = TabularPOMDP(T, Z, R, 0.95; initial=[0.5, 0.5])

sol = solve_sarsop(m; max_time=5.0)          # offline: alpha vectors with certified bounds
sol.lower_value, sol.upper_value, sol.stop_reason
policy = AlphaVectorPolicy(sol.lower)
evaluate(policy, m; episodes=1000, steps=100)  # (mean discounted return, standard error)

planner = DESPOT(m; lower=blind(m), upper=fib(m))  # online: plans from the current belief
action(planner, initial_belief(m))
```

Large models are built sparse, from padded successor and observation lists, with [`from_lists`](@ref).

## Models

A [`TabularPOMDP`](@ref) stores its tables by column (`trans[a][s′, s]`, `obs[a][o, s′]`), so that
each distribution the solvers sum over or sample from is contiguous. Tables are dense or sparse;
sparse ones pay off unless most transitions are possible.

## Solvers

|                        | kind                                  | output                                    |
| ---------------------- | ------------------------------------- | ----------------------------------------- |
| [`solve_sarsop`](@ref) | offline, point-based                  | lower alpha vectors, upper sawtooth bound |
| [`solve_hsvi`](@ref)   | offline, point-based                  | lower alpha vectors, upper sawtooth bound |
| [`POMCP`](@ref)        | online, Monte Carlo tree search       | an action per belief                      |
| [`DESPOT`](@ref)       | online, sampled scenarios with bounds | an action per belief                      |
| [`VOPP`](@ref)         | online, vectorised                    | an action per belief                      |

The offline solvers stop at a precision, a time or trial budget, or a convergence test, can copy
the policy at given times (snapshots), and a SARSOP solve can be replayed exactly from its log.

## Threads

The library is built with one thread: in a shared library, Julia's garbage collector crashes
when worker threads exist. Parallel work runs in processes instead; within Julia,
[`evaluate`](@ref) runs episodes on all threads.
