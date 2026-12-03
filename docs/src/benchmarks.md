<!-- written by benchmark/external.py report; do not edit -->

# Benchmarks

POMDPSolvers.jl against other POMDP solvers on classic problems: APPL's SARSOP, ZMDP's HSVI2 and
NativeSARSOP.jl offline; the DESPOT authors' C++ DESPOT and POMCP, BasicPOMCP.jl and ARDESPOT.jl
online. The scripts, their settings and how to rerun everything are in
[`benchmark/`](https://github.com/jbrea/POMDPSolvers.jl/tree/main/benchmark).

Reading the tables:

- An offline solver's bounds hold for the optimal value at the start belief: the higher the lower
  bound and the lower the upper bound, the better. The lower bound is what the final policy is
  guaranteed to achieve.
- Returns are means over random episodes; differences within two or three standard errors are noise.
  All offline policies are simulated with the same episodes (the same seed), so two policies that act
  alike on them get identical returns.
- NativeSARSOP stops each of its initial bounds after 1 s by default; "full initial bounds" runs them
  to convergence.
- POMDPSolvers.jl's DESPOT gets the alpha vectors of a 10 s SARSOP solve as its lower bound, computed
  once before the episodes; the DESPOT authors' code uses its MAJORITY default policy and the MDP upper
  bound, ARDESPOT.jl a random default policy and a constant upper bound.
- The POMCPs estimate leaves with random rollouts. On Tiger a random rollout that opens a door loses
  heavily, so they keep listening (POMDPSolvers.jl's POMCP at 0.1 s per step listens in every step of
  every episode) or open doors at random (the C++ POMCP).

## Offline solvers

Bounds on the optimal value at the start belief after each time budget (one CPU core, a fresh run
per budget; higher lower bounds and lower upper bounds are better), and the mean discounted return of
the policy after 600 s over 1000 simulated episodes ± standard error, every
policy simulated by the same code.

### Tiger

| solver                             | 10 s           | 100 s          | 600 s          | return (600 s policy) |
| ---------------------------------- | -------------- | -------------- | -------------- | --------------------- |
| APPL SARSOP                        | [19.37, 19.37] | [19.37, 19.37] | [19.37, 19.37] | 18.749 ± 0.976        |
| NativeSARSOP                       | [19.37, 19.37] | [19.37, 19.37] | [19.37, 19.37] | 18.749 ± 0.976        |
| NativeSARSOP (full initial bounds) | [19.37, 19.37] | [19.37, 19.37] | [19.37, 19.37] | 18.749 ± 0.976        |
| POMDPSolvers.jl HSVI               | [19.37, 19.37] | [19.37, 19.37] | [19.37, 19.37] | 18.749 ± 0.976        |
| POMDPSolvers.jl SARSOP             | [19.37, 19.37] | [19.37, 19.37] | [19.37, 19.37] | 18.749 ± 0.976        |
| ZMDP HSVI2                         | [19.37, 19.37] | [19.37, 19.37] | [19.37, 19.37] | 18.749 ± 0.976        |

### Hallway

| solver                             | 10 s            | 100 s           | 600 s           | return (600 s policy) |
| ---------------------------------- | --------------- | --------------- | --------------- | --------------------- |
| APPL SARSOP                        | [0.9745, 1.219] | [0.9946, 1.206] | [1.001, 1.204]  | 1.028 ± 0.015         |
| NativeSARSOP                       | [0.9326, 1.132] | [0.9739, 1.126] | [0.985, 1.125]  | 1.024 ± 0.015         |
| NativeSARSOP (full initial bounds) | [0.9325, 1.132] | [0.9739, 1.126] | [0.985, 1.125]  | 1.024 ± 0.015         |
| POMDPSolvers.jl HSVI               | [0.9903, 1.204] | [0.9992, 1.201] | [1.006, 1.196]  | 1.026 ± 0.015         |
| POMDPSolvers.jl SARSOP             | [0.9956, 1.202] | [1.003, 1.196]  | [1.008, 1.19]   | 1.026 ± 0.015         |
| ZMDP HSVI2                         | [0.8446, 1.21]  | [0.9283, 1.199] | [0.9545, 1.192] | 1.022 ± 0.015         |

### Hallway2

| solver                             | 10 s             | 100 s            | 600 s            | return (600 s policy) |
| ---------------------------------- | ---------------- | ---------------- | ---------------- | --------------------- |
| APPL SARSOP                        | [0.2892, 0.9256] | [0.364, 0.9032]  | [0.3917, 0.8934] | 0.525 ± 0.013         |
| NativeSARSOP                       | [0.2553, 0.852]  | [0.281, 0.8416]  | [0.3446, 0.8259] | 0.526 ± 0.013         |
| NativeSARSOP (full initial bounds) | [0.2555, 0.8519] | [0.2819, 0.8416] | [0.3446, 0.8259] | 0.526 ± 0.013         |
| POMDPSolvers.jl HSVI               | [0.3574, 0.9024] | [0.4058, 0.8889] | [0.4217, 0.8855] | 0.517 ± 0.013         |
| POMDPSolvers.jl SARSOP             | [0.3844, 0.8895] | [0.418, 0.8823]  | [0.4298, 0.8788] | 0.525 ± 0.013         |
| ZMDP HSVI2                         | [0.291, 0.9083]  | [0.3307, 0.894]  | [0.3733, 0.8812] | 0.522 ± 0.013         |

### Tag

| solver                             | 10 s             | 100 s            | 600 s            | return (600 s policy) |
| ---------------------------------- | ---------------- | ---------------- | ---------------- | --------------------- |
| APPL SARSOP                        | [-6.328, -1.404] | [-6.18, -2.104]  | [-6.142, -2.649] | -6.140 ± 0.186        |
| NativeSARSOP                       | [-6.403, -1.141] | [-6.239, -1.684] | [-6.152, -2.098] | -6.079 ± 0.185        |
| NativeSARSOP (full initial bounds) | [-6.403, -1.142] | [-6.254, -1.682] | [-6.152, -2.098] | -6.079 ± 0.185        |
| POMDPSolvers.jl HSVI               | [-6.094, -2.471] | [-6.034, -3.22]  | [-6.015, -3.803] | -5.879 ± 0.184        |
| POMDPSolvers.jl SARSOP             | [-6.055, -3.473] | [-6.026, -4.306] | [-6.015, -4.836] | -5.879 ± 0.184        |
| ZMDP HSVI2                         | [-6.433, -1.526] | [-6.236, -2.419] | [-6.15, -2.987]  | -6.063 ± 0.185        |

### RockSample 7×8

| solver                             | 10 s           | 100 s          | 600 s          | return (600 s policy) |
| ---------------------------------- | -------------- | -------------- | -------------- | --------------------- |
| APPL SARSOP                        | [19.34, 25.71] | [20.42, 25.29] | [21.05, 24.87] | 21.282 ± 0.198        |
| NativeSARSOP                       | [20.16, 25.82] | [20.6, 25.45]  | [20.84, 25.01] | 21.162 ± 0.200        |
| NativeSARSOP (full initial bounds) | [19.66, 26.17] | [20.26, 25.72] | [20.47, 25.42] | 21.095 ± 0.195        |
| POMDPSolvers.jl HSVI               | [20.69, 25.33] | [21.38, 24.56] | [21.6, 24.09]  | 21.610 ± 0.199        |
| POMDPSolvers.jl SARSOP             | [20.81, 24.93] | [21.28, 24.09] | [21.56, 23.7]  | 21.548 ± 0.200        |
| ZMDP HSVI2                         | [18.43, 25.54] | [20.82, 24.58] | [21.21, 24.18] | 21.247 ± 0.203        |

## Online planners

Mean discounted return ± standard error with a time budget per step, over episodes of
min(horizon, 90) steps from the start belief (one CPU core each).

### Tiger

| planner                | 0.01 s/step            | 0.1 s/step             |
| ---------------------- | ---------------------- | ---------------------- |
| DESPOT C++ DESPOT      | 19.401 ± 2.055 (200)   | 16.698 ± 1.194 (200)   |
| DESPOT C++ POMCP       | -254.735 ± 8.702 (200) | -252.282 ± 8.894 (200) |
| POMDPSolvers.jl DESPOT | 17.475 ± 2.009 (200)   | 17.259 ± 1.969 (200)   |
| POMDPSolvers.jl POMCP  | -4.416 ± 0.700 (200)   | -19.802 ± 0.000 (200)  |
| POMDPSolvers.jl VOPP   | 18.232 ± 1.999 (200)   | 18.837 ± 1.912 (200)   |
| ARDESPOT               | 1.116 ± 3.054 (200)    | 13.018 ± 1.811 (200)   |
| BasicPOMCP             | -0.704 ± 2.922 (200)   | 3.609 ± 0.731 (200)    |

### Hallway

| planner                | 0.01 s/step         | 0.1 s/step          |
| ---------------------- | ------------------- | ------------------- |
| DESPOT C++ DESPOT      | 0.998 ± 0.034 (200) | 1.020 ± 0.033 (200) |
| DESPOT C++ POMCP       | 0.674 ± 0.033 (200) | 0.974 ± 0.037 (200) |
| POMDPSolvers.jl DESPOT | 1.028 ± 0.035 (200) | 1.001 ± 0.035 (200) |
| POMDPSolvers.jl POMCP  | 0.839 ± 0.031 (200) | 0.928 ± 0.032 (200) |
| POMDPSolvers.jl VOPP   | 0.388 ± 0.029 (200) | 1.032 ± 0.034 (200) |
| ARDESPOT               | 0.513 ± 0.026 (200) | 0.507 ± 0.026 (200) |
| BasicPOMCP             | 0.577 ± 0.031 (200) | 0.798 ± 0.031 (200) |

### Hallway2

| planner                | 0.01 s/step         | 0.1 s/step          |
| ---------------------- | ------------------- | ------------------- |
| DESPOT C++ DESPOT      | 0.379 ± 0.026 (200) | 0.399 ± 0.027 (200) |
| DESPOT C++ POMCP       | 0.259 ± 0.024 (200) | 0.412 ± 0.028 (200) |
| POMDPSolvers.jl DESPOT | 0.519 ± 0.027 (200) | 0.505 ± 0.025 (200) |
| POMDPSolvers.jl POMCP  | 0.328 ± 0.023 (200) | 0.412 ± 0.027 (200) |
| POMDPSolvers.jl VOPP   | 0.236 ± 0.020 (200) | 0.447 ± 0.028 (200) |
| ARDESPOT               | 0.269 ± 0.025 (200) | 0.276 ± 0.026 (200) |
| BasicPOMCP             | 0.217 ± 0.026 (200) | 0.339 ± 0.027 (200) |

### Tag

| planner                | 0.01 s/step           | 0.1 s/step            |
| ---------------------- | --------------------- | --------------------- |
| DESPOT C++ DESPOT      | -9.284 ± 0.432 (200)  | -8.511 ± 0.405 (200)  |
| DESPOT C++ POMCP       | -15.045 ± 0.463 (200) | -15.163 ± 0.473 (200) |
| POMDPSolvers.jl DESPOT | -5.896 ± 0.419 (200)  | -6.382 ± 0.386 (200)  |
| POMDPSolvers.jl POMCP  | -9.168 ± 0.444 (200)  | -6.223 ± 0.440 (200)  |
| POMDPSolvers.jl VOPP   | -13.905 ± 0.564 (200) | -8.089 ± 0.402 (200)  |
| ARDESPOT               | -21.954 ± 0.491 (200) | -19.690 ± 0.464 (200) |
| BasicPOMCP             | -13.869 ± 0.485 (200) | -9.915 ± 0.487 (200)  |

### RockSample 7×8

| planner                | 0.01 s/step          | 0.1 s/step           |
| ---------------------- | -------------------- | -------------------- |
| DESPOT C++ DESPOT      | 20.045 ± 0.405 (200) | 19.154 ± 0.454 (200) |
| DESPOT C++ POMCP       | 5.816 ± 0.344 (200)  | 5.674 ± 0.382 (200)  |
| POMDPSolvers.jl DESPOT | 21.129 ± 0.454 (200) | 21.173 ± 0.472 (200) |
| POMDPSolvers.jl POMCP  | 5.251 ± 0.320 (200)  | 5.278 ± 0.286 (200)  |
| POMDPSolvers.jl VOPP   | 17.777 ± 0.424 (200) | 18.970 ± 0.441 (200) |
| ARDESPOT               | 4.533 ± 0.379 (200)  | 4.461 ± 0.364 (200)  |
| BasicPOMCP             | 3.661 ± 0.720 (200)  | 4.587 ± 0.304 (200)  |

## Setup

- CPU: Intel(R) Core(TM) i9-10900X CPU @ 3.70GHz
- OS: Linux-5.15.0-102-generic-x86_64-with-glibc2.31
- POMDPSolvers.jl: a78b704
- APPL (sarsop): d914110
- ZMDP: d07d4f9
- DESPOT: 37a3e21
- date: 2026-12-02
