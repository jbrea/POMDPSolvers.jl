# Benchmark

POMDPSolvers.jl against other POMDP solvers on classic problems from the literature:

- problems: Tiger, Hallway, Hallway2, Tag and RockSample 7×8, the `.pomdp` files of APPL's examples;
- offline: APPL's SARSOP (`pomdpsol`), ZMDP's HSVI2 and NativeSARSOP.jl, against POMDPSolvers.jl's
  SARSOP and HSVI2, each with a fresh run per time budget (10, 100, 600 s) on one core; every
  final policy is simulated by the same code (POMDPSolvers.jl's, through `pomdp_solvers`);
- online: the DESPOT authors' C++ DESPOT and POMCP, BasicPOMCP.jl and ARDESPOT.jl, against
  POMDPSolvers.jl's POMCP, DESPOT and VOPP, with 0.01 and 0.1 s per step, 200 episodes each.

The results are in `results/` and on the [Benchmarks page](https://jbrea.github.io/POMDPSolvers.jl/dev/benchmarks/)
of the documentation.

## Running it

```sh
bash benchmark/build_external.sh     # APPL, ZMDP and DESPOT from their sources, and the problems
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/pomdpsjl -e 'using Pkg; Pkg.instantiate()'
JOBS=10 bash benchmark/run_all.sh    # about 3 hours with 10 jobs at a time; writes docs/src/benchmarks.md
```

`build_external.sh` needs git, a C++ compiler, cmake, make, bison and flex. The Python side runs
`pomdp_solvers` from `python/` with the library built in `build/bundle` (see the main README), or
from a release wheel: `PY="uv run --no-project --with numpy --with <wheel URL> python"`.

| file                      | what                                                                                        |
| ------------------------- | ------------------------------------------------------------------------------------------- |
| `build_external.sh`       | clones and builds the C++ solvers at fixed commits into `external/`                         |
| `external.py`             | problems (`prepare`), APPL and ZMDP (offline), DESPOT's code (online), `evaluate`, `report` |
| `pomdpfile.py`            | Cassandra's `.pomdp` format, APPL's and ZMDP's policy files                                 |
| `offline.jl`, `online.jl` | POMDPSolvers.jl's solvers and planners                                                      |
| `pomdpsjl/`               | NativeSARSOP, BasicPOMCP and ARDESPOT (POMDPs.jl), with their own environment               |
| `run_all.sh`              | everything, then the report                                                                 |

Settings worth knowing when reading the tables:

- NativeSARSOP's default stops each initial bound after 1 s; a fast informed bound cut short need
  not bound the optimal value from above. "full initial bounds" runs them to convergence.
- POMDPSolvers.jl's DESPOT gets the alpha vectors of a 10 s SARSOP solve as its lower bound,
  computed before the episodes; DESPOT's C++ code uses its MAJORITY default policy and the MDP
  upper bound; ARDESPOT.jl a random default policy and a constant upper bound, as its
  documentation suggests.
- The POMCPs roll out with random actions, which on Tiger means they rarely dare to open a door.
- With 200 episodes, differences of a few standard errors between planners are noise.
