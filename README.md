# POMDPSolvers.jl

[![CI](https://github.com/jbrea/POMDPSolvers.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/jbrea/POMDPSolvers.jl/actions/workflows/CI.yml)
[![Wheels](https://github.com/jbrea/POMDPSolvers.jl/actions/workflows/Wheels.yml/badge.svg)](https://github.com/jbrea/POMDPSolvers.jl/actions/workflows/Wheels.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://jbrea.github.io/POMDPSolvers.jl/dev/)

Offline (SARSOP, HSVI2) and online (POMCP, DESPOT, VOPP) solvers for discrete POMDPs with dense or
sparse tables, on the CPU. The package is written so that it compiles with `juliac --trim` into a
small shared library with a C interface; the Python package `pomdp-solvers` ships that library in
its wheels, so **Python users need no Julia installation**.

Status: 0.1, research code; the interfaces may still change.

## Python, without Julia

Wheels for Linux (x86_64, aarch64), macOS 11 or newer (Apple silicon, Intel) and Windows (x86_64),
one per platform for every Python version from 3.11, are attached to each
[release](https://github.com/jbrea/POMDPSolvers.jl/releases). To use them in a project, list them
in its `pyproject.toml` with the platform each is for, and run `uv sync`; the
[installation instructions](https://jbrea.github.io/POMDPSolvers.jl/dev/python/#Installation) have the
lines to copy.

```python
import numpy as np
import pomdp_solvers as ps

lib = ps.load()
# Tiger: T (S, A, S'), Z (A, S', O), reward (S, A); listen, open left, open right
T = np.zeros((2, 3, 2))
T[:, 0, :] = np.eye(2)
T[:, 1:, :] = 0.5
Z = np.full((3, 2, 2), 0.5)
Z[0] = [[0.85, 0.15], [0.15, 0.85]]
R = np.array([[-1.0, -100.0, 10.0], [-1.0, 10.0, -100.0]])
model = lib.dense_model(T, Z, R, 0.95, [0.5, 0.5])

sol = lib.solve(model, "sarsop", max_time=5)  # alpha vectors and bounds at the start belief
print(sol.lower, sol.upper, sol.stop_reason)
print(lib.evaluate(model, sol, episodes=1000))  # mean discounted return, standard error
planner = lib.despot(model)  # an online planner
print(planner.action([0.5, 0.5]))
```

Large models go in sparse, as padded successor and observation lists (`lib.sparse_model`). The
library runs on one core; `ps.solve_many` runs independent solves in worker processes. Ctrl-C
stops a running solve at once. More in the [Python page of the docs](https://jbrea.github.io/POMDPSolvers.jl/dev/python/).

## Julia

```julia
using Pkg; Pkg.add(url="https://github.com/jbrea/POMDPSolvers.jl")

using POMDPSolvers
T = zeros(2, 3, 2); T[:, 1, :] = [1 0; 0 1]; T[:, 2:3, :] .= 0.5   # T[s, a, s′]
Z = fill(0.5, 3, 2, 2); Z[1, :, :] = [0.85 0.15; 0.15 0.85]        # Z[a, s′, o]
R = [-1.0 -100.0 10.0; -1.0 10.0 -100.0]                           # R[s, a]
m = TabularPOMDP(T, Z, R, 0.95; initial=[0.5, 0.5])

sol = solve_sarsop(m; max_time=5.0)
sol.lower_value, sol.upper_value, sol.stop_reason
evaluate(AlphaVectorPolicy(sol.lower), m; episodes=1000, steps=100)
action(DESPOT(m; lower=blind(m), upper=fib(m)), initial_belief(m))
```

Julia 1.12 or newer. See the [documentation](https://jbrea.github.io/POMDPSolvers.jl/dev/).

## Building the library yourself

The release also carries the bare library bundles (`libpomdpsolvers-<platform>.tar.gz`) for use
from C or other languages; the C interface is documented at the top of
[`lib/libpomdpsolvers.jl`](lib/libpomdpsolvers.jl). To build it from a checkout, with Julia 1.13 and
[JuliaC](https://github.com/JuliaLang/JuliaC.jl):

```sh
julia --project=@juliac -e 'using Pkg; Pkg.add("JuliaC")'
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=@juliac -m JuliaC --output-lib build/bundle/lib/libpomdpsolvers --project . \
      --trim=safe --compile-ccallable --experimental --bundle build/bundle --privatize \
      --jl-option threads=1 lib/libpomdpsolvers.jl
```

The Python package in `python/` finds `build/bundle` of the checkout it sits in
(`uv run --project python ...`), or any library named by `$POMDP_SOLVERS_LIB`. A platform wheel:
`python python/tools/prepare_bundle.py build/bundle && uv build --wheel python`.

The library is built with one thread: in a shared library, Julia's garbage collector crashes when
worker threads exist, so parallel work belongs in processes.

## Development

```sh
julia --project=. -e 'using Pkg; Pkg.test()'                     # Julia tests (about 5 minutes)
cd python && POMDP_SOLVERS_LIB=../build/bundle/lib/libpomdpsolvers.so uv run --with pytest pytest
uvx pre-commit run --all-files                                    # lint hooks
julia --project=docs docs/make.jl                                 # the docs, in docs/build
```

CI: `CI.yml` (Julia tests, Linux), `Wheels.yml` (library, wheel and its tests with Python 3.11 and
3.13: Linux x86_64 on pull requests and main, all five platforms on a tag `v*`, which makes a
release, or a manual run), `Docs.yml` (Documenter, deployed to GitHub Pages), `Lint.yml` (pre-commit).

## Licence

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code this package follows and the
libraries the prebuilt bundles carry.
