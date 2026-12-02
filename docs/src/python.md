# Python

The Python package `pomdp-solvers` (in `python/`) calls the compiled library through `ctypes`.

## Installation

The wheels of each [release](https://github.com/jbrea/POMDPSolvers.jl/releases) hold the
compiled library and the Julia runtime it needs, so no Julia installation is needed. There is one
wheel per platform, for every Python version from 3.11:

| platform                            | wheel                                                     |
| ----------------------------------- | --------------------------------------------------------- |
| Linux x86_64 (glibc 2.17 or newer)  | `pomdp_solvers-0.1.0-py3-none-manylinux_2_17_x86_64.whl`  |
| Linux aarch64 (glibc 2.18 or newer) | `pomdp_solvers-0.1.0-py3-none-manylinux_2_18_aarch64.whl` |
| macOS 11 or newer, Apple silicon    | `pomdp_solvers-0.1.0-py3-none-macosx_11_0_arm64.whl`      |
| macOS 11 or newer, Intel            | `pomdp_solvers-0.1.0-py3-none-macosx_11_0_x86_64.whl`     |
| Windows x86_64                      | `pomdp_solvers-0.1.0-py3-none-win_amd64.whl`              |

### In a project

List the wheels in the project's `pyproject.toml`, each with the platform it is for; the package
manager installs the one that fits (and a lock file records all five):

```toml
[project]
dependencies = [
    "pomdp-solvers @ https://github.com/jbrea/POMDPSolvers.jl/releases/download/v0.1.0/pomdp_solvers-0.1.0-py3-none-manylinux_2_17_x86_64.whl ; sys_platform == 'linux' and platform_machine == 'x86_64'",
    "pomdp-solvers @ https://github.com/jbrea/POMDPSolvers.jl/releases/download/v0.1.0/pomdp_solvers-0.1.0-py3-none-manylinux_2_18_aarch64.whl ; sys_platform == 'linux' and platform_machine == 'aarch64'",
    "pomdp-solvers @ https://github.com/jbrea/POMDPSolvers.jl/releases/download/v0.1.0/pomdp_solvers-0.1.0-py3-none-macosx_11_0_arm64.whl ; sys_platform == 'darwin' and platform_machine == 'arm64'",
    "pomdp-solvers @ https://github.com/jbrea/POMDPSolvers.jl/releases/download/v0.1.0/pomdp_solvers-0.1.0-py3-none-macosx_11_0_x86_64.whl ; sys_platform == 'darwin' and platform_machine == 'x86_64'",
    "pomdp-solvers @ https://github.com/jbrea/POMDPSolvers.jl/releases/download/v0.1.0/pomdp_solvers-0.1.0-py3-none-win_amd64.whl ; sys_platform == 'win32'",
]
```

then `uv sync` (or `uv lock`). These are standard dependency specifiers (PEP 508), which other
tools that read `pyproject.toml` accept as well; the recipe is tested with uv.

### In an existing environment

With the wheel for your platform from the table:

```sh
uv pip install https://github.com/jbrea/POMDPSolvers.jl/releases/download/v0.1.0/pomdp_solvers-0.1.0-py3-none-manylinux_2_17_x86_64.whl
```

### From a checkout

Build the library (see the README), then `uv run --project python ...` uses the package in
`python/` with the library in `build/bundle`, or set `$POMDP_SOLVERS_LIB` to a library file.

## Usage

```python
import numpy as np
import pomdp_solvers as ps

lib = ps.load()
T = np.zeros((2, 3, 2))
T[:, 0, :] = np.eye(2)
T[:, 1:, :] = 0.5  # T (S, A, S')
Z = np.full((3, 2, 2), 0.5)
Z[0] = [[0.85, 0.15], [0.15, 0.85]]  # Z (A, S', O)
R = np.array([[-1.0, -100.0, 10.0], [-1.0, 10.0, -100.0]])  # R (S, A)
model = lib.dense_model(T, Z, R, 0.95, [0.5, 0.5])
sol = lib.solve(model, "sarsop", max_time=5)
sol.alphas, sol.actions, sol.lower, sol.upper, sol.stop_reason
lib.evaluate(model, sol, episodes=1000)
planner = lib.despot(model)
planner.action([0.5, 0.5])
```

- The library is single-threaded; calls are serialized by a lock. `ps.solve_many` runs independent
  solves in worker processes, each loading the library and the model once.
- Ctrl-C stops a running solve within a tenth of a second and raises `KeyboardInterrupt`.
- `$POMDP_SOLVERS_LIB` names a library file to use instead of the wheel's, for instance one built
  from a checkout (see the README).
- The C interface itself is documented in `lib/libpomdpsolvers.jl`: integer handles, C-ordered
  arrays, 0-based indices, 64-bit integers; the release also carries the bare library bundles.
