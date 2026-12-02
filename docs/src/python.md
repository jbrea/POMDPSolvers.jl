# Python

The Python package `pomdp-solvers` (in `python/`) calls the compiled library through `ctypes`. Its
wheels hold the library and the Julia runtime it needs, for Linux (x86_64, aarch64; glibc 2.28
or newer), macOS (arm64, x86_64) and Windows (x86_64); one wheel per platform serves every Python 3
version from 3.11.

The wheels are attached to each [release](https://github.com/jbrea/POMDPSolvers.jl/releases).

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
