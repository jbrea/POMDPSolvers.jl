# pomdp-solvers

Python access to [POMDPSolvers.jl](https://github.com/jbrea/POMDPSolvers.jl) without Julia: the
wheels carry the package compiled with `juliac --trim` into a shared library (SARSOP, HSVI2,
POMCP, DESPOT and VOPP for tabular POMDPs, on the CPU).

```python
import numpy as np
import pomdp_solvers as ps

lib = ps.load()
# Tiger: T (S, A, S'), Z (A, S', O), reward (S, A)
T = np.zeros((2, 3, 2))
T[:, 0, :] = np.eye(2)
T[:, 1:, :] = 0.5
Z = np.full((3, 2, 2), 0.5)
Z[0] = [[0.85, 0.15], [0.15, 0.85]]
R = np.array([[-1.0, -100.0, 10.0], [-1.0, 10.0, -100.0]])
model = lib.dense_model(T, Z, R, 0.95, [0.5, 0.5])
sol = lib.solve(model, "sarsop", max_time=5)
print(sol.lower, sol.upper, sol.stop_reason)
```

See the [repository's README](https://github.com/jbrea/POMDPSolvers.jl#readme) for installation,
the interface and its conventions.
