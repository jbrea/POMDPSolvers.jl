"""The binding against the built library: offline solves, their stopping rules, snapshots, replays and interrupts."""

import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import pomdp_solvers as ps

ROOT = Path(__file__).resolve().parents[2]


def problem(name: str) -> Path | None:
    """A benchmark problem's file in test/problems."""
    for d in (ROOT / "test" / "problems",):
        if (d / f"{name}.npz").exists():
            return d / f"{name}.npz"
    return None


PRUNE_PROBLEM = problem("hallway2")

TIGER_VALUE = 19.3713  # the optimal value at the uniform belief, discount 0.95


def tiger_tables():
    """Tiger: T (S, A, S'), Z (A, S', O), reward (S, A); listen, open left, open right."""
    T = np.zeros((2, 3, 2))
    T[:, 0, :] = np.eye(2)
    T[:, 1:, :] = 0.5
    Z = np.full((3, 2, 2), 0.5)
    Z[0] = [[0.85, 0.15], [0.15, 0.85]]
    R = np.array([[-1.0, -100.0, 10.0], [-1.0, 10.0, -100.0]])
    return T, Z, R


@pytest.fixture(scope="module")
def lib():
    return ps.load()


@pytest.fixture(scope="module")
def tiger(lib):
    T, Z, R = tiger_tables()
    model = lib.dense_model(T, Z, R, 0.95, [0.5, 0.5])
    yield model
    lib.free_model(model)


@pytest.fixture(scope="module")
def sparse_tiger(lib):
    T, Z, R = tiger_tables()
    succ = np.tile(np.arange(2, dtype=np.int32), (3, 2, 1))  # every successor listed, some with 0
    succ_p = np.transpose(T, (1, 0, 2))
    obs = np.tile(np.arange(2, dtype=np.int32), (3, 2, 1))
    model = lib.sparse_model(succ, succ_p, obs, Z, R, 0.95, 2, [0.5, 0.5])
    yield model
    lib.free_model(model)


def test_load_once(lib):
    assert ps.load() is lib


@pytest.mark.parametrize("algorithm", ["sarsop", "hsvi"])
def test_tiger_converges(lib, tiger, sparse_tiger, algorithm):
    for model in (tiger, sparse_tiger):
        sol = lib.solve(model, algorithm, precision=1e-3, max_time=30)
        assert sol.converged and sol.stop_reason == "precision"
        assert sol.lower[0] == pytest.approx(TIGER_VALUE, abs=2e-3)
        assert sol.upper[0] - sol.lower[0] < 1e-3
        assert sol.alphas.shape == (len(sol.actions), 2)
        assert sol.snapshots == [] and (sol.replay is not None) == (algorithm == "sarsop")
        assert (sol.alphas @ [0.5, 0.5]).max() >= sol.lower[0] - 1e-6


def test_several_roots(lib, tiger):
    roots = np.array([[0.5, 0.5], [0.85, 0.15], [0.03, 0.97]])
    sol = lib.solve(tiger, roots=roots, precision=1e-3, max_time=30)
    assert sol.lower.shape == sol.upper.shape == (3,)
    assert np.all((sol.alphas @ roots.T).max(axis=0) >= sol.lower - 1e-6)
    assert sol.lower[2] > sol.lower[0]


@pytest.mark.parametrize("algorithm", ["sarsop", "hsvi"])
def test_budgets_and_tests(lib, tiger, algorithm):
    short = lib.solve(tiger, algorithm, max_trials=2, precision=1e-9)
    assert short.trials == 2 and short.stop_reason == "max_trials" and not short.converged
    # a relative precision of 100% holds at once: the bounds never differ by more than the value
    loose = lib.solve(tiger, algorithm, precision=1e-9, relative_precision=10.0, max_time=30)
    assert loose.stop_reason == "relative_precision"
    _, lo, hi = loose.trace[-1]
    assert hi - lo <= 10.0 * max(abs(lo), abs(hi))


def test_snapshots(lib, tiger):
    sol = lib.solve(tiger, max_trials=8, precision=1e-9, snapshot_trials=[4, 6])
    assert [trial for *_, trial, _ in sol.snapshots] == [4, 6]
    alphas, actions, trial, seconds = sol.snapshots[0]
    assert 0 <= seconds <= sol.seconds
    assert alphas.shape == (len(actions), 2)
    again = lib.solve(tiger, max_trials=4, precision=1e-9)
    np.testing.assert_array_equal(again.alphas, alphas)
    np.testing.assert_array_equal(again.actions, actions)


def tag(lib):
    d = np.load(problem("tag"))
    return lib.sparse_model(
        d["succ"],
        d["succ_p"],
        d["obs"],
        d["obs_p"],
        d["reward"],
        float(d["discount"]),
        int(d["num_observations"]),
        d["start"],
    )


@pytest.mark.skipif(problem("tag") is None, reason="no benchmark problems")
def test_replay_repeats_a_timed_solve(lib):
    model = tag(lib)
    sol = lib.solve(model, max_time=1.5, precision=1e-9, snapshot_seconds=[0.7])
    assert sol.stop_reason == "max_time" and sol.replay is not None
    again = lib.solve(model, max_time=0.1, precision=1e-9, replay=sol.replay, snapshot_trials=[sol.snapshots[0][2]])
    assert again.stop_reason == "max_trials" and again.trials == sol.trials
    np.testing.assert_array_equal(again.alphas, sol.alphas)
    np.testing.assert_array_equal(again.lower, sol.lower)
    np.testing.assert_array_equal(again.snapshots[0][0], sol.snapshots[0][0])
    np.testing.assert_array_equal(again.replay, sol.replay)
    lib.free_model(model)


@pytest.mark.skipif(problem("tag") is None, reason="no benchmark problems")
def test_a_signal_stops_a_solve_at_once(lib):
    model = tag(lib)
    caught = []
    previous = signal.signal(signal.SIGINT, lambda *_: caught.append(True))  # instead of KeyboardInterrupt
    try:
        threading.Timer(0.5, signal.raise_signal, (signal.SIGINT,)).start()
        t0 = time.monotonic()
        sol = lib.solve(model, max_time=20, precision=1e-9)
        elapsed = time.monotonic() - t0
    finally:
        signal.signal(signal.SIGINT, previous)
    assert sol.stop_reason == "interrupted" and elapsed < 2 and caught
    lib.free_model(model)


def test_errors(lib, tiger):
    with pytest.raises(ps.SolverError, match="unknown"):
        lib.solve(12345)
    with pytest.raises(KeyError):
        lib.solve(tiger, "pbvi")


@pytest.mark.skipif(PRUNE_PROBLEM is None, reason="no benchmark problems")
def test_final_prune_keeps_the_bounds_with_fewer_vectors(lib):
    d = np.load(PRUNE_PROBLEM)
    model = lib.sparse_model(
        d["succ"],
        d["succ_p"],
        d["obs"],
        d["obs_p"],
        d["reward"],
        float(d["discount"]),
        int(d["num_observations"]),
        d["start"],
    )
    raw = lib.solve(model, max_time=2.0, final_prune=False)
    pruned = lib.solve(model, replay=raw.replay)  # the same solve, pruned completely at the end
    assert len(pruned.actions) <= len(raw.actions)  # Hallway2 may keep every vector
    np.testing.assert_array_equal(pruned.lower, raw.lower)
    np.testing.assert_array_equal(pruned.upper, raw.upper)
    with pytest.raises(ps.SolverError, match="prune_share"):
        lib.solve(model, max_trials=1, prune_share=2.0)
    lib.free_model(model)


def test_bounds_bracket_the_value(lib, tiger):
    b = np.array([0.5, 0.5])
    blind, qmdp, fib = (lib.bound(tiger, kind) for kind in ("blind", "qmdp", "fib"))
    lower, upper = (np.max(s.alphas @ b) for s in (blind, fib))
    assert lower <= TIGER_VALUE <= upper <= np.max(qmdp.alphas @ b) + 1e-9


def test_evaluate_a_solved_policy(lib, tiger):
    sol = lib.solve(tiger, max_time=5)
    mean, se = lib.evaluate(tiger, sol, episodes=2000, steps=100, seed=1)
    assert abs(mean - TIGER_VALUE) < 5 * se + 0.5
    assert lib.evaluate(tiger, sol, episodes=50, seed=3) == lib.evaluate(tiger, sol, episodes=50, seed=3)


@pytest.mark.parametrize("planner", ["pomcp", "despot", "vopp"])
def test_online_planners(lib, tiger, planner):
    budgets = {"pomcp": {"num_simulations": 2000}, "despot": {"max_trials": 100}, "vopp": {"num_iterations": 8}}
    p = getattr(lib, planner)(tiger, seed=1, **budgets[planner])
    assert p.action([0.5, 0.5]) == 0  # listen when unsure
    if planner == "pomcp":  # random rollouts: POMCP keeps listening on the tiger
        assert p.action([0.99, 0.01]) in (0, 1, 2)
        return
    assert p.action([0.99, 0.01]) == 2  # open the door away from the tiger
    mean, _ = p.evaluate(episodes=10, steps=30, seed=1)
    assert mean > 0


def test_solve_many_in_worker_processes(lib):
    """Each worker process loads the library and the model (spawned processes on macOS and Windows)."""
    T, Z, R = tiger_tables()
    succ = np.tile(np.arange(2, dtype=np.int32), (3, 2, 1))
    model_kwargs = {
        "succ": succ,
        "succ_p": np.transpose(T, (1, 0, 2)),
        "obs": succ.copy(),
        "obs_p": Z,
        "reward": R,
        "discount": 0.95,
        "num_observations": 2,
        "start": [0.5, 0.5],
    }
    jobs = [{"roots": [b, 1 - b], "max_time": 5} for b in (0.5, 0.7, 0.9)]
    sols = ps.solve_many(lib.path, model_kwargs, jobs, n_workers=2)
    assert [s.stop_reason for s in sols] == ["precision"] * 3
    assert sols[0].lower[0] == pytest.approx(TIGER_VALUE, abs=1e-2)
    assert sols[0].lower[0] < sols[2].lower[0]  # surer of the tiger's side: worth more
