"""Python access to the POMDPSolvers.jl shared library (``lib/libpomdpsolvers.jl`` built with juliac).

The library is single-threaded: calls are serialized by a lock, and parallel work (several solves,
blocks of episodes) runs in worker processes, each with its own copy of the library.

    lib = load()          # $POMDP_SOLVERS_LIB, the bundle in the wheel, or build/bundle of a checkout
    model = lib.sparse_model(succ, succ_p, obs, obs_p, reward, discount, num_observations, start)
    sol = lib.solve(model, "sarsop", max_time=10)
    sol.alphas, sol.actions, sol.lower, sol.upper, sol.stop_reason
"""

from __future__ import annotations

import contextlib
import ctypes
import multiprocessing
import os
import signal
import socket
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__version__ = "0.1.0"
#: The library's interface version this module speaks (``ps_version``).
VERSION = 5
#: The environment variable naming the library file.
LIBRARY_VARIABLE = "POMDP_SOLVERS_LIB"
#: The library's file name on this platform.
LIBRARY_NAME = {"darwin": "libpomdpsolvers.dylib", "win32": "libpomdpsolvers.dll"}.get(
    sys.platform, "libpomdpsolvers.so"
)
#: Where the library is looked for, in order: the bundle inside an installed wheel, and the bundle
#: that ``juliac --bundle build/bundle`` makes in a source checkout of POMDPSolvers.jl.
BUNDLES = (
    Path(__file__).resolve().parent / "_bundle",
    Path(__file__).resolve().parents[3] / "build" / "bundle",
)

_L, _D, _P = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
_SIGNATURES = {
    "ps_last_error": [_P, _L],
    "ps_version": [],
    "ps_model_sparse": [_L, _L, _L, _L, _L, _P, _P, _P, _P, _P, _D, _P],
    "ps_model_dense": [_L, _L, _L, _P, _P, _P, _D, _P],
    "ps_model_free": [_L],
    "ps_solve": [_L, _L, _L, _P, _L, _P, _L, _P, _L, _P, _L, _P, _P],
    "ps_bound": [_L, _L, _D],
    "ps_result_from_alphas": [_L, _L, _P, _P],
    "ps_result_info": [_L, _P],
    "ps_result_read": [_L, _P, _P, _P, _P, _P],
    "ps_result_snapshot": [_L, _L, _P, _P, _P],
    "ps_result_replay": [_L, _P],
    "ps_result_free": [_L],
    "ps_pomcp": [_L, _L, _D, _L, _D, _L, _L],
    "ps_vopp": [_L, _L, _L, _D, _L, _D, _L],
    "ps_despot": [_L, _L, _L, _L, _L, _L, _L, _L, _D, _D, _D, _L],
    "ps_planner_action": [_L, _P],
    "ps_planner_free": [_L],
    "ps_evaluate_result": [_L, _L, _L, _L, _L, _P],
    "ps_evaluate_planner": [_L, _L, _L, _L, _P],
}
_ALGORITHMS = {"sarsop": 1, "hsvi": 2}
_BOUNDS = {"qmdp": 1, "fib": 2, "blind": 3}
_ROLLOUTS = {None: 0, "majority": 1, "scenarios": 2}
#: What ended an offline solve, by the library's stop code.
STOP_REASONS = ("precision", "relative_precision", "stalled", "stagnated", "max_trials", "max_time", "interrupted")
#: The options of an offline solve in the order ``ps_solve`` takes them.
_SOLVE_OPTIONS = (
    "precision",
    "max_time",
    "max_trials",
    "stagnation_tol",
    "stagnation_window",
    "relative_precision",
    "stall_tolerance",
    "epsilon",
    "kappa",
    "delta",
    "bound_tol",
    "prune_share",
    "final_prune",
)


class SolverError(RuntimeError):
    """An error raised inside the library."""


@dataclass
class Solution:
    """Alpha vectors (K x S) with their actions, and bounds at the roots of an offline solve."""

    alphas: np.ndarray
    actions: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    trace: np.ndarray  # (n, 3): seconds, mean lower, mean upper
    trials: int
    backups: int
    seconds: float
    converged: bool
    stop_reason: str = ""  # one of STOP_REASONS; "" for a bound
    #: The policies copied during the solve, as asked for: (alphas, actions, trials, seconds) each.
    snapshots: list[tuple[np.ndarray, np.ndarray, int, float]] = field(default_factory=list)
    #: How the clock steered a SARSOP solve; passed back as ``replay``, it repeats the solve exactly.
    replay: np.ndarray | None = None


def _ptr(x: np.ndarray | None) -> int | None:
    return None if x is None else x.ctypes.data


@contextlib.contextmanager
def _interrupt_flag():
    """The address of a byte the library polls while it solves (nonzero: stop), or None.

    Python runs its signal handlers only between bytecodes, so a Ctrl-C during a long call into
    the library would wait for the call to return. Python's signal wakeup socket, though, receives
    the signal's number at once; a thread watching it sets the flag, and the library stops within
    a tenth of a second (Python then raises KeyboardInterrupt). Only the main thread can set it up.
    """
    if threading.current_thread() is not threading.main_thread():
        yield None
        return
    flag = ctypes.c_uint8(0)
    read, write = socket.socketpair()
    try:
        write.setblocking(False)
        try:
            previous = signal.set_wakeup_fd(write.fileno(), warn_on_full_buffer=False)
        except ValueError:  # not the main interpreter
            yield None
            return

        def watch():
            while True:
                data = read.recv(64)
                if not data or 0 in data:  # 0: the solve returned
                    return
                if signal.SIGINT in data:
                    flag.value = 1

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            yield ctypes.addressof(flag)
        finally:
            signal.set_wakeup_fd(previous)
            write.send(b"\x00")
            watcher.join()
    finally:
        read.close()
        write.close()


_LOADED: dict[str, Library] = {}


def _stream_modes() -> dict[int, bool]:
    """Whether stdin, stdout and stderr block, for those that are open."""
    modes = {}
    for fd in (0, 1, 2):
        try:
            modes[fd] = os.get_blocking(fd)
        except (OSError, AttributeError):  # closed; or Windows before Python 3.12
            pass
    return modes


def _restore_stream_modes(modes: dict[int, bool]) -> None:
    for fd, blocking in modes.items():
        try:
            os.set_blocking(fd, blocking)
        except (OSError, AttributeError):
            pass


def _cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "pomdp-solvers" / __version__


def _make_links(bundle: Path) -> bool:
    """Create the links ``symlinks.txt`` lists (a wheel holds none); False if the folder is read-only."""
    for line in (bundle / "symlinks.txt").read_text().splitlines():
        name, target = line.split("\t")
        try:
            os.symlink(target, bundle / name)
        except FileExistsError:
            pass
        except OSError:
            return False
    return True


def _usable(bundle: Path) -> Path:
    """The wheel's bundle with its links in place, or, if its folder is read-only, a copy in the cache."""
    listing = bundle / "symlinks.txt"
    if not listing.is_file() or (bundle / ".links").is_file():
        return bundle
    if _make_links(bundle):
        with contextlib.suppress(OSError):
            (bundle / ".links").touch()
        return bundle
    cache = _cache_dir()
    if not (cache / ".links").is_file():
        import shutil

        shutil.copytree(bundle, cache, dirs_exist_ok=True)
        if not _make_links(cache):
            raise OSError(f"cannot create the library's links in {bundle} or {cache}")
        (cache / ".links").touch()
    return cache


def _find_in(bundle: Path) -> Path | None:
    if bundle.is_dir():
        bundle = _usable(bundle)
    for sub in ("lib", "bin"):
        if (bundle / sub / LIBRARY_NAME).is_file():
            return bundle / sub / LIBRARY_NAME
    return None


def library_path() -> Path:
    """The library file: ``$POMDP_SOLVERS_LIB`` if set, else the first of [`BUNDLES`][] that holds one."""
    if os.environ.get(LIBRARY_VARIABLE):
        path = Path(os.environ[LIBRARY_VARIABLE])
        if not path.is_file():
            raise FileNotFoundError(f"{LIBRARY_VARIABLE} names {path}, which is not a file")
        return path
    for bundle in BUNDLES:
        if (path := _find_in(bundle)) is not None:
            return path
    raise FileNotFoundError(
        f"no {LIBRARY_NAME} in {', '.join(map(str, BUNDLES))}: install a wheel built for this platform, "
        f"build the library (see the README of POMDPSolvers.jl), or set {LIBRARY_VARIABLE}"
    )


def _add_dll_directories(path: Path) -> None:
    """On Windows, let the loader find the Julia runtime's DLLs next to the library."""
    if sys.platform != "win32":
        return
    bundle = path.parent.parent
    for sub in ("bin", "lib", os.path.join("lib", "julia")):
        if (bundle / sub).is_dir():
            os.add_dll_directory(str(bundle / sub))


def load(path: str | os.PathLike | None = None) -> Library:
    """The library at ``path`` (default [`library_path`][]), loaded once per process.

    Call it first from the main thread: the Julia runtime starts on the thread that loads it.
    """
    key = os.fspath(path or library_path())
    if key not in _LOADED:
        _LOADED[key] = Library(key)
    return _LOADED[key]


class Library:
    """The loaded library. One per process; methods may be called from any thread (serialized)."""

    def __init__(self, path: str | os.PathLike):
        # The Julia runtime puts the standard streams in non-blocking mode (libuv), which breaks a
        # caller reading its stdin, as worker processes fed through a pipe do: restore them.
        blocking = _stream_modes()
        _add_dll_directories(Path(path).resolve())
        self._lib = ctypes.CDLL(os.fspath(path))
        for name, args in _SIGNATURES.items():
            f = getattr(self._lib, name)
            f.argtypes, f.restype = args, _L
        self._lock = threading.Lock()
        self.path = os.fspath(path)
        version = self._call("ps_version")  # also starts the Julia runtime on this thread
        _restore_stream_modes(blocking)
        if version != VERSION:
            raise SolverError(f"{self.path} has interface version {version}, this module needs {VERSION}")

    def _call(self, name: str, *args) -> int:
        with self._lock:
            code = getattr(self._lib, name)(*args)
            if code < 0:
                buf = ctypes.create_string_buffer(1024)
                self._lib.ps_last_error(buf, 1024)
                raise SolverError(f"{name}: {buf.value.decode(errors='replace')}")
        return code

    # ── models ──

    def sparse_model(self, succ, succ_p, obs, obs_p, reward, discount, num_observations, start) -> int:
        """A model from padded lists: succ/succ_p (A, S, W), obs/obs_p (A, S, Wo), 0-based."""
        succ, obs = (np.ascontiguousarray(x, np.int32) for x in (succ, obs))
        succ_p, obs_p, reward, start = (np.ascontiguousarray(x, np.float64) for x in (succ_p, obs_p, reward, start))
        A, S, W = succ.shape
        Wo = obs.shape[2]
        return self._call(
            "ps_model_sparse",
            A,
            S,
            int(num_observations),
            W,
            Wo,
            _ptr(succ),
            _ptr(succ_p),
            _ptr(obs),
            _ptr(obs_p),
            _ptr(reward),
            float(discount),
            _ptr(start),
        )

    def dense_model(self, T, Z, reward, discount, start) -> int:
        """A model from dense tables: T (S, A, S'), Z (A, S', O), reward (S, A)."""
        T, Z, reward, start = (np.ascontiguousarray(x, np.float64) for x in (T, Z, reward, start))
        S, A, _ = T.shape
        return self._call(
            "ps_model_dense", A, S, Z.shape[2], _ptr(T), _ptr(Z), _ptr(reward), float(discount), _ptr(start)
        )

    def free_model(self, model: int) -> None:
        self._call("ps_model_free", model)

    # ── offline ──

    def solve(
        self,
        model: int,
        algorithm: str = "sarsop",
        *,
        roots=None,
        precision=1e-3,
        max_time=60.0,
        max_trials=None,
        stagnation_tol=0.0,
        stagnation_window=np.inf,
        relative_precision=None,
        stall_tolerance=None,
        epsilon=0.5,
        kappa=0.5,
        delta=0.1,
        bound_tol=None,
        snapshot_seconds=(),
        snapshot_trials=(),
        replay=None,
        prune_share=0.1,
        final_prune=True,
    ) -> Solution:
        """Solve offline from `roots` ((n, S); default the model's start) with SARSOP or HSVI2.

        The solve stops when every root's gap is below `precision`, after `max_time` seconds or
        `max_trials` trials, or when a test holds: the mean lower bound rose by less than
        `stagnation_tol` in the last `stagnation_window` seconds; the mean gap is at most
        `relative_precision` of the value; the mean gap closed by less than `stall_tolerance` of the
        value over the last half of the elapsed time (from one second on). The value is
        ``max(|lower|, |upper|)`` of the mean root bounds. Ctrl-C stops it within a tenth of a second.

        `epsilon`, `kappa` and `delta` are SARSOP's (HSVI2 uses `epsilon`); the initial bounds
        iterate to `bound_tol` (default: the solver's). The solution holds copies of the policy
        taken at `snapshot_seconds` and after `snapshot_trials` trials. A SARSOP solution's
        `replay`, passed back, repeats the solve exactly, without the clock.

        SARSOP prunes its alpha vectors in `prune_share` of the time; with `final_prune` it prunes
        them completely before the solution and each snapshot are taken, so the policies hold only
        the vectors still needed (the bounds at the roots do not change).
        """
        r = None if roots is None else np.ascontiguousarray(np.atleast_2d(roots), np.float64)
        options = {
            "precision": precision,
            "max_time": max_time,
            "max_trials": max_trials or 0,
            "stagnation_tol": stagnation_tol,
            "stagnation_window": stagnation_window,
            "relative_precision": relative_precision or 0.0,
            "stall_tolerance": stall_tolerance or 0.0,
            "epsilon": epsilon,
            "kappa": kappa,
            "delta": delta,
            "bound_tol": bound_tol or 0.0,
            "prune_share": prune_share,
            "final_prune": bool(final_prune),
        }
        opts = np.array([float(options[name]) for name in _SOLVE_OPTIONS])
        seconds = np.ascontiguousarray(snapshot_seconds, np.float64)
        trials = np.ascontiguousarray(snapshot_trials, np.int64)
        log = np.ascontiguousarray([] if replay is None else replay, np.int64)
        with _interrupt_flag() as flag:
            h = self._call(
                "ps_solve",
                model,
                _ALGORITHMS[algorithm],
                0 if r is None else r.shape[0],
                _ptr(r),
                len(opts),
                _ptr(opts),
                len(seconds),
                _ptr(seconds),
                len(trials),
                _ptr(trials),
                len(log),
                _ptr(log),
                flag,
            )
        try:
            return self._read(h)
        finally:
            self._call("ps_result_free", h)

    def bound(self, model: int, kind: str = "fib", max_time: float = np.inf) -> Solution:
        """QMDP or FIB (upper) or blind (lower) alpha vectors."""
        h = self._call("ps_bound", model, _BOUNDS[kind], float(max_time))
        try:
            return self._read(h)
        finally:
            self._call("ps_result_free", h)

    def _read(self, h: int) -> Solution:
        info = np.zeros(12)
        self._call("ps_result_info", h, _ptr(info))
        K, S, n, trials, backups, seconds, converged, ntrace, stop, nsnap, nreplay, _ = info
        alphas, actions = np.zeros((int(K), int(S))), np.zeros(int(K), np.int32)
        lower, upper, trace = np.zeros(int(n)), np.zeros(int(n)), np.zeros((int(ntrace), 3))
        self._call("ps_result_read", h, _ptr(alphas), _ptr(actions), _ptr(lower), _ptr(upper), _ptr(trace))
        snapshots = []
        for i in range(1, int(nsnap) + 1):
            meta = np.zeros(3)
            self._call("ps_result_snapshot", h, i, _ptr(meta), None, None)
            alphas_i, actions_i = np.zeros((int(meta[0]), int(S))), np.zeros(int(meta[0]), np.int32)
            self._call("ps_result_snapshot", h, i, _ptr(meta), _ptr(alphas_i), _ptr(actions_i))
            snapshots.append((alphas_i, actions_i, int(meta[1]), float(meta[2])))
        replay = None
        if nreplay > 0:
            replay = np.zeros(int(nreplay), np.int64)
            self._call("ps_result_replay", h, _ptr(replay))
        return Solution(
            alphas,
            actions,
            lower,
            upper,
            trace,
            int(trials),
            int(backups),
            float(seconds),
            bool(converged),
            STOP_REASONS[int(stop)] if n > 0 else "",
            snapshots,
            replay,
        )

    def _result(self, sol: Solution | None) -> int:
        if sol is None:
            return 0
        alphas = np.ascontiguousarray(sol.alphas, np.float64)
        actions = np.ascontiguousarray(sol.actions, np.int32)
        return self._call("ps_result_from_alphas", alphas.shape[1], alphas.shape[0], _ptr(alphas), _ptr(actions))

    def evaluate(self, model: int, sol: Solution, *, episodes=1000, steps=100, seed=0) -> tuple[float, float]:
        """Mean and standard error of the return of acting by `sol`'s alpha vectors."""
        h, out = self._result(sol), np.zeros(2)
        try:
            self._call("ps_evaluate_result", model, h, episodes, steps, seed, _ptr(out))
        finally:
            self._call("ps_result_free", h)
        return float(out[0]), float(out[1])

    # ── online ──

    def pomcp(
        self,
        model: int,
        *,
        num_simulations=1000,
        max_time=np.inf,
        max_depth=50,
        exploration=None,
        rollout_steps=None,
        seed=0,
    ) -> Planner:
        h = self._call(
            "ps_pomcp",
            model,
            num_simulations,
            float(max_time),
            max_depth,
            np.nan if exploration is None else float(exploration),
            -1 if rollout_steps is None else rollout_steps,
            seed,
        )
        return Planner(self, h)

    def vopp(
        self, model: int, *, num_episodes=16384, num_iterations=32, max_time=np.inf, max_depth=50, eta=2.0, seed=0
    ) -> Planner:
        h = self._call("ps_vopp", model, num_episodes, num_iterations, float(max_time), max_depth, float(eta), seed)
        return Planner(self, h)

    def despot(
        self,
        model: int,
        *,
        lower: Solution | None = None,
        upper: Solution | None = None,
        rollout=None,
        num_scenarios=500,
        max_depth=90,
        max_trials=200,
        max_nodes=1 << 18,
        max_time=np.inf,
        lam=0.01,
        xi=0.95,
        seed=0,
    ) -> Planner:
        """DESPOT with alpha-vector bounds (default: blind below, FIB above); `rollout` "majority" or
        "scenarios" for the C++ code's default-policy lower bounds."""
        lo, up = self._result(lower), self._result(upper)
        try:
            h = self._call(
                "ps_despot",
                model,
                lo,
                up,
                _ROLLOUTS[rollout],
                num_scenarios,
                max_depth,
                max_trials,
                max_nodes,
                float(max_time),
                float(lam),
                float(xi),
                seed,
            )
        finally:
            for r in (lo, up):
                if r:
                    self._call("ps_result_free", r)
        return Planner(self, h)


class Planner:
    """An online planner in the library."""

    def __init__(self, lib: Library, handle: int):
        self._lib, self.handle = lib, handle

    def action(self, belief) -> int:
        b = np.ascontiguousarray(belief, np.float64)
        return self._lib._call("ps_planner_action", self.handle, _ptr(b))

    def evaluate(self, *, episodes=100, steps=90, seed=0) -> tuple[float, float]:
        out = np.zeros(2)
        self._lib._call("ps_evaluate_planner", self.handle, episodes, steps, seed, _ptr(out))
        return float(out[0]), float(out[1])

    def __del__(self):
        try:
            self._lib._call("ps_planner_free", self.handle)
        except Exception:
            pass


# ── parallel solves in worker processes ──

_WORKER: dict = {}


def _worker_init(path, model_kwargs):
    lib = Library(path)
    _WORKER["lib"], _WORKER["model"] = lib, lib.sparse_model(**model_kwargs)


def _worker_solve(kwargs):
    return _WORKER["lib"].solve(_WORKER["model"], **kwargs)


def solve_many(path, model_kwargs: dict, jobs: list[dict], n_workers: int | None = None) -> list[Solution]:
    """Run independent solves (one dict of `Library.solve` arguments each, e.g. one per starting belief)
    in `n_workers` processes (default: all cores), each loading the library and the model once."""
    n = n_workers or os.cpu_count() or 1
    with ProcessPoolExecutor(
        n, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init, initargs=(path, model_kwargs)
    ) as pool:
        return list(pool.map(_worker_solve, jobs))
