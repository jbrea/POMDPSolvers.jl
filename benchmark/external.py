"""The benchmark's Python side: problems, the C++ solvers, the common evaluation and the report.

    python external.py prepare                                 # problems/*.pomdp -> problems/*.npz
    python external.py appl|zmdp <problem> <seconds> <out.json>
    python external.py cpp_despot|cpp_pomcp <problem> <seconds per step> <episodes> <out.json>
    python external.py evaluate [results]                      # simulate every saved offline policy
    python external.py report [results] [out.md]               # the tables of docs/src/benchmarks.md

The C++ solvers are APPL's ``pomdpsol`` (SARSOP, by SARSOP's authors), ZMDP (HSVI2, by HSVI's
author) and the DESPOT authors' code (DESPOT and POMCP), built by ``build_external.sh`` into
``external/``. Every offline policy (alpha vectors) is simulated the same way by ``evaluate``,
with POMDPSolvers.jl's simulator through the Python package ``pomdp_solvers``.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from pomdpfile import read_appl_policy, read_pomdp, read_zmdp_policy, write_pomdp

HERE = Path(__file__).resolve().parent
PROBLEMS = HERE / "problems"
EXTERNAL = HERE / "external"
FILES = {  # problem name -> the .pomdp file of APPL's examples/POMDP
    "tiger": "Tiger",
    "hallway": "Hallway",
    "hallway2": "Hallway2",
    "tag": "TagAvoid",
    "rocksample78": "RockSample_7_8",
}
POMDPSOL = os.environ.get("POMDPSOL", str(EXTERNAL / "sarsop" / "src" / "pomdpsol"))
POMDPCONVERT = os.environ.get("POMDPCONVERT", str(EXTERNAL / "sarsop" / "src" / "pomdpconvert"))
ZMDP = os.environ.get("ZMDP", str(EXTERNAL / "zmdp" / "bin" / "linux5" / "zmdp"))
DESPOT = os.environ.get("DESPOT", str(EXTERNAL / "despot" / "examples" / "pomdpx_models" / "pomdpx"))
EVAL_EPISODES = 1000


def horizon(discount: float, cap: int = 1000) -> int:
    """The effective horizon, discount^t < 1e-3."""
    return min(math.ceil(math.log(1e-3) / math.log(discount)), cap)


def pomdp_file(name: str) -> Path:
    return PROBLEMS / f"{FILES[name]}.pomdp"


def write_result(out: str | Path, result: dict) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


def prepare() -> None:
    for name, stem in FILES.items():
        m = read_pomdp(PROBLEMS / f"{stem}.pomdp")
        np.savez(PROBLEMS / f"{name}.npz", **m)
        print(name, m["succ"].shape, flush=True)


def appl(name: str, budget: float, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    policy = Path(out).with_suffix(".policy")
    t0 = time.monotonic()
    cmd = [POMDPSOL, "--timeout", str(budget), "--memory", "16000", "-o", str(policy), str(pomdp_file(name))]
    log = subprocess.run(cmd, check=False, capture_output=True, text=True).stdout
    seconds = time.monotonic() - t0
    Path(out).with_suffix(".log").write_text(log)
    # progress rows: time, #trial, #backup, lower bound, upper bound, precision, #alphas, #beliefs
    rows = [r.split() for r in log.splitlines()]
    rows = [r for r in rows if len(r) == 8 and all(_number(x) for x in r)]
    m = np.load(PROBLEMS / f"{name}.npz")
    alphas, actions = read_appl_policy(policy, m["succ"].shape[1])
    np.savez(Path(out).with_suffix(".npz"), alphas=alphas, actions=actions)
    write_result(
        out,
        {
            "problem": name,
            "solver": "APPL SARSOP",
            "budget": budget,
            "seconds": seconds,
            "lower": float(rows[-1][3]),
            "upper": float(rows[-1][4]),
            "alphas": len(actions),
            "policy": Path(out).with_suffix(".npz").name,
        },
    )


def zmdp(name: str, budget: float, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    policy = Path(out).with_suffix(".policy")
    t0 = time.monotonic()
    cmd = [ZMDP, "solve", "-s", "hsvi", "-t", str(budget), "-o", str(policy), str(pomdp_file(name))]
    log = subprocess.run(cmd, check=False, capture_output=True, text=True)
    seconds = time.monotonic() - t0
    text = log.stdout + log.stderr
    Path(out).with_suffix(".log").write_text(text)
    found = re.findall(r"bounds \[\s*(\S+)\s*\.\.\s*(\S+)\s*\]", text)
    m = np.load(PROBLEMS / f"{name}.npz")
    alphas, actions = read_zmdp_policy(policy, m["succ"].shape[1])
    np.savez(Path(out).with_suffix(".npz"), alphas=alphas, actions=actions)
    write_result(
        out,
        {
            "problem": name,
            "solver": "ZMDP HSVI2",
            "budget": budget,
            "seconds": seconds,
            "lower": float(found[-1][0]),
            "upper": float(found[-1][1]),
            "alphas": len(actions),
            "policy": Path(out).with_suffix(".npz").name,
        },
    )


def cpp_online(planner: str, name: str, budget: float, episodes: int, out: str) -> None:
    """The DESPOT authors' code, its DESPOT or its POMCP, with ``budget`` seconds per step."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    work = HERE / "problems" / "pomdpx"
    work.mkdir(parents=True, exist_ok=True)
    pomdpx = work / f"{name}.pomdpx"
    m = dict(np.load(PROBLEMS / f"{name}.npz"))
    if not pomdpx.exists():
        write_pomdp(work / f"{name}.pomdp", m)
        subprocess.run([POMDPCONVERT, f"{name}.pomdp"], cwd=work, capture_output=True, check=True)
    steps = horizon(float(m["discount"]), cap=90)
    cmd = [
        DESPOT,
        "-m",
        str(pomdpx),
        "-t",
        str(budget),
        "-n",
        "500",
        "-s",
        str(steps),
        "-g",
        str(float(m["discount"])),
        "-d",
        str(steps),
        "--runs",
        str(episodes),
        "-r",
        "1",
        "--solver",
        "POMCP" if planner == "cpp_pomcp" else "DESPOT",
        "--lbtype",
        "MAJORITY",
        "--ubtype",
        "MDP",
        "--silence",
    ]
    t0 = time.monotonic()
    log = subprocess.run(cmd, check=False, capture_output=True, text=True)
    Path(out).with_suffix(".log").write_text(log.stdout + log.stderr)
    found = re.findall(r"Average total discounted reward \(stderr\) = (\S+) \((\S+)\)", log.stdout)
    if not found:
        raise RuntimeError(f"no result from DESPOT's code; see {Path(out).with_suffix('.log')}")
    write_result(
        out,
        {
            "problem": name,
            "planner": "DESPOT C++ " + ("POMCP" if planner == "cpp_pomcp" else "DESPOT"),
            "seconds_per_step": budget,
            "episodes": episodes,
            "steps": steps,
            "mean": float(found[-1][0]),
            "se": float(found[-1][1]),
            "wall": time.monotonic() - t0,
        },
    )


def evaluate(results: str = "results") -> None:
    """Simulate every saved offline policy that has no value yet: EVAL_EPISODES episodes over the
    effective horizon from the start belief."""
    import pomdp_solvers as ps

    lib = ps.load()
    models = {}
    for path in sorted(Path(results).glob("offline/*/*.json")):
        r = json.loads(path.read_text())
        if "mean" in r or "policy" not in r:
            continue
        name = r["problem"]
        if name not in models:
            d = np.load(PROBLEMS / f"{name}.npz")
            models[name] = (
                lib.sparse_model(
                    d["succ"],
                    d["succ_p"],
                    d["obs"],
                    d["obs_p"],
                    d["reward"],
                    float(d["discount"]),
                    int(d["num_observations"]),
                    d["start"],
                ),
                horizon(float(d["discount"])),
            )
        model, steps = models[name]
        p = np.load(path.parent / r["policy"])
        sol = ps.Solution(
            p["alphas"], p["actions"].astype(np.int32), np.zeros(0), np.zeros(0), np.zeros((0, 3)), 0, 0, 0.0, False
        )
        r["mean"], r["se"] = lib.evaluate(model, sol, episodes=EVAL_EPISODES, steps=steps, seed=1)
        r["eval_steps"], r["eval_episodes"] = steps, EVAL_EPISODES
        path.write_text(json.dumps(r, indent=1))
        print(path, r["mean"], r["se"], flush=True)


# ── report ──

TITLES = {
    "tiger": "Tiger",
    "hallway": "Hallway",
    "hallway2": "Hallway2",
    "tag": "Tag",
    "rocksample78": "RockSample 7×8",
}


def report(results: str = "results", out: str | None = None) -> None:
    results = Path(results)
    offline = [json.loads(p.read_text()) for p in sorted(results.glob("offline/*/*.json"))]
    online = [json.loads(p.read_text()) for p in sorted(results.glob("online/*/*.json"))]
    info = json.loads((results / "machine.json").read_text()) if (results / "machine.json").exists() else {}
    lines = [
        "<!-- written by benchmark/external.py report; do not edit -->",
        "",
        "# Benchmarks",
        "",
        "POMDPSolvers.jl against other POMDP solvers on classic problems: APPL's SARSOP, ZMDP's HSVI2 and",
        "NativeSARSOP.jl offline; the DESPOT authors' C++ DESPOT and POMCP, BasicPOMCP.jl and ARDESPOT.jl",
        "online. The scripts, their settings and how to rerun everything are in",
        "[`benchmark/`](https://github.com/jbrea/POMDPSolvers.jl/tree/main/benchmark).",
        "",
        "Reading the tables:",
        "",
        "- An offline solver's bounds hold for the optimal value at the start belief: the higher the lower",
        "  bound and the lower the upper bound, the better. The lower bound is what the final policy is",
        "  guaranteed to achieve.",
        "- Returns are means over random episodes; differences within two or three standard errors are noise.",
        "  All offline policies are simulated with the same episodes (the same seed), so two policies that act",
        "  alike on them get identical returns.",
        '- NativeSARSOP stops each of its initial bounds after 1 s by default; "full initial bounds" runs them',
        "  to convergence.",
        "- POMDPSolvers.jl's DESPOT gets the alpha vectors of a 10 s SARSOP solve as its lower bound, computed",
        "  once before the episodes; the DESPOT authors' code uses its MAJORITY default policy and the MDP upper",
        "  bound, ARDESPOT.jl a random default policy and a constant upper bound.",
        "- The POMCPs estimate leaves with random rollouts. On Tiger a random rollout that opens a door loses",
        "  heavily, so they keep listening (POMDPSolvers.jl's POMCP at 0.1 s per step listens in every step of",
        "  every episode) or open doors at random (the C++ POMCP).",
        "",
    ]
    budgets = sorted({r["budget"] for r in offline}) or [0]
    solvers = list(dict.fromkeys(r["solver"] for r in offline))
    lines += [
        "## Offline solvers",
        "",
        "Bounds on the optimal value at the start belief after each time budget (one CPU core, a fresh run",
        "per budget; higher lower bounds and lower upper bounds are better), and the mean discounted return of",
        f"the policy after {budgets[-1]:g} s over {EVAL_EPISODES} simulated episodes ± standard error, every",
        "policy simulated by the same code.",
        "",
    ]
    for name in FILES:
        rows = [r for r in offline if r["problem"] == name]
        if not rows:
            continue
        lines += [
            f"### {TITLES[name]}",
            "",
            "| solver | " + " | ".join(f"{b:g} s" for b in budgets) + f" | return ({budgets[-1]:g} s policy) |",
            "|---" * (len(budgets) + 2) + "|",
        ]
        for s in solvers:
            by = {r["budget"]: r for r in rows if r["solver"] == s}
            if not by:
                continue
            cells = [f"[{by[b]['lower']:.4g}, {by[b]['upper']:.4g}]" if b in by else "–" for b in budgets]
            last = by.get(budgets[-1], {})
            ret = f"{last['mean']:.3f} ± {last['se']:.3f}" if "mean" in last else "–"
            lines.append(f"| {s} | " + " | ".join(cells) + f" | {ret} |")
        lines.append("")
    if online:
        per_step = sorted({r["seconds_per_step"] for r in online})
        planners = list(dict.fromkeys(r["planner"] for r in online))
        lines += [
            "## Online planners",
            "",
            "Mean discounted return ± standard error with a time budget per step, over episodes of",
            "min(horizon, 90) steps from the start belief (one CPU core each).",
            "",
        ]
        for name in FILES:
            rows = [r for r in online if r["problem"] == name]
            if not rows:
                continue
            lines += [
                f"### {TITLES[name]}",
                "",
                "| planner | " + " | ".join(f"{t:g} s/step" for t in per_step) + " |",
                "|---" * (len(per_step) + 1) + "|",
            ]
            for pl in planners:
                by = {r["seconds_per_step"]: r for r in rows if r["planner"] == pl}
                if not by:
                    continue
                cells = [
                    f"{by[t]['mean']:.3f} ± {by[t]['se']:.3f} ({by[t]['episodes']})" if t in by else "–"
                    for t in per_step
                ]
                lines.append(f"| {pl} | " + " | ".join(cells) + " |")
            lines.append("")
    if info:
        lines += ["## Setup", ""] + [f"- {k}: {v}" for k, v in info.items()] + [""]
    text = "\n".join(lines)
    if out:
        Path(out).write_text(text)
    print(text)


def machine(results: str = "results") -> None:
    """Record the machine and the versions of the run in results/machine.json."""

    def git(path):
        try:
            return subprocess.run(
                ["git", "-C", str(path), "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True
            ).stdout.strip()
        except OSError:
            return ""

    cpu = ""
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "",
        )
    info = {
        "CPU": cpu or platform.processor(),
        "OS": platform.platform(),
        "POMDPSolvers.jl": git(HERE.parent),
        "APPL (sarsop)": git(EXTERNAL / "sarsop"),
        "ZMDP": git(EXTERNAL / "zmdp"),
        "DESPOT": git(EXTERNAL / "despot"),
        "date": time.strftime("%Y-%m-%d"),
    }
    Path(results).mkdir(parents=True, exist_ok=True)
    (Path(results) / "machine.json").write_text(json.dumps(info, indent=1))
    print(info)


def _number(x: str) -> bool:
    try:
        float(x)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prepare":
        prepare()
    elif cmd in ("appl", "zmdp"):
        (appl if cmd == "appl" else zmdp)(args[0], float(args[1]), args[2])
    elif cmd in ("cpp_despot", "cpp_pomcp"):
        cpp_online(cmd, args[0], float(args[1]), int(args[2]), args[3])
    elif cmd == "evaluate":
        evaluate(*args)
    elif cmd == "report":
        report(*args)
    elif cmd == "machine":
        machine(*args)
    else:
        raise SystemExit(__doc__)
