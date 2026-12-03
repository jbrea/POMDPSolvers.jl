"""Cassandra's ``.pomdp`` format (read and write), APPL's ``.policy`` and ZMDP's policy files.

The reader covers the constructs of the classic benchmark files (pomdp.org, the APPL
examples): states, actions and observations by count or by name, ``*`` wildcards, single
entries (``T: a : s : s' p``, ``O: a : s' : o p``, ``R: a : s : s' : o v``), row and matrix
forms, ``identity`` and ``uniform``, and ``start:`` as a vector, ``uniform`` or absent.  Later
lines override earlier ones, as the format specifies.  Transitions and observations are kept as
per-row dictionaries, so a 12,545-state RockSample never becomes a dense array.  Rewards become
the expected ``R(s, a)``.

The model comes back as padded lists (the layout of POMDPSolvers.jl's ``from_lists`` and of
``pomdp_solvers``' ``sparse_model``), as a dict of arrays that ``np.savez`` writes as is.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def _tokens(text: str) -> list[str]:
    lines = [line.split("#", 1)[0] for line in text.splitlines()]
    # A colon is its own token, so "T:listen" and "T: listen" read alike.
    return " ".join(lines).replace(":", " : ").split()


def read_pomdp(path: str | Path) -> dict[str, np.ndarray]:
    """Read a ``.pomdp`` file: padded lists ``succ``, ``succ_p`` (A, S, W), ``obs``, ``obs_p`` (A, S, Wo), 0-based,
    ``reward`` (S, A), ``discount``, ``num_observations`` and the start belief ``start``."""
    tokens = _tokens(Path(path).read_text())
    pos = 0
    header: dict[str, list[str]] = {}
    discount, start = 0.95, None

    def peek(offset: int = 0) -> str | None:
        return tokens[pos + offset] if pos + offset < len(tokens) else None

    keywords = {"discount", "values", "states", "actions", "observations", "start", "T", "O", "R"}
    # ── preamble ──
    while peek() is not None and peek() not in ("T", "O", "R"):
        key = tokens[pos]
        if key == "start" and peek(1) == ":":
            pos += 2
            values = []
            while peek() is not None and peek() not in keywords:
                values.append(tokens[pos])
                pos += 1
            start = values
            continue
        if peek(1) != ":":
            raise ValueError(f"unexpected token {key!r}")
        pos += 2
        values = []
        while peek() is not None and peek() not in keywords and peek(1) != ":":
            values.append(tokens[pos])
            pos += 1
        if key == "discount":
            discount = float(values[0])
        else:
            header[key] = values

    names = {}
    for key in ("states", "actions", "observations"):
        values = header[key]
        names[key] = [str(i) for i in range(int(values[0]))] if len(values) == 1 and values[0].isdigit() else values
    S, A, O = (len(names[k]) for k in ("states", "actions", "observations"))
    index = {k: {name: i for i, name in enumerate(v)} for k, v in names.items()}

    def expand(token: str, kind: str) -> list[int]:
        if token == "*":
            return list(range({"states": S, "actions": A, "observations": O}[kind]))
        return [index[kind][token]] if token in index[kind] else [int(token)]

    T = [[{} for _ in range(S)] for _ in range(A)]  # T[a][s][s'] = p
    Z = [[{} for _ in range(S)] for _ in range(A)]  # Z[a][s'][o] = p
    rewards: list[tuple[list[int], list[int], str, str, float]] = []

    def numbers(count: int) -> list[float]:
        nonlocal pos
        out = [float(x) for x in tokens[pos : pos + count]]
        pos += count
        return out

    def assign(table, a_list, row_list, col_list, values) -> None:
        for a in a_list:
            for r in row_list:
                row = table[a][r]
                for c, v in zip(col_list, values, strict=False):
                    if v == 0.0:
                        row.pop(c, None)
                    else:
                        row[c] = v

    # ── body ──
    while peek() is not None:
        kind = tokens[pos]
        if kind not in ("T", "O", "R") or peek(1) != ":":
            raise ValueError(f"unexpected token {kind!r} at {pos}")
        pos += 2
        fields = [tokens[pos]]
        pos += 1
        while peek() == ":":
            fields.append(tokens[pos + 1])
            pos += 2
        if kind == "R":
            a_list = expand(fields[0], "actions")
            s_list = expand(fields[1], "states") if len(fields) > 1 else list(range(S))
            sp = fields[2] if len(fields) > 2 else "*"
            o = fields[3] if len(fields) > 3 else "*"
            if len(fields) < 4:
                raise ValueError("only R entries with all four fields are supported")
            rewards.append((a_list, s_list, sp, o, numbers(1)[0]))
            continue
        table, cols = (T, ("states", S)) if kind == "T" else (Z, ("observations", O))
        a_list = expand(fields[0], "actions")
        if len(fields) == 3:  # single entry
            columns = expand(fields[2], cols[0])
            assign(table, a_list, expand(fields[1], "states"), columns, numbers(1) * len(columns))
        elif len(fields) == 2:  # one row
            rows = expand(fields[1], "states")
            if peek() == "uniform":
                pos += 1
                values = [1.0 / cols[1]] * cols[1]
            else:
                values = numbers(cols[1])
            assign(table, a_list, rows, list(range(cols[1])), values)
        else:  # whole matrix
            if peek() in ("identity", "uniform"):
                word = tokens[pos]
                pos += 1
                for r in range(S):
                    values = (
                        [1.0 if c == r else 0.0 for c in range(cols[1])]
                        if word == "identity"
                        else [1.0 / cols[1]] * cols[1]
                    )
                    assign(table, a_list, [r], list(range(cols[1])), values)
            else:
                for r in range(S):
                    assign(table, a_list, [r], list(range(cols[1])), numbers(cols[1]))

    # ── expected rewards ──
    R = np.zeros((S, A))
    specific = {}
    for a_list, s_list, sp, o, v in rewards:
        for a in a_list:
            for s in s_list:
                if sp == "*" and o == "*":
                    specific[(a, s)] = [("*", "*", v)]  # overrides everything before it
                else:
                    specific.setdefault((a, s), []).append((sp, o, v))
    for (a, s), entries in specific.items():
        total = 0.0
        for s2, p in T[a][s].items():
            for o, q in Z[a][s2].items() if any(e[1] != "*" for e in entries) else [("*", 1.0)]:
                value = 0.0
                for e_sp, e_o, v in entries:  # the last matching entry wins
                    if (e_sp == "*" or expand(e_sp, "states")[0] == s2) and (
                        e_o == "*" or o == "*" or expand(e_o, "observations")[0] == o
                    ):
                        value = v
                total += p * q * value
        R[s, a] = total

    if start is None or start == ["uniform"]:
        b0 = np.full(S, 1.0 / S)
    else:
        b0 = np.asarray([float(x) for x in start], dtype=np.float64)
    succ, succ_p = _stack([_padded(T[a]) for a in range(A)])
    obs, obs_p = _stack([_padded(Z[a]) for a in range(A)])
    return {
        "succ": succ.astype(np.int32),
        "succ_p": succ_p,
        "obs": obs.astype(np.int32),
        "obs_p": obs_p,
        "reward": R,
        "discount": np.float64(discount),
        "num_observations": np.int64(O),
        "start": b0 / b0.sum(),
    }


def _padded(rows: list[dict[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    width = max(1, max(len(r) for r in rows))
    index = np.zeros((len(rows), width), dtype=np.int64)
    probs = np.zeros((len(rows), width))
    for i, row in enumerate(rows):
        keys = sorted(row)
        values = np.array([row[k] for k in keys])
        if len(keys):
            index[i, : len(keys)] = keys
            index[i, len(keys) :] = keys[-1]
            probs[i, : len(keys)] = values / values.sum()
    return index, probs


def _stack(parts):
    k = max(i.shape[1] for i, _ in parts)
    index = np.stack([np.pad(i, ((0, 0), (0, k - i.shape[1])), mode="edge") for i, _ in parts])
    probs = np.stack([np.pad(p, ((0, 0), (0, k - p.shape[1]))) for _, p in parts])
    return index, probs


def write_pomdp(path: str | Path, m: dict[str, np.ndarray]) -> None:
    """Write a model read by [`read_pomdp`][] with 12 digits (DESPOT's C++ code wants every
    distribution to sum to 1 almost exactly, which files written to 6 digits miss)."""
    succ, succ_p, obs, obs_p, R = (np.asarray(m[k]) for k in ("succ", "succ_p", "obs", "obs_p", "reward"))
    A, S, _ = succ.shape
    lines = [
        f"discount: {float(m['discount'])}",
        "values: reward",
        f"states: {S}",
        f"actions: {A}",
        f"observations: {int(m['num_observations'])}",
        "start: " + " ".join(f"{x:.12g}" for x in np.asarray(m["start"], np.float64)),
    ]
    for a in range(A):
        for s in range(S):
            for sp, p in zip(succ[a, s], succ_p[a, s], strict=False):
                if p > 0:
                    lines.append(f"T: {a} : {s} : {int(sp)} {p:.12g}")
    for a in range(A):
        for sp in range(S):
            for o, p in zip(obs[a, sp], obs_p[a, sp], strict=False):
                if p > 0:
                    lines.append(f"O: {a} : {sp} : {int(o)} {p:.12g}")
    for s in range(S):
        for a in range(A):
            if R[s, a] != 0:
                lines.append(f"R: {a} : {s} : * : * {R[s, a]:.12g}")
    Path(path).write_text("\n".join(lines) + "\n")


def read_appl_policy(path: str | Path, num_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Alpha vectors ``(K, S)`` and actions from an APPL ``.policy`` file, dense or sparse vectors."""
    text = Path(path).read_text()
    alphas, actions = [], []
    for m in re.finditer(
        r"<(Sparse)?Vector action=\"(\d+)\" obsValue=\"\d+\"[^>]*>(.*?)</(?:Sparse)?Vector>", text, re.DOTALL
    ):
        sparse, action, body = m.groups()
        if sparse:
            v = np.zeros(num_states)
            for i, x in re.findall(r"<Entry>\s*(\d+)\s+(\S+)\s*</Entry>", body):
                v[int(i)] = float(x)
        else:
            v = np.array(body.split(), dtype=np.float64)
        alphas.append(v)
        actions.append(int(action))
    return np.array(alphas), np.array(actions)


def read_zmdp_policy(path: Path, num_states: int) -> tuple[np.ndarray, np.ndarray]:
    """ZMDP's ``MaxPlanesLowerBound`` policy: planes with an action and sparse entries.  A plane
    applies only to beliefs whose support its entries cover, so a missing entry becomes a very
    negative value (the plane loses wherever the belief has mass there)."""
    text = path.read_text()
    alphas, actions = [], []
    if "action =>" in text:
        for block in text.split("{")[2:]:
            if "action =>" not in block:
                continue
            action = int(block.split("action =>")[1].split(",")[0])
            entries = block.split("entries =>")[1].split("[")[1].split("]")[0].replace(",", " ").split()
            v = np.full(num_states, -1e30)
            for i in range(0, len(entries), 2):
                v[int(entries[i])] = float(entries[i + 1])
            alphas.append(v)
            actions.append(action)
    else:
        lines = [line.split() for line in text.splitlines() if line.strip()]
        for i in range(0, len(lines) - 1, 2):
            actions.append(int(lines[i][0]))
            alphas.append(np.array(lines[i + 1], dtype=np.float64))
    return np.array(alphas), np.array(actions)


def _zmdp_bounds(log: str) -> dict:
    """The last ``bounds [lower .. upper]`` of ZMDP's log."""
    found = re.findall(r"bounds \[\s*(\S+)\s*\.\.\s*(\S+)\s*\]", log)
    return {"lower": float(found[-1][0]), "upper": float(found[-1][1])} if found else {}
