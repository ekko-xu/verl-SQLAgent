"""Verify frozen outputs and carry all arms together when resampling whole databases."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

from verl_sqlagent.eval.frozen_run import jobs, profile
from verl_sqlagent.eval.panels import BASE, load
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.m1.day1_metrics import confidence
from verl_sqlagent.m1.gates import read

BIRD_DIFFICULTY = ("simple", "moderate", "challenging")


def key(q):
    return q["db_id"], q["question_id"]


def evidence(path):
    return {"file": str(path.resolve().relative_to(rt.ROOT)), "sha256": rt.sha(path)}


def device_stats(directory):
    hw = read(directory / "hardware.json")
    if not hw["completed"] or "monitor_error" in hw:
        raise ValueError("device evidence incomplete")
    with (directory / "gpu.jsonl").open() as f:
        samples = [json.loads(line) for line in f]
    if hw["samples"] != len(samples) or max(r[1]["0"] for r in samples) != hw["peak_mib"]["0"]:
        raise ValueError("missing device samples")
    use = [r[2] for r in samples if len(r) > 2]
    if use and (len(use) != len(samples) or min(use) < 0 or max(use) > 100):
        raise ValueError("invalid utilization series")
    return {
        "peak_mib": hw["peak_mib"]["0"],
        "wall_s": hw["duration_s"],
        "busy_pct_with_startup": fmean(use) if use else None,
        "sampling_n": len(samples),
    }


def fetch_panel(directory, arm, split, *, k8=False, adapter=None):
    directory = Path(directory).resolve(strict=True)
    completed = read(directory / "complete.json")
    start = read(directory / "start.json")
    protocol = start["protocol"]
    if not (
        directory.is_relative_to(rt.ROOT / "artifacts")
        and rt.sha(directory / "hardware.json") == completed["hardware"]
        and rt.sha(directory / "start.json") == completed["start"]
        and start["gates"]["manifest"] == MANIFEST
        and start["gates"]["model_inventory"] == start["model_inventory"]
        and protocol["panels"] == rt.sha(BASE / "index.json")
        and arm in protocol["arms"]
        and split in protocol["splits"]
        and protocol["k8"] == k8
        and protocol["weights"] == adapter
        and (adapter is None) == (arm in {"0a", "0b"})
    ):
        raise ValueError("run identity, weights or configuration changed")
    file = f"{arm}-{split}-{'k8' if k8 else 'greedy'}.jsonl"
    matching = [r for r in completed["runs"] if r["file"] == file]
    path = directory / file
    if len(matching) != 1 or rt.sha(path) != matching[0]["sha256"]:
        raise ValueError("missing or damaged panel")
    public, refs = load(split)
    wanted = set(jobs(public, k8))
    if matching[0]["rows"] != len(wanted):
        raise ValueError("incomplete panel count")
    group = defaultdict(dict)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            i, d = r["index"], r["draw"]
            if (i, d) not in wanted:
                raise ValueError("unexpected or repeated draw")
            wanted.remove((i, d))
            ref = refs[i]
            if not (
                r["split"] == split
                and r["arm"] == arm
                and key(r) == key(ref)
                and r["difficulty"] == ref["difficulty"]
                and r["sampling"] == profile(i, d)
                and r["executable"] == ref["executable"]
                and r["is_empty_gold"] == ref["is_empty"]
                and r["ex"] == bool(ref["executable"] and r["result_hash"] == ref["gold_hash"])
                and r["score"] == (float(r["ex"]) if r["format_ok"] else -0.2)
                and r["tool_call_count"] == len(r["trace"]) <= (0 if arm == "0a" else 4)
                and 1 <= len(r["events"]) <= (1 if arm == "0a" else 5)
                and sum(r["mask"]) == sum(e["new_tokens"] for e in r["events"])
                and 0 < len(r["mask"]) == len(r["ids"]) <= 3072
            ):
                raise ValueError(f"mismatched result {split} {i} {d}")
            group[key(ref)][d] = {k: v for k, v in r.items() if k not in ("mask", "ids", "spans")}
    if wanted:
        raise ValueError("missing test questions")
    ordered = {qid: [draws[k] for k in sorted(draws)] for qid, draws in group.items()}
    source = {
        **evidence(path),
        "commit": start["commit"],
        "adapter": adapter,
        "wall_s": matching[0]["wall_s"],
        "reused": matching[0]["reused"],
        "n": matching[0]["rows"],
        "device": device_stats(directory),
        "receipt": evidence(directory / "complete.json"),
    }
    return ordered, source


def paired_columns(by_arm):
    """Inputs are maps from (db, question_id) to one bounded numeric outcome."""
    arms = list(by_arm)
    if not arms:
        raise ValueError("no arms")
    ids = set(by_arm[arms[0]])
    if not ids or any(set(by_arm[a]) != ids for a in arms):
        raise ValueError("all arms must cover exactly the same questions")
    rows = []
    for db, qid in sorted(ids, key=lambda k: (k[0], str(k[1]))):
        values = {a: float(by_arm[a][db, qid]) for a in arms}
        if not all(0 <= v <= 1 for v in values.values()):
            raise ValueError("outcomes must be in [0,1]")
        delta = {f"{b}-{a}": values[b] - values[a] for a, b in combinations(arms, 2)}
        rows.append({"db_id": db, "question_id": qid, **values, **delta})
    return {
        "n": len(ids),
        "databases": len({k[0] for k in ids}),
        "intervals": confidence(rows, n_boot=20_000, seed=42),
    }


def compare(panels, split):
    arms = list(panels)
    first = panels[arms[0]]
    if any(set(first) != set(by_q) for by_q in panels.values()):
        raise ValueError("unmatched panels")
    rates = {}
    modes = ["all", "executable", "non_empty"]
    if split == "test_bird":
        modes.extend(BIRD_DIFFICULTY)
    for mode in modes:

        def include(q, mode=mode):
            return (
                mode == "all"
                or (mode == "executable" and q["executable"])
                or (mode == "non_empty" and q["is_empty_gold"] is False)
                or (mode in BIRD_DIFFICULTY and mode == q["difficulty"])
            )

        sub = {k for k, v in first.items() if include(v[0])}
        if any({k for k, v in data.items() if include(v[0])} != sub for data in panels.values()):
            raise ValueError("inconsistent denominator")
        if sub:
            rates[mode] = paired_columns({a: {k: panels[a][k][0]["ex"] for k in sub} for a in arms})
            rates[mode]["correct"] = {a: sum(int(panels[a][k][0]["ex"]) for k in sub) for a in arms}
    return {
        "rates": rates,
        "unexecutable": sum(not v[0]["executable"] for v in first.values()),
        "empty_gold": sum(v[0]["is_empty_gold"] is True for v in first.values()),
        "status": {
            a: dict(Counter(q[0]["status"] for q in by_q.values())) for a, by_q in panels.items()
        },
    }
