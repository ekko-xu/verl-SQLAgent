"""Validate sealed, completed runs before aggregating any four-arm results."""

import hashlib
import json
import subprocess
from pathlib import Path

from verl_sqlagent.eval.blocks import BLOCKS, invariant_digest, sealed
from verl_sqlagent.eval.pairing import evidence, fetch_panel
from verl_sqlagent.eval.panels import BASE, PANELS
from verl_sqlagent.eval.schedule import batches, declared, name
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST, PROCESSED
from verl_sqlagent.m1.gates import approved, read
from verl_sqlagent.rl.metrics import rows

ARMS = ("0a", "0b", "2", "3")
OUT = rt.ROOT / "artifacts/final"


def assert_sources(sets, expected):
    needed = {(a, k, False) for a in ARMS for k in PANELS}
    needed.update((a, "test_bird", True) for a in ARMS)
    if set(sets) != needed:
        raise ValueError("missing or extra primary/sampled panel")
    for key in needed:
        if sets[key]["n"] != (2400 if key[2] else expected[key[1]][1]):
            raise ValueError("wrong panel denominator")


def runs(base, arm2, arm3):
    training, previous, adapters, seal, code = sealed()
    gates = approved()
    sources = {}
    evidence_dirs = {}
    generation = {}
    arms = training["arms"]
    last_train = max(read(rt.ROOT / m["root"] / "hardware.json")["end_time"] for m in arms.values())
    m4 = {"base": base, "2": arm2, "3": arm3}
    selected = {
        "original": Path(previous["baseline"]["path"]),
        "rl2": Path(previous["eval_dir"]),
        **m4,
    }
    for part, out in selected.items():
        out = out.resolve(strict=True)
        start = read(out / "start.json")
        complete = read(out / "complete.json")
        protocol = start["protocol"]
        plan = declared(protocol)
        if part in m4:
            if (
                plan != batches(*BLOCKS[part])
                or protocol.get("training_seal") != seal
                or start["wall_time"] <= last_train
            ):
                raise ValueError("test block does not follow the frozen training seal")
        if not (
            start["model_inventory"] == gates["model_inventory"]
            and start["devices"] == [0]
            and start["world_size"] == 1
            and start["host"] == "single-device"
            and protocol["concurrency"] == 64
            and start["gates"]["manifest"] == MANIFEST
            and protocol["sampling"] == ("temp0.8/top_p0.95" if protocol["k8"] else "greedy")
            and invariant_digest(start["commit"]) == code
            and sorted(r["file"] for r in complete["runs"]) == sorted(map(name, plan))
        ):
            raise ValueError("wrong model, code, hardware, concurrency or files")
        evidence_dirs[part] = {
            s: evidence(out / s)
            for s in ("start.json", "complete.json", "hardware.json", "gpu.jsonl")
        }
        for t in plan:
            if t in generation:
                raise ValueError("duplicate frozen output")
            a, split, k8 = t
            adapter = arms[a]["adapter"]["sha256"] if a in adapters else None
            generation[t], sources[t] = fetch_panel(out, a, split, k8=k8, adapter=adapter)
            print("paired", name(t), len(generation[t]), flush=True)
    from verl_sqlagent.data.frozen_copy import EXPECTED

    assert_sources(sources, EXPECTED)
    for item in previous["inputs"]:
        if item not in sources.values():
            raise ValueError("input to M2 comparison changed")
    greedy = {k: {a: generation[a, k, False] for a in ARMS} for k in PANELS}
    draws = {a: generation[a, "test_bird", True] for a in ARMS}
    gate_data = {}
    for tag in ("day0", "day1"):
        path = rt.OUT / tag / gates[tag] / "summary.json"
        gate_data[tag] = {"source": evidence(path), "values": read(path)}
    curves = {}
    columns = [
        "step",
        "effective",
        "valid_tokens",
        "observation_tokens",
        "delta",
        "train_ex",
        "zero_var_group_ratio",
        "mixed_ex_group_ratio",
        "mean_turns",
        "format",
        "entropy",
        "grad_norm",
        "kl",
        "wall_s",
        "allocated_gib",
        "reserved_gib",
        "gradient_obs_max",
    ]
    for a, model in arms.items():
        path = rt.ROOT / model["root"]
        records = rows(path / "training.jsonl")
        curves[a] = [{k: s[k] for k in columns} for s in records]
        telemetry = rows(path / "gpu.jsonl")
        for point, step in zip(curves[a], records, strict=True):
            end = step["completed_at"] - step["timing"].get("testing", 0)
            start = end - step["wall_s"]
            values = [g[1]["0"] for g in telemetry if start <= g[0] <= end]
            point["window_peak_mib"] = max(values, default=None)
    meta = {
        "kind": "frozen_test",
        "git": rt.git(),
        "manifest": MANIFEST,
        "model_inventory": gates["model_inventory"],
        "hardware": "1 accelerator (64 GiB)",
        "bootstrap": {
            "unit": "db_id",
            "draws": 20000,
            "seed": 42,
            "confidence": 0.95,
            "pair": ["db_id", "question_id"],
            "method": "percentile, pooled over sampled questions",
        },
        "design": gates["design"],
        "m1": gate_data,
        "m3": training,
        "series": curves,
        "inputs": [sources[k] for k in sorted(sources)],
        "receipts": evidence_dirs,
        "invariant_code": code,
        "evidence": [
            evidence(p)
            for p in (
                rt.OUT / "evidence.sha256",
                rt.OUT / "gates.json",
                rt.OUT / "qwen.sha256",
                rt.ROOT / "artifacts/m2/recheck.json",
                rt.ROOT / "artifacts/m3/statistics.json",
                PROCESSED / "splits_manifest.json",
                PROCESSED / "exports.json",
                BASE / "index.json",
            )
        ],
    }
    return meta, greedy, draws, previous


def fingerprint(items):
    data = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_worktree():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=rt.ROOT):
        raise RuntimeError("commit project changes first")
