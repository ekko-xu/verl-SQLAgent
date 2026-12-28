"""Revalidate complete Day-0 and Day-1 measurements before any post-M1 job."""

import json
import math
from pathlib import Path

import numpy as np

from verl_sqlagent.data.frozen_copy import EXPORTS, inventory
from verl_sqlagent.m1.day1_data import MANIFEST, PROCESSED
from verl_sqlagent.m1.day1_metrics import confidence, gate_checks, goal_decision, pair_records
from verl_sqlagent.m1.runtime import OUT, ROOT, sha


def read(path):
    return json.loads(path.read_bytes())


def design(smoke):
    steps = smoke["steps"]
    seconds = [s["wall_s"] for s in steps]
    if not (
        smoke["pass"]
        and set(smoke["checks"])
        == {"two_steps_oom_free", "adapter", "observation_mask", "zero_gradient", "logp"}
        and all(smoke["checks"].values())
        and smoke["effective_steps"] == len(steps) == 2
        and [s["step"] for s in steps] == [1, 2]
        and all(s["lora_changed"] and s["sequences"] == 32 for s in steps)
        and all(math.isfinite(x) and x > 0 for x in seconds)
        and 0 <= smoke["mean_abs_logp_delta"] < 0.015
        and smoke["masked_tokens"] > 0
        and smoke["max_masked_gradient"] == 0 < smoke["max_assistant_gradient"]
    ):
        raise ValueError("Day-0 gate incomplete")
    mean = sum(seconds) / 2
    return {
        "day0_mean_seconds": mean,
        "updates": 80 if mean > 120 else 120,
        "prompts_per_step": 2 if mean > 240 else 4,
        "G": 8,
        "seed": 42,
        "val_and_save_every": 20,
        "select": "highest val-200 greedy EX, earliest tie",
        "primary": "greedy",
        "sampling": {"temperature": 0.8, "top_p": 0.95},
    }


def check_run(stage, directory):
    d = Path(directory).resolve(strict=True)
    if d.parent != OUT / stage:
        raise ValueError(f"unexpected {stage} directory")
    result = read(d / "summary.json")
    start, hardware = read(d / "start.json"), read(d / "hardware.json")
    if not (
        result["start"] == start
        and start["host"] == "single-device"
        and start["devices"] == [0]
        and start["world_size"] == 1
        and start["model_inventory"] == sha(OUT / "qwen.sha256")
        and hardware["completed"]
        and "monitor_error" not in hardware
    ):
        raise ValueError("incomplete or inconsistent accelerator record")
    return d, result, hardware


def evidence_matches(row, question):
    multi = bool(row["draw"])
    expected = {
        "seed": 42 + row["index"] * 9 + row["draw"],
        "temperature": 0.8 if multi else 0.0,
        "top_p": 0.95 if multi else 1.0,
    }
    pos = 0
    for span in row["spans"]:
        end, mask = span["end"], span["mask"]
        if not (
            span["start"] == pos < end <= len(row["ids"])
            and mask in (0, 1)
            and row["mask"][pos:end] == [mask] * (end - pos)
        ):
            return False
        pos = end
    return (
        question["executable"]
        and row["ex"] == (row["result_hash"] == question["gold_hash"])
        and row["sampling"] == expected
        and len(row["ids"]) == len(row["mask"]) == pos
        and 0 < pos <= 3072
        and 0 < len(row["events"]) <= (5 if multi else 1)
        and len(row["trace"]) == row["tool_call_count"] <= (4 if multi else 0)
        and sum(row["mask"]) == sum(item["new_tokens"] for item in row["events"])
    )


def audit(day0, day1):
    meta, exports = inventory(PROCESSED, ROOT / "configs/tools_sqlite.yaml")
    d0, smoke, hw0 = check_run("day0", day0)
    cfg = design(smoke)
    if smoke["start"]["manifest"] != MANIFEST:
        raise ValueError("Day-0 manifest changed")
    files = {p.name: sha(p) for p in d0.iterdir() if p.is_file() and p.name != "summary.json"}
    if smoke["sha256"] != files:
        raise ValueError("Day-0 raw files changed")
    d1, val, hw1 = check_run("day1", day1)
    start = val["start"]
    protocol = start["protocol"]
    subset = meta["val_subset"]
    if not (
        protocol["manifest"] == MANIFEST
        and protocol["val200"] == exports["files"]["val-200"]["sha256"]
        and protocol["tools"] == exports["tools_sha256"]
        and protocol["frozen"]
        and protocol["G"] == val["G"] == 8
        and protocol["temperature"] == 0.8
        and protocol["top_p"] == 0.95
        and protocol["seed"] == 42
        and start["day0_sha256"] == sha(d0 / "summary.json")
        and start["wall_time"] >= hw0["end_time"]
        and val["hardware"] == hw1
        and val["n"] == 200
        and val["training_steps"] == 0
        and val["sha256"] == sha(d1 / "samples.jsonl")
        and sha(PROCESSED / subset["gold"]["path"]) == subset["gold"]["sha256"]
        and sha(PROCESSED / "val-200.parquet") == protocol["val200"]
    ):
        raise ValueError("Day-1 protocol, raw sample or input changed")
    with (PROCESSED / subset["gold"]["path"]).open() as f:
        questions = [json.loads(line) for line in f]
    with (d1 / "samples.jsonl").open() as f:
        raw = [json.loads(s) for s in f]
    pairs = pair_records(raw)
    if len(pairs) != len(questions) or len(questions) != 200:
        raise ValueError("expected the full validation split")
    for row in raw:
        q = questions[row["index"]]
        if not (
            0 <= row["index"] < 200
            and q["split"] == "val"
            and (q["question_id"], q["db_id"]) == (row["question_id"], row["db_id"])
            and row["score"] == (row["ex"] if row["format_ok"] else -0.2)
            and (row["format_ok"] or not row["ex"])
            and evidence_matches(row, q)
        ):
            raise ValueError("validation assignment or reward changed")
    measured = confidence(pairs)
    for key, table in measured.items():
        for field in ("estimate", "ci95"):
            if not np.allclose(table[field], val["estimates"][key][field], rtol=0, atol=1e-12):
                raise ValueError("metric does not reproduce")
    checks = gate_checks({k: v["estimate"] for k, v in measured.items()})
    recomputed = {
        "base_correct": sum(q["base"] for q in pairs),
        "multi_correct": sum(r["ex"] for r in raw if r["draw"]),
        "any_correct": sum(q["pass8"] for q in pairs),
        "mixed": sum(q["mixed"] for q in pairs),
        "compliant": sum(r["compliant"] for r in raw if r["draw"]),
    }
    if checks != val["checks"] or any(val["counts"][k] != v for k, v in recomputed.items()):
        raise ValueError("incorrect gate quantities")
    action = goal_decision(val["counts"])
    if action != val["goal_decision"] or all(checks.values()) != val["pass"]:
        raise ValueError("incorrect gate decision")
    return {
        "manifest": MANIFEST,
        "exports": EXPORTS,
        "model_inventory": start["model_inventory"],
        "day0": d0.name,
        "day1": d1.name,
        "summary_sha256": [sha(d / "summary.json") for d in (d0, d1)],
        "day1_original": checks,
        "decision": action,
        "design": cfg if not action["hard_stop"] else None,
    }


def approved():
    frozen = read(OUT / "gates.json")
    current = audit(OUT / "day0" / frozen["day0"], OUT / "day1" / frozen["day1"])
    if current != frozen or current["decision"]["hard_stop"]:
        raise ValueError("M1 hard stop or changed evidence")
    return current
