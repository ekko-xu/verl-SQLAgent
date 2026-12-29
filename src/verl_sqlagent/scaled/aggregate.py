"""Rebuild the same four panels and add the isolated Scaled-v2 records by question."""

import os
from datetime import datetime, timezone

from verl_sqlagent.eval.blocks import verified_file
from verl_sqlagent.eval.final_inputs import ARMS, runs
from verl_sqlagent.eval.final_metrics import behavior, sampling
from verl_sqlagent.eval.final_report import confirm, reproduced
from verl_sqlagent.eval.pairing import compare, evidence
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.metrics import rows
from verl_sqlagent.scaled.audit import evaluate
from verl_sqlagent.scaled.evaluate import check_greedy, collect
from verl_sqlagent.scaled.plan import MAIN, PROOF, choose, evaluation_window, host_check, seal


def verify_shared(main, new):
    """Every pre-existing point and interval must survive adding the fifth column."""
    reproduced(new["greedy"], {"panels": main["greedy"]})
    for split, t in main["behavior"].items():
        for a in ARMS:
            if t["arms"][a] != new["behavior"][split]["arms"][a]:
                raise ValueError("main recovery counts changed")
    pairs = [(main["behavior"][k], new["behavior"][k]) for k in main["behavior"]]
    for k in ("sampling", "audit"):
        if new[k]:
            pairs.append((main[k], new[k]))
    for old, fresh in pairs:
        for m, cells in old["metrics"].items():
            for k, val in cells["intervals"].items():
                if fresh["metrics"][m]["intervals"][k] != val:
                    raise ValueError("original interval changed: " + m + " / " + k)


def summarize(train, greedy, k8=None, *, audit_only=False):
    host_check()
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("report requires hidden devices")
    proof = read(PROOF)
    if seal(proof["m5"]["snapshot"]) != proof["m5"]:
        raise ValueError("M5 snapshot changed")
    confirm(MAIN)
    main = read(MAIN / "statistics.json")
    if proof["decision"] != choose(main):
        raise ValueError("algorithm selection changed")
    on_time = check_greedy(greedy, train)
    if not audit_only and on_time != (k8 is not None):
        raise ValueError("sampling eligibility mismatch")
    folders = [
        verified_file(main["receipts"][k]["complete.json"]).parent for k in ("base", "2", "3")
    ]
    meta, primary, draws, _ = runs(*folders)
    if main["inputs"] != meta["inputs"] or main["receipts"] != meta["receipts"]:
        raise ValueError("frozen inputs changed")
    extra, receipts = collect(train, greedy)
    audit = (
        evaluate(main, primary["test_bird"], extra["test_bird"], receipts[0]) if on_time else None
    )
    if audit_only:
        return audit
    for split, group in primary.items():
        group["v2"] = extra[split]
    sampled = None
    if k8 is not None:
        more, proofs = collect(train, k8, greedy=greedy)
        receipts.extend(proofs)
        draws["v2"] = more["test_bird"]
        sampled = sampling(draws, primary["test_bird"])
    history = rows(train / "training.jsonl")
    keys = (
        "step",
        "effective",
        "active_groups",
        "zero_var_group_ratio",
        "mixed_ex_group_ratio",
        "valid_tokens",
        "observation_tokens",
        "gradient_obs_max",
        "delta",
        "entropy",
        "wall_s",
        "train_ex",
        "grad_norm",
        "kl",
        "format",
        "mean_turns",
        "allocated_gib",
        "reserved_gib",
        "sequences",
    )
    series = [
        {k: q[k] for k in keys} | {"val_ex": q.get("validation", {}).get("ex")} for q in history
    ]
    training = read(train / "summary.json")
    if training["steps"] != len(series) or any(q["gradient_obs_max"] != 0 for q in series):
        raise ValueError("history and verification disagree")
    fields = (
        "training.jsonl",
        "summary.json",
        "config.yaml",
        "selected.json",
        "replay.json",
        "health.json",
        "feedback.json",
    )
    data = {
        "kind": "scaled_v2",
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017
        "git": rt.git(),
        "hardware": main["hardware"],
        "manifest": main["manifest"],
        "main": [evidence(MAIN / p) for p in ("statistics.json", "report.md", "SHA256SUMS")],
        "bootstrap": main["bootstrap"],
        "invariant_code": main["invariant_code"],
        "cpu": proof,
        "training": training,
        "main_training": {a: v["summary"] for a, v in main["m3"]["arms"].items()},
        "main_health": {a: v["health"] for a, v in main["m3"]["arms"].items()},
        "series": series,
        "health": read(train / "health.json"),
        "feedback": read(train / "feedback.json"),
        "evidence": [evidence(train / f) for f in fields] + [evidence(PROOF)],
        "inputs": main["inputs"] + receipts,
        "greedy": {k: compare(panel, k) for k, panel in primary.items()},
        "behavior": {k: behavior(panel) for k, panel in primary.items()},
        "sampling": sampled,
        "audit": audit,
        "eligibility": evaluation_window(read(greedy / "hardware.json")["end_time"]),
    }
    if k8 is not None:
        data["eligibility"]["k8_completed_utc_epoch"] = read(k8 / "hardware.json")["end_time"]
    signal_path = train / "signal_replay.json"
    if signal_path.exists():
        signal = read(signal_path)
        if not (
            signal["history"] == training["history_sha256"] == rt.sha(train / "training.jsonl")
            and signal["training_commit"] == training["commit"]
            and signal["source_arm"] == training["arm"]
            and signal["counts"]["trajectories"] == training["num_sequences"]
            and signal["counts"]["groups"] == training["groups"]
            and signal["max_abs_gradient_observations"] == 0
            and max(signal["checks"].values()) < 1e-6
        ):
            raise ValueError("inconsistent training signal replay")
        data["signal_replay"] = signal
        data["evidence"].append(evidence(signal_path))
        if training["arm"] == "3":
            from verl_sqlagent.rl.matched import credit_receipt

            data["credit"] = credit_receipt(history, signal)
    verify_shared(main, data)
    return data
