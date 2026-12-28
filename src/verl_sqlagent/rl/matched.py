"""Seal both RL arms after independent CPU replay and val-only adapter selection."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from verl_sqlagent.eval.pairing import evidence, paired_columns
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.feedback import audit_feedback
from verl_sqlagent.rl.health import health
from verl_sqlagent.rl.inputs import PIN
from verl_sqlagent.rl.metrics import rows, selected, validation
from verl_sqlagent.rl.pair_checks import compare_runs, inputs
from verl_sqlagent.rl.replay import replay


def val_scores(items):
    result = {}
    for row in items:
        split, db, qid, _ = json.loads(row["sql_key"])
        key = (db, qid)
        if split != "val" or key in result or row["ex"] not in (0, 1):
            raise ValueError("invalid held-out validation records")
        result[key] = int(row["ex"])
    return result


def credit_receipt(history, signal):
    """Reconcile actual queue counts with CPU replay of decoded observations."""
    totals = Counter()
    worst = 0.0
    for step in history:
        p = step["credit_proof"]
        if not 0 <= p["max_advantage_error"] < 1.0e-6:
            raise ValueError("actual advantages differ from replay")
        worst = max(worst, p["max_advantage_error"])
        totals.update({k: v for k, v in p.items() if k != "max_advantage_error"})
    codes = Counter(signal["signals"])
    valid = {k[7:]: v for k, v in totals.items() if k.startswith("signal_")}
    if not (
        valid == {k: v for k, v in codes.items() if k != "-0.01"}
        and sum(valid.values()) == totals["explorations"]
        and totals["void_turns"] == signal["counts"]["void"]
        and totals["explorations"] + codes["-0.01"] == signal["counts"]["observations"]
    ):
        raise ValueError("actual step signals disagree with recorded tools")
    return {
        "max_token_error": worst,
        "void_turns": totals["void_turns"],
        "explorations": totals["explorations"],
        "codes": valid,
    }


def check_arm(directory, arm, contract):
    start = read(directory / "start.json")
    summary = read(directory / "summary.json")
    verified = read(directory / "replay.json")
    signal = read(directory / "signal_replay.json")
    chosen = read(directory / "selected.json")
    history = rows(directory / "training.jsonl")
    hardware = health(directory)
    recalc = replay(directory, contract)
    feedback = audit_feedback(directory, arm, len(history))
    if any(verified[k] != v for k, v in recalc.items()):
        raise ValueError("raw traces changed since replay")
    if not (
        start["arm"] == summary["arm"] == chosen["arm"] == signal["source_arm"] == arm
        and start["commit"] == summary["commit"] == signal["training_commit"]
        and start["protocol_sha256"] == rt.sha(PIN)
        and summary["history_sha256"] == signal["history"] == rt.sha(directory / "training.jsonl")
        and summary["effective_steps"] == verified["effective_steps"] == len(history) == 80
        and summary["complete"]
        and not hardware["no_weight_update"]
        and verified["decode_mismatch"] == summary["mask_mismatch"] == feedback["legacy_flags"]
        and feedback["unexplained"] == 0
        and feedback["counts"]["trajectories"] == verified["trajectories"]
        and feedback["counts"]["feedback"] == verified["observations"]
        and feedback["counts"]["masked_tokens"] == verified["observation_tokens"]
        and verified["max_gradient_on_observations"]
        == signal["max_abs_gradient_observations"]
        == summary["max_masked_gradient"]
        == 0.0
        and abs(summary["mean_abs_logp_delta"] - verified["mean_abs_logp_delta"]) < 1.0e-10
        and verified["trajectories"] == signal["counts"]["trajectories"] == 1280
        and verified["observations"] == signal["counts"]["observations"]
        and verified["groups"] == signal["counts"]["groups"] == 160
        and max(signal["checks"].values()) < 1.0e-6
        and hardware["groups_with_reward_spread"] == summary["active_groups"]
        and hardware["all"]["peak_mib"] == summary["peak_mib"]
    ):
        raise ValueError("inconsistent training receipts")
    checks = [
        validation(directory, x["step"], contract, x["validation"]["ex"])
        for x in history
        if x["step"] % 20 == 0
    ]
    best = selected(checks)
    adapter = directory / "adapters" / f"step_{best['step']:03d}"
    weights = adapter / "adapter_model.safetensors"
    config = adapter / "adapter_config.json"
    if not (
        checks == chosen["validation"] == summary["validation"]
        and best["step"] == summary["best_step"] == chosen["step"]
        and best["ex"] == summary["best_val_ex"] == chosen["val_ex"]
        and adapter == Path(chosen["path"]).resolve(strict=True)
        and summary["adapter"] == chosen["sha256"] == rt.sha(weights)
        and chosen["config_sha256"] == rt.sha(config)
    ):
        raise ValueError("selection or adapter changed")
    keep = [
        "start.json",
        "hardware.json",
        "summary.json",
        "replay.json",
        "signal_replay.json",
        "selected.json",
        "training.jsonl",
        "config.yaml",
        "gpu.jsonl",
        "actor-0.jsonl",
    ]
    return {
        "root": str(directory.relative_to(rt.ROOT)),
        "summary": summary,
        "feedback": feedback,
        "health": hardware,
        "replay": verified,
        "signal": signal,
        "credit": credit_receipt(history, signal) if arm == "3" else None,
        "adapter": evidence(weights),
        "config": evidence(config),
        "evidence": [evidence(directory / file) for file in keep],
    }


def freeze(first, second):
    first, second = (Path(r).resolve(strict=True) for r in (first, second))
    if second.parent != rt.ROOT / "artifacts/m3/arm3":
        raise ValueError("Arm 3 training directory required")
    start = read(second / "start.json")
    required = inputs(first, start["baseline"])
    paired = compare_runs(first, second)
    if any(start[k] != v for k, v in required.items()) or (
        read(second / "paired_settings.json") != json.loads(json.dumps(paired["controls"]))
    ):
        raise ValueError("matched settings or prerequisites changed")
    contract = read(PIN)
    dirs = {"2": first, "3": second}
    arms = {a: check_arm(d, a, contract) for a, d in dirs.items()}
    val = {}
    for step in (20, 40, 60, 80):
        scores = {a: val_scores(rows(d / "validation" / f"{step}.jsonl")) for a, d in dirs.items()}
        val[str(step)] = paired_columns(scores)
    return {
        "git": rt.git(),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017
        "manifest": MANIFEST,
        "protocol": evidence(PIN),
        "m2": evidence(rt.ROOT / "artifacts/m2/statistics.json"),
        "gates": evidence(rt.OUT / "gates.json"),
        "matched": paired,
        "arms": arms,
        "validation_only": val,
        "selection": "val-200, greedy EX, earliest tie",
        "unavailable": {"1": "No DeepSeek key available for training", "4": "Requires Arm 1"},
    }
