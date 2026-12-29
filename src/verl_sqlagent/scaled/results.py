"""Cross-check every completed optimizer update, including a time-bounded prefix."""

from pathlib import Path
from statistics import fmean

from verl_sqlagent.eval.pairing import evidence
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.feedback import audit_feedback
from verl_sqlagent.rl.health import health
from verl_sqlagent.rl.metrics import rows, selected, validation
from verl_sqlagent.rl.replay import replay
from verl_sqlagent.scaled.plan import (
    PROOF,
    SEED,
    STEPS,
    TRAIN,
    TRAIN_END,
    contract_path,
    once,
)


def check_selection(out, series, contract):
    validations = []
    for s in series:
        step = s["step"]
        if step % 20:
            if "validation" in s:
                raise ValueError("off-cycle validation")
            continue
        row = validation(out, step, contract, s["validation"]["ex"])
        if row != read(out / "validation" / f"verified-{step}.json"):
            raise ValueError("val-200 mismatch")
        folder = out / "adapters" / f"step_{step:03d}"
        adapter = read(folder / "export.json")
        if not (
            adapter["keys"] == 504
            and adapter["sha256"] == rt.sha(folder / "adapter_model.safetensors")
            and adapter["config_sha256"] == rt.sha(folder / "adapter_config.json")
            and folder == Path(adapter["path"])
        ):
            raise ValueError("adapter integrity check failed")
        validations.append(row)
    best = selected(validations)
    pick = read(out / "selected.json")
    expected = read(out / "adapters" / f"step_{best['step']:03d}" / "export.json")
    if not (
        sorted(pick["validation"], key=lambda row: row["step"]) == validations
        and pick["arm"] == contract["arm"]
        and pick["step"] == best["step"]
        and pick["val_ex"] == best["ex"]
        and all(pick[k] == v for k, v in expected.items())
    ):
        raise ValueError("checkpoint selection did not follow val-200")
    return pick


def summarize(out):
    if out.resolve(strict=True).parent != TRAIN:
        raise ValueError("outside the isolated training directory")
    proof = read(PROOF)
    start = read(out / "start.json")
    hardware = read(out / "hardware.json")
    bs = start["batch_size"]
    arm = start["arm"]
    records = rows(out / "training.jsonl")
    total = len(records)
    c = read(contract_path(bs))
    last = read(out / f"budget-{total}.json")
    if not (
        hardware["completed"]
        and "monitor_error" not in hardware
        and start["protocol_sha256"]
        == rt.sha(contract_path(bs))
        == proof["config"][str(bs)]["protocol"]
        and start["cpu_receipt"] == rt.sha(PROOF)
        and arm == proof["decision"]["algorithm_arm"] == c["arm"]
        and start["commit"] == proof["commit"]
        and start["project"] == "scaled_v2"
        and start["seed"] == SEED
        and start["model_inventory"] == c["base_inventory"]
        and start["world_size"] == 1
        and start["devices"] == [0]
        and start["host"] == "single-device"
        and 20 <= total <= c["design"]["updates"] == STEPS[bs]
        and last["step"] == total
        and (total == STEPS[bs] or not last["continue"])
        and records[-1]["completed_at"] < TRAIN_END
        and all(s["sequences"] == bs * 8 and s["gradient_obs_max"] == 0 for s in records)
    ):
        raise ValueError("no completed, on-budget training prefix")
    pick = check_selection(out, records, c)
    completed = {**c, "design": {**c["design"], "updates": total}}
    replayed = replay(out, completed)
    feedback = audit_feedback(out, arm, total)
    perf = health(out)
    if not (
        replayed["effective_steps"] == sum(r["effective"] for r in records)
        and replayed["trajectories"] == perf["sequences"] == feedback["counts"]["trajectories"]
        and replayed["decode_mismatch"] == feedback["legacy_flags"]
        and feedback["counts"]["masked_tokens"] == replayed["observation_tokens"]
        and replayed["max_gradient_on_observations"] == feedback["max_observation_gradient"] == 0
        and replayed["groups"] == perf["groups"] == total * bs
        and replayed["active_groups"] == perf["groups_with_reward_spread"]
        and feedback["unexplained"] == 0
    ):
        raise ValueError("replay or telemetry mismatch")
    if arm == "3" and any(s["credit_proof"]["max_advantage_error"] >= 1e-6 for s in records):
        raise ValueError("credit mismatch")
    for name, record in (("replay", replayed), ("feedback", feedback), ("health", perf)):
        once(out / f"{name}.json", record)
    metrics = {
        k: fmean(s[k] for s in records)
        for k in (
            "wall_s",
            "zero_var_group_ratio",
            "mixed_ex_group_ratio",
            "train_ex",
            "mean_turns",
            "format",
            "entropy",
            "grad_norm",
            "kl",
        )
    }
    stats = {
        "arm": arm,
        "version": "scaled_v2",
        "commit": start["commit"],
        "steps": total,
        "planned_steps": STEPS[bs],
        "seed": SEED,
        "batch": bs,
        "G": 8,
        "complete": True,
        "reached_target": total == STEPS[bs],
        "reason": "target" if total == STEPS[bs] else "training cutoff",
        "effective_steps": replayed["effective_steps"],
        "num_sequences": perf["sequences"],
        "groups": replayed["groups"],
        "active_groups": replayed["active_groups"],
        "observation_tokens": replayed["observation_tokens"],
        "max_masked_gradient": replayed["max_gradient_on_observations"],
        "mask_mismatch": replayed["decode_mismatch"],
        "mean_abs_logp_delta": replayed["mean_abs_logp_delta"],
        "allocated_gib": max(r["allocated_gib"] for r in records),
        "reserved_gib": max(r["reserved_gib"] for r in records),
        "peak_mib": hardware["peak_mib"]["0"],
        "duration_s": hardware["duration_s"],
        "best_step": pick["step"],
        "best_val_ex": pick["val_ex"],
        "validation": sorted(pick["validation"], key=lambda row: row["step"]),
        "protocol_sha256": rt.sha(contract_path(bs)),
        "history_sha256": rt.sha(out / "training.jsonl"),
        "adapter": pick["sha256"],
        "root": str(out.relative_to(rt.ROOT)),
        "evidence": [
            evidence(out / f)
            for f in (
                "start.json",
                "config.yaml",
                "hardware.json",
                "gpu.jsonl",
                "selected.json",
                "training.jsonl",
                "actor-0.jsonl",
                "health.json",
                "feedback.json",
                "replay.json",
                f"budget-{total}.json",
                f"adapters/step_{pick['step']:03d}/adapter_model.safetensors",
                f"adapters/step_{pick['step']:03d}/adapter_config.json",
            )
        ],
        **metrics,
    }
    once(out / "summary.json", stats)
    return stats
