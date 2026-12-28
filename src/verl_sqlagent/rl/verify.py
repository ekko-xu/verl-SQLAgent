"""Refuse to train on tests and select only by complete 200-question validation groups."""

from statistics import fmean

from verl_sqlagent.data.frozen_copy import EXPECTED
from verl_sqlagent.eval.panels import BASE, PANELS, save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.inputs import PIN
from verl_sqlagent.rl.metrics import check_order, rows, selected, validation


def baseline_receipt(path):
    path = path.resolve(strict=True)
    if path.parent != rt.ROOT / "artifacts/m2/baseline":
        raise ValueError("expected the M2 baseline output folder")
    complete = read(path / "complete.json")
    start = read(path / "start.json")
    protocol = start["protocol"]
    expected = {
        f"{arm}-{split}-greedy.jsonl": EXPECTED[split][1]
        for arm in ("0a", "0b")
        for split in PANELS
    }
    if not (
        complete["hardware"] == rt.sha(path / "hardware.json")
        and read(path / "hardware.json")["completed"]
        and complete["start"] == rt.sha(path / "start.json")
        and protocol["arms"] == ["0a", "0b"]
        and not protocol["k8"]
        and protocol["sampling"] == "greedy"
        and not protocol["adapter"]
        and protocol["panels"] == rt.sha(BASE / "index.json")
        and len(complete["runs"]) == len(expected)
        and {r["file"]: r["rows"] for r in complete["runs"]} == expected
    ):
        raise ValueError("base panels incomplete")
    # Only inventory files. Do not read baseline scores in the training process.
    if any(rt.sha(path / r["file"]) != r["sha256"] for r in complete["runs"]):
        raise ValueError("baseline artifact changed")
    return {"path": str(path), "sha256": rt.sha(path / "complete.json"), "commit": start["commit"]}


def summarize(out):
    start = read(out / "start.json")
    hardware = read(out / "hardware.json")
    contract = read(PIN)
    series = rows(out / "training.jsonl")
    total = contract["design"]["updates"]
    arm = start["arm"]
    if not (
        hardware["completed"]
        and "monitor_error" not in hardware
        and start["protocol_sha256"] == rt.sha(PIN)
        and [s["step"] for s in series] == list(range(1, total + 1))
    ):
        raise ValueError("incomplete or changed training run")
    for s in series:
        trace = read(out / f"outcomes-{s['step']}.json")
        if s["order"] != check_order([t["sample"] for t in trace], contract, s["step"]):
            raise ValueError("question order changed")
    checkpoints = [
        validation(out, s["step"], contract, s["validation"]["ex"])
        for s in series
        if s["step"] % 20 == 0
    ]
    best = selected(checkpoints)
    export = read(out / "selected.json")
    if export["step"] != best["step"] or export["val_ex"] != best["ex"] or export["arm"] != arm:
        raise ValueError("incorrect adapter selection")
    for r in checkpoints:
        d = out / "adapters" / f"step_{r['step']:03d}"
        saved = read(d / "export.json")
        if (
            saved["keys"] != 504
            or rt.sha(d / "adapter_model.safetensors") != saved["sha256"]
            or rt.sha(d / "adapter_config.json") != saved["config_sha256"]
        ):
            raise ValueError("invalid adapter receipt")

    def mean(key):
        return fmean(s[key] for s in series)

    metrics = {
        k: mean(k)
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
        "commit": start["commit"],
        "steps": total,
        "effective_steps": sum(r["effective"] for r in series),
        "num_sequences": sum(r["sequences"] for r in series),
        "active_groups": sum(r["active_groups"] for r in series),
        "groups": sum(len(r["order"]) for r in series),
        "observation_tokens": sum(r["observation_tokens"] for r in series),
        "max_masked_gradient": max(r["gradient_obs_max"] for r in series),
        "mask_mismatch": sum(r["mask_mismatch"] for r in series),
        "mean_abs_logp_delta": sum(r["valid_tokens"] * r["delta"] for r in series)
        / sum(r["valid_tokens"] for r in series),
        "allocated_gib": max(r["allocated_gib"] for r in series),
        "reserved_gib": max(r["reserved_gib"] for r in series),
        "peak_mib": hardware["peak_mib"]["0"],
        "duration_s": hardware["duration_s"],
        "best_step": best["step"],
        "best_val_ex": best["ex"],
        "validation": checkpoints,
        "protocol_sha256": rt.sha(PIN),
        "history_sha256": rt.sha(out / "training.jsonl"),
        "adapter": export["sha256"],
        **metrics,
    }
    stats["complete"] = stats["effective_steps"] == total and stats["max_masked_gradient"] == 0
    save(out / "summary.json", stats)
    return stats
