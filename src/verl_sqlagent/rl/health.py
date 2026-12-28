"""Reconcile the wall clock, actual update rate and DEVICE samples in a completed run."""

import math
from collections import Counter, defaultdict
from statistics import fmean, median

from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import sha
from verl_sqlagent.rl.metrics import rows


def utilization(samples, start, end):
    """Average available sysfs samples. Report large gaps, without imputing busy time."""
    if not math.isfinite(start) or not math.isfinite(end) or start >= end:
        raise ValueError("invalid time window")
    times = []
    busy = []
    used = []
    for stamp, memory, load in samples:
        if times and stamp <= times[-1]:
            raise ValueError("out of order samples")
        if not start <= stamp <= end:
            continue
        if not 0 <= load <= 100 or set(memory) != {"0"} or not 0 <= memory["0"] <= 65520:
            raise ValueError("invalid DEVICE sample")
        times.append(stamp)
        used.append(memory["0"])
        busy.append(load)
    if not busy:
        raise ValueError("missing DEVICE telemetry")
    t = [start, *times, end]
    return {
        "samples": len(busy),
        "peak_mib": max(used),
        "mean_sampled_busy_pct": fmean(busy),
        "median_busy_pct": median(busy),
        "at_least_90_pct_fraction": sum(i >= 90 for i in busy) / len(busy),
        "max_sample_gap_s": max(b - a for a, b in zip(t[:-1], t[1:], strict=True)),
    }


def progress(series):
    if not series or [s["step"] for s in series] != list(range(1, len(series) + 1)):
        raise ValueError("not a contiguous prefix")
    seq = sum(s["sequences"] for s in series)
    groups = sum(len(s["order"]) for s in series)
    active = sum(s["active_groups"] for s in series)
    mixed = sum(round(s["mixed_ex_group_ratio"] * len(s["order"])) for s in series)
    if not (seq == 8 * groups and 0 <= mixed <= active <= groups and groups):
        raise ValueError("invalid outcome counts")
    timing_keys = (
        "gen",
        "ref",
        "old_log_prob",
        "update_actor",
        "update_weights",
        "testing",
        "save_checkpoint",
    )
    timings = {k: sum(s["timing"].get(k, 0.0) for s in series) for k in timing_keys}
    return {
        "sequences": seq,
        "groups": groups,
        "groups_with_reward_spread": active,
        "groups_with_mixed_ex": mixed,
        "groups_differing_only_by_format_penalty": active - mixed,
        "zero_var_group_ratio": 1 - active / groups,
        "uniform_ex_ratio": 1 - mixed / groups,
        "steps_no_reward_spread": [s["step"] for s in series if not s["active_groups"]],
        "no_weight_update": [s["step"] for s in series if not s["effective"]],
        "steps_median_s": median(s["wall_s"] for s in series),
        "steps_mean_s": fmean(s["wall_s"] for s in series),
        "timing_totals_s": timings,
        "valid_tokens": sum(s["valid_tokens"] for s in series),
        "validation_ex": {
            str(s["step"]): s["validation"]["ex"] for s in series if "validation" in s
        },
    }


def classify_groups(out, history):
    labels = Counter(
        dict(all_valid_wrong=0, all_invalid=0, all_correct=0, format_only=0, mixed_ex=0)
    )
    homogeneous = {
        frozenset([0.0]): "all_valid_wrong",
        frozenset([-0.2]): "all_invalid",
        frozenset([1.0]): "all_correct",
        frozenset([-0.2, 0.0]): "format_only",
    }
    for step in history:
        grouped = defaultdict(list)
        for r in read(out / f"outcomes-{step['step']}.json"):
            grouped[r["sample"]].append(r["outcome"])
        if set(grouped) != set(step["order"]):
            raise ValueError("group ID mismatch")
        for values in grouped.values():
            if len(values) != 8 or set(values) - {0.0, -0.2, 1.0}:
                raise ValueError("invalid G8 rewards")
            labels[homogeneous.get(frozenset(values), "mixed_ex")] += 1
    return dict(labels)


def health(out):
    start = read(out / "start.json")
    hw = read(out / "hardware.json")
    history = rows(out / "training.jsonl")
    telemetry = rows(out / "gpu.jsonl")
    first = read(out / "step-1.json")["wall_s"]
    # Use the measured first post-validation timestamp and native step time.
    # This window approximates post-initialization usage and excludes final teardown.
    origin = history[0]["completed_at"] - first
    result = progress(history)
    result["reward_categories"] = labels = classify_groups(out, history)
    if (
        sum(labels.values()) != result["groups"]
        or labels["mixed_ex"] != result["groups_with_mixed_ex"]
        or labels["format_only"] != result["groups_differing_only_by_format_penalty"]
    ):
        raise ValueError("group reports disagree")
    result["all"] = utilization(telemetry, start["wall_time"], hw["end_time"])
    result["steps_including_validation"] = utilization(
        telemetry, origin, history[-1]["completed_at"]
    )
    if (
        not hw["completed"]
        or hw["samples"] != len(telemetry)
        or len(telemetry) != result["all"]["samples"]
        or hw["peak_mib"]["0"] != result["all"]["peak_mib"]
    ):
        raise ValueError("raw device monitor disagrees with the run receipt")
    result["gpu_sha256"] = sha(out / "gpu.jsonl")
    result["duration_s"] = hw["duration_s"]
    return result
