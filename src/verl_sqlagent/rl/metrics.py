"""Read the native tensors and receipts at step boundaries, without changing training."""

import json
import math
from collections import Counter, defaultdict, deque
from statistics import fmean

import numpy as np

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1.day0_report import analyze_trace
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import sha


def rows(path):
    with path.open() as file:
        return [json.loads(s) for s in file]


def check_order(keys, contract, step):
    d = contract["design"]
    n = d["prompts_per_step"]
    expected = contract["files"]["train"]["order"][(step - 1) * n : step * n]
    if (
        len(expected) != n
        or len(set(expected)) != n
        or Counter(keys) != Counter({key: d["G"] for key in expected})
    ):
        raise ValueError(
            f"incorrect on-policy group IDs for step {step}: {Counter(keys)} expected {expected}"
        )
    return expected


def validation(out, step, contract, reported):
    path = out / "validation" / f"{step}.jsonl"
    observed = rows(path)
    if len(observed) != 200 or Counter(q["sql_key"] for q in observed) != Counter(
        contract["files"]["val-200"]["order"]
    ):
        raise ValueError("missing or duplicated val-200 generation")
    if any(
        q["step"] != step
        or q["ex"] not in (0, 1)
        or q["score"] != (float(q["ex"]) if q["format_ok"] else -0.2)
        for q in observed
    ):
        raise ValueError("wrong terminal validation reward")
    correct = sum(int(q["ex"]) for q in observed)
    if not math.isclose(reported, correct / 200, abs_tol=1e-7):
        raise ValueError("logged val EX disagrees with actual generations")
    return {
        "step": step,
        "correct": correct,
        "n": 200,
        "ex": correct / 200,
        "format_ok": fmean(q["format_ok"] for q in observed),
        "tool_calls": sum(q["tool_call_count"] for q in observed),
        "sha256": sha(path),
    }


def selected(results):
    if not results or len({r["step"] for r in results}) != len(results):
        raise ValueError("empty or repeated validation step")
    for r in results:
        if r["n"] != 200 or not (0 <= r["correct"] <= 200) or r["correct"] / 200 != r["ex"]:
            raise ValueError("incomplete selection denominator")
    return min(results, key=lambda item: (-item["correct"], item["step"]))


def update_selection(out, arm, step, contract, reported):
    record = validation(out, step, contract, reported)
    save(out / "validation" / f"verified-{step}.json", record)
    records = [read(p) for p in sorted((out / "validation").glob("verified-*.json"))]
    best = selected(records)
    path = out / "adapters" / f"step_{best['step']:03d}"
    exported = read(path / "export.json")
    if exported["sha256"] != sha(path / "adapter_model.safetensors") or exported[
        "config_sha256"
    ] != sha(path / "adapter_config.json"):
        raise RuntimeError("invalid selected adapter")
    choice = {
        "arm": arm,
        **exported,
        "step": best["step"],
        "val_ex": best["ex"],
        "criterion": "val-200 greedy EX only, earliest tie",
        "validation": records,
    }
    save(out / "selected.json", choice)
    return {**record, "best_step": best["step"]}


def match_gradients(out, step, offset):
    groups = defaultdict(deque)
    with (out / "actor-0.jsonl").open("rb") as f:
        f.seek(offset)
        for line in f:
            row = json.loads(line)
            if row["step"] != step:
                raise ValueError("misplaced gradient")
            groups[row["key"]].append(row)
    return groups


def summarize_step(out, step, contract, fields, offset, arm):
    traces = rows(out / f"traces-{step}.jsonl")
    gradients = match_gradients(out, step, offset)
    logs = read(out / f"step-{step}.json")
    credit = {}
    if arm == "3":
        from verl_sqlagent.rl.credit_audit import check_credit

        credit["credit_proof"] = check_credit(traces, fields)
    scores = defaultdict(list)
    experienced = defaultdict(list)
    stats = []
    indices = []
    simplified = []
    for row, extra in zip(traces, fields, strict=True):
        if row["min_global_steps"] != step - 1 or row["max_global_steps"] != step - 1:
            raise ValueError("stale rollout detected")
        r = extra["result"]
        score = float(r["score"])
        if score != (float(r["ex"]) if r["format_ok"] else -0.2):
            raise RuntimeError("invalid terminal reward")
        mask = np.asarray(row["response_mask"], bool)
        rewards = np.asarray(extra["rewards"])
        advantages = np.asarray(extra["advantages"])
        if (
            mask.shape != rewards.shape
            or mask.shape != advantages.shape
            or not np.isfinite(advantages).all()
            or np.any(advantages[~mask])
        ):
            raise ValueError("advantages on masked tokens or incorrect shape")
        if arm == "2" and (
            not math.isclose(row["score"], score, abs_tol=1e-6) or np.any(rewards[:-1])
        ):
            raise ValueError("non-terminal signal in Arm 2")
        if arm == "3" and (
            not math.isclose(rewards[np.flatnonzero(mask)[-1]], score, abs_tol=1e-6)
            or np.any(rewards[~mask])
        ):
            raise ValueError("terminal signal was corrupted")
        measure = analyze_trace(row, gradients[row["key"]].popleft())
        if measure["masked_grad_max"] != 0:
            raise RuntimeError("nonzero observation gradient")
        stats.append(measure)
        key = r["sql_key"]
        scores[key].append(score)
        experienced[key].append(int(r["ex"]))
        indices.append(key)
        simplified.append(
            {
                "key": row["key"],
                "uid": row["uid"],
                "sample": key,
                "ex": r["ex"],
                "outcome": score,
                "format": r["format_ok"],
                "n_turns": sum(s["mask"] for s in row["spans"]),
                "tool_count": r["tool_call_count"],
                "observation_match": measure["mask_ok"],
                "active_grad_max": measure["active_grad_max"],
                "advantage_max": float(np.abs(advantages).max()),
                "span_end_rewards": [
                    float(rewards[s["end"] - 1]) for s in row["spans"] if s["mask"]
                ],
                "span_start_advantages": [
                    float(advantages[s["start"]]) for s in row["spans"] if s["mask"]
                ],
            }
        )
    if any(gradients.values()):
        raise ValueError("unused gradient observations")
    order = check_order(indices, contract, step)
    by_uid = defaultdict(set)
    for q in simplified:
        by_uid[q["uid"]].add(q["sample"])
    if len(by_uid) != len(order) or any(len(ids) != 1 for ids in by_uid.values()):
        raise ValueError("group-to-question mapping mismatch")
    save(out / f"outcomes-{step}.json", simplified)
    m = logs["metrics"]
    if not all(math.isfinite(v) for v in m.values()):
        raise FloatingPointError("non-finite actor or trainer statistic")
    prev = read(out / f"rollout-{step - 1}-0.json")
    now = read(out / f"rollout-{step}-0.json")
    changed = any(prev[k] != now[k] for k in ("a_sha256", "b_sha256"))
    if now["expected_id"] not in now["ids"] or now["b_bytes"] != prev["b_bytes"]:
        raise RuntimeError("rollout adapter not loaded")
    valid = sum(q["assistant_tokens"] for q in stats)
    delta = sum(q["abs_sum"] for q in stats) / valid
    groups = sum(len(set(r)) > 1 for r in scores.values())
    return {
        "step": step,
        "order": order,
        "arm": arm,
        **credit,
        "sequences": len(traces),
        "valid_tokens": valid,
        "observation_tokens": sum(q["masked_tokens"] for q in stats),
        "gradient_obs_max": max(q["masked_grad_max"] for q in stats),
        "gradient_active_max": max(q["active_grad_max"] for q in stats),
        "mask_mismatch": sum(not q["mask_ok"] for q in stats),
        "delta": delta,
        "wall_s": logs["wall_s"],
        "timing": logs["timing"],
        "active_groups": groups,
        "zero_var_group_ratio": 1 - groups / len(order),
        "mixed_ex_group_ratio": fmean(len(set(v)) > 1 for v in experienced.values()),
        "effective": bool(changed and m["actor/grad_norm"] > 0),
        "changed": changed,
        "train_ex": fmean(r["ex"] for r in simplified),
        "mean_turns": fmean(r["n_turns"] for r in simplified),
        "format": fmean(r["format"] for r in simplified),
        "entropy": m["actor/entropy"],
        "kl": m["actor/kl_loss"],
        "grad_norm": m["actor/grad_norm"],
        "lr": m["actor/lr"],
        "allocated_gib": m["actor/perf/max_memory_allocated_gb"],
        "reserved_gib": m["actor/perf/max_memory_reserved_gb"],
    }
