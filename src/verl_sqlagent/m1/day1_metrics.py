"""Frozen diagnostics. All estimates use the same 200 questions and eight draws."""

import json
from collections import Counter, defaultdict

import numpy as np

from verl_sqlagent.eval.evaluate import pass_at_k
from verl_sqlagent.m1.runtime import check_space, sha


def confidence(rows, *, n_boot=20_000, seed=42):
    """Carry all columns together when resampling whole databases within BIRD val."""
    keys = [k for k in rows[0] if k not in {"db_id", "question_id"}]
    dbs = sorted({q["db_id"] for q in rows})
    by_db = defaultdict(list)
    for row in rows:
        by_db[row["db_id"]].append([float(row[k]) for k in keys])
    counts = np.asarray([len(by_db[db]) for db in dbs])
    totals = np.asarray([np.sum(by_db[db], axis=0) for db in dbs])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(dbs), size=(n_boot, len(dbs)))
    replicate = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    low, high = np.quantile(replicate, [0.025, 0.975], axis=0)
    return {
        k: {
            "estimate": float(totals[:, i].sum() / len(rows)),
            "ci95": [float(low[i]), float(high[i])],
        }
        for i, k in enumerate(keys)
    }


def gate_checks(m):
    return {
        "base_range": 0.25 <= m["base"] <= 0.55,
        "pass_gap": m["gap"] >= 0.15,
        "mixed_groups": m["mixed"] >= 0.35,
        "format_and_tool": m["compliant"] >= 0.70,
    }


def goal_decision(counts):
    """The 24h stop rules are distinct from the original M1 targets."""
    correct, any_correct = counts["multi_correct"], counts["any_correct"]
    mixed, compliant = counts["mixed"], counts["compliant"]
    full = any_correct - mixed
    if not (
        0 <= full <= any_correct <= 200
        and 8 * full + mixed <= correct <= 8 * full + 7 * mixed
        and 0 <= compliant <= 1600
    ):
        raise ValueError("inconsistent val-200 group counts")
    # Compare integer numerators. Equality at +8 pp, 20% and 70% is allowed.
    reasons = []
    if any_correct * 8 - correct < 128:
        reasons.append("pass8_minus_pass1_below_8pp")
    if mixed < 40:
        reasons.append("mixed_below_20pct")
    initial = "frozen_base" if compliant >= 1120 else "train_only_format_warmup_200"
    return {
        "hard_stop": bool(reasons),
        "reasons": reasons,
        "start": None if reasons else initial,
        "gap_numerator": any_correct * 8 - correct,
        "gap_denominator": 1600,
    }


def pair_records(records):
    groups = defaultdict(dict)
    for r in records:
        key = (r["db_id"], r["question_id"])
        draw = r["draw"]
        if draw in groups[key] or draw not in range(9) or r["ex"] not in (0, 1):
            raise ValueError("invalid or repeated candidate")
        groups[key][draw] = r
    pairs = []
    for (db, qid), group in groups.items():
        if set(group) != set(range(9)):
            raise ValueError("incomplete group")
        base = int(group[0]["ex"])
        samples = [group[k] for k in range(1, 9)]
        c = sum(r["ex"] for r in samples)
        p1 = pass_at_k(8, c, 1)
        p8 = pass_at_k(8, c, 8)
        pairs.append(
            {
                "db_id": db,
                "question_id": qid,
                "base": base,
                "pass1": p1,
                "pass8": p8,
                "first": int(samples[0]["ex"]),
                "gap": p8 - p1,
                "delta_vs_base": p1 - base,
                "mixed": int(0 < c < 8),
                "zero_var_group_ratio": int(len({r["score"] for r in samples}) == 1),
                "format": sum(r["format_ok"] for r in samples) / 8,
                "compliant": sum(r["compliant"] for r in samples) / 8,
                "any_tool": sum(bool(r["tool_call_count"]) for r in samples) / 8,
                "used_and_compliant": sum(
                    bool(r["tool_call_count"]) and r["compliant"] for r in samples
                )
                / 8,
            }
        )
    return pairs


def summarize(out):
    check_space()
    raw = out / "samples.jsonl"
    records = [json.loads(line) for line in raw.open()]
    pairs = pair_records(records)
    if len(pairs) != 200 or len({q["db_id"] for q in pairs}) != 9:
        raise ValueError("require exactly 200 complete val groups across nine databases")
    estimates = confidence(pairs)
    metrics = {k: v["estimate"] for k, v in estimates.items()}
    checks = gate_checks(metrics)
    samples = [r for r in records if r["draw"]]
    calls = [x for r in samples for x in r["trace"]]
    grade_times = [r["grade_ms"] for r in records]
    executed = [r["grade_ms"] for r in records if r["format_ok"]]

    def latency(times):
        if not times:
            return None
        return {
            "n": len(times),
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
        }

    counts = {
        "base_correct": round(metrics["base"] * 200),
        "multi_correct": round(metrics["pass1"] * 1600),
        "any_correct": round(metrics["pass8"] * 200),
        "mixed": round(metrics["mixed"] * 200),
        "compliant": round(metrics["compliant"] * 1600),
        "tool_calls": len(calls),
        "tool_status": dict(Counter(c["status"] for c in calls)),
        "valid_calls": sum(c["valid_call"] for c in calls),
        "assistant_tokens": sum(sum(r["mask"]) for r in records),
    }
    summary = {
        "pass": all(checks.values()),
        "checks": checks,
        "n": 200,
        "G": 8,
        "estimates": estimates,
        "counts": counts,
        "goal_decision": goal_decision(counts),
        "bootstrap": {"n": 20_000, "seed": 42, "clusters": 9},
        "latency": {"all": latency(grade_times), "executed": latency(executed)},
        "start": json.loads((out / "start.json").read_text()),
        "hardware": json.loads((out / "hardware.json").read_text()),
        "sha256": sha(raw),
        "training_steps": 0,
    }
    (out / "paired.jsonl").write_text("".join(json.dumps(q) + "\n" for q in pairs))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Day-1", metrics, checks, counts, flush=True)
    return summary
