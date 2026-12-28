"""Frozen question-level statistics. All arms use the same bootstrap draws."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from verl_sqlagent.eval.error_recovery import recovery_matrix
from verl_sqlagent.eval.evaluate import execution_vote, pass_at_k
from verl_sqlagent.eval.pairing import paired_columns


def _interval(point, values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {"estimate": None, "ci95": None, "valid_draws": 0}
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {"estimate": float(point), "ci95": [float(lo), float(hi)], "valid_draws": len(valid)}


def ratios(data, n_boot=20_000, seed=42):
    """Recompute both numerators and denominators after each whole-db resample.

    data maps arm to {(db_id, question_id): (numerator, denominator)}. A zero
    denominator contributes nothing, but its database stays in the shared draw.
    Pair intervals omit draws on which either conditional rate is undefined.
    """
    arms = list(data)
    if not arms:
        raise ValueError("no models")
    ids = set(data[arms[0]])
    if not ids or any(set(m) != ids for m in data.values()):
        raise ValueError("unmatched questions")
    ix = {db: i for i, db in enumerate(sorted({k[0] for k in ids}))}
    sums = np.zeros((len(ix), len(arms), 2), dtype=np.float64)
    for key in sorted(ids, key=lambda q: (q[0], str(q[1]))):
        sums[ix[key[0]]] += [data[a][key] for a in arms]
    if (
        not np.isfinite(sums).all()
        or np.any(sums[:, :, 1] < 0)
        or np.any((sums[:, :, 1] == 0) & (sums[:, :, 0] != 0))
    ):
        raise ValueError("invalid rate components")
    draws = np.random.default_rng(seed).integers(0, len(ix), size=(n_boot, len(ix)))
    totals = sums.sum(0)
    sampled = sums[draws].sum(1)

    def rate(s):
        out = np.full(s.shape[:-1], np.nan)
        np.divide(s[..., 0], s[..., 1], out=out, where=s[..., 1] > 0)
        return out

    point = rate(totals)
    boot = rate(sampled)
    intervals = {}
    for i, a in enumerate(arms):
        intervals[a] = {
            **_interval(point[i], boot[:, i]),
            "numerator": float(totals[i, 0]),
            "denominator": float(totals[i, 1]),
        }
    for (i, a), (j, b) in combinations(enumerate(arms), 2):
        intervals[f"{b}-{a}"] = _interval(point[j] - point[i], boot[:, j] - boot[:, i])
    return {"n": len(ids), "databases": len(ix), "intervals": intervals}


def behavior(models):
    totals, features = {}, defaultdict(dict)
    for a, panel in models.items():
        records = []
        for qid, group in panel.items():
            [row] = group
            calls = row["trace"]
            states = [c["status"] for c in calls]
            first = states[0] if states else "NO TOOL"
            err = int(first == "ERROR")
            empty = int(first in ("EMPTY RESULT", "EMPTY"))
            ok = int(row["ex"])
            turns = len(row["events"])
            repeats = sum(int(t["repeated"]) for t in calls)
            records.append({"statuses": states, "ex": ok, "repeats": repeats, "turns": turns})
            measures = {
                "first_error_rate": (err, int(bool(calls))),
                "first_empty_rate": (empty, int(bool(calls))),
                "error_to_pass": (err * ok, err),
                "empty_to_pass": (empty * ok, empty),
                "mean_turns": (turns, 1),
                "mean_tool_calls": (len(calls), 1),
                "repeat_rate": (repeats, len(calls)),
                "used_tool": (int(bool(calls)), 1),
                "compliance": (int(row["compliant"]), 1),
                "format": (int(row["format_ok"]), 1),
                "assistant_tokens": (sum(e["new_tokens"] for e in row["events"]), 1),
                "grading_ms": (row["grade_ms"], 1),
            }
            for name, pair in measures.items():
                features[name].setdefault(a, {})[qid] = pair
        totals[a] = recovery_matrix(records)
    metrics = {k: ratios(v) for k, v in features.items()}
    for a, m in totals.items():
        for key, r in metrics.items():
            if key in m and r["intervals"][a]["estimate"] != m[key]:
                raise ValueError("conditional recovery rate disagrees with matrix")
    return {"arms": totals, "metrics": metrics}


def sampled(group):
    if [r["draw"] for r in group] != list(range(1, 9)):
        raise ValueError("expected draws 1 to 8 in seed order")
    correct = sum(int(q["ex"]) for q in group)
    hashes = [r["result_hash"] for r in group]
    for q in group:
        if q["ex"] and not q["result_hash"]:
            raise ValueError("correct answer without execution")
    vote = execution_vote(hashes)
    counts = Counter(h for h in hashes if h is not None)
    ties = len(counts) > 1 and sum(n == max(counts.values()) for n in counts.values()) > 1
    return {
        "pass1": pass_at_k(8, correct, 1),
        "pass8": pass_at_k(8, correct, 8),
        "vote8": int(vote is not None and group[vote]["ex"]),
        "mixed": int(0 < correct < 8),
        "first_draw": int(group[0]["ex"]),
        "no_vote": int(vote is None),
        "tie": int(ties),
        "compliant": sum(r["compliant"] for r in group) / 8,
    }


def composition(groups):
    first = [g[0] for g in groups.values()]
    return {
        "n": len(first),
        "by_db": dict(Counter(r["db_id"] for r in first)),
        "by_difficulty": dict(Counter(r["difficulty"] for r in first)),
        "unexecutable": sum(not r["executable"] for r in first),
    }


def sampling(models, greedy):
    by_kind = defaultdict(dict)
    conditional = {}
    totals = {}
    for arm, panel in models.items():
        d = {qid: sampled(group) for qid, group in panel.items()}
        for key, one in d.items():
            one["greedy"] = int(greedy[arm][key][0]["ex"])
            for k, x in one.items():
                by_kind[k].setdefault(arm, {})[key] = x
        conditional[arm] = paired_columns(
            {k: by_kind[k][arm] for k in ("greedy", "pass1", "pass8", "vote8")}
        )
        totals[arm] = {
            "correct_draws": sum(round(8 * m["pass1"]) for m in d.values()),
            "any_correct": sum(m["pass8"] for m in d.values()),
            "vote_correct": sum(m["vote8"] for m in d.values()),
            "ties": sum(m["tie"] for m in d.values()),
            "no_vote": sum(m["no_vote"] for m in d.values()),
        }
    return {
        "panel": composition(next(iter(models.values()))),
        "metrics": {k: paired_columns(v) for k, v in by_kind.items()},
        "within_arm": conditional,
        "counts": totals,
    }


def counterfactual(records, arms):
    by_kind = defaultdict(dict)
    counts = {}
    ids = {(r["db_id"], r["question_id"]) for r in records}
    if not ids or len(ids) != len(records):
        raise ValueError("duplicate or empty counterfactual panel")
    for a in arms:
        transitions = Counter({"pass_pass": 0, "pass_fail": 0, "fail_pass": 0, "fail_fail": 0})
        for row in records:
            qid = row["db_id"], row["question_id"]
            item = row["arms"][a]
            x = item["ex"]
            y = item["new_ex"]
            ready = row["gold_status"] != "ERROR"
            both = int(row["original_available"] and ready)
            changed = int(row["changed"] is True)
            if (
                x not in (0, 1)
                or (y not in (0, 1) if ready else y is not None)
                or ((row["changed"] is not None) != bool(both))
            ):
                raise ValueError("inconsistent counterfactual outcome")
            if both:
                transitions[("pass" if x else "fail") + "_" + ("pass" if y else "fail")] += 1
            keep = x * (y or 0)
            measures = {
                "before": (x * both, both),
                "after": ((y or 0) * both, both),
                "change": (((y or 0) - x) * both, both),
                "retention": (keep * both, x * both),
                "on_changed_before": (x * changed, changed),
                "on_changed_after": ((y or 0) * changed, changed),
                "on_changed_retention": (keep * changed, x * changed),
                "newly_correct": ((y or 0) * (1 - x) * both, (1 - x) * both),
            }
            for name, pair in measures.items():
                by_kind[name].setdefault(a, {})[qid] = pair
        counts[a] = dict(transitions)
    return {
        "n": len(ids),
        "db_count": len({k[0] for k in ids}),
        "by_difficulty": dict(Counter(r["difficulty"] for r in records)),
        "missing_original": sum(not r["original_available"] for r in records),
        "new_gold_status": dict(Counter(r["gold_status"] for r in records)),
        "evaluable": sum(r["changed"] is not None for r in records),
        "changed": sum(r["changed"] is True for r in records),
        "counts": counts,
        "metrics": {k: ratios(v) for k, v in by_kind.items()},
    }
