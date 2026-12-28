"""Paired differences in question accuracy, resampling whole databases."""

from collections import defaultdict
from math import floor
from random import Random


def _percentile(values, quantile):
    position = (len(values) - 1) * quantile
    index = floor(position)
    fraction = position - index
    return values[index] + fraction * (values[min(index + 1, len(values) - 1)] - values[index])


def paired_cluster_bootstrap(records, *, seed=42, n_boot=20_000):
    """Each row pairs two scores on one question. A DB must belong to one stratum.

    Sample databases within each stratum, carrying both arms and every question
    with them. Keep stratum weights fixed at their original question shares.
    The returned estimate and percentile limits are fractions, not percentages.
    """
    if not isinstance(n_boot, int) or n_boot < 2:
        raise ValueError("n_boot must be an integer >= 2")
    seen = set()
    by_db = {}
    for row in records:
        db = row["db_id"]
        key = (db, row["question_id"])
        if not db or key in seen:
            raise ValueError("missing database or duplicate paired question")
        seen.add(key)
        stratum = row.get("stratum", "all")
        existing, delta, count = by_db.get(db, (stratum, 0, 0))
        if existing != stratum:
            raise ValueError("a database cannot cross strata")
        if row["ex"] not in (0, 1) or row["baseline_ex"] not in (0, 1):
            raise ValueError("paired EX values must be binary")
        by_db[db] = (stratum, delta + int(row["ex"]) - int(row["baseline_ex"]), count + 1)
    if not seen:
        raise ValueError("no paired questions")

    strata = defaultdict(list)
    for db in sorted(by_db):
        stratum, delta, count = by_db[db]
        strata[stratum].append((delta, count))

    rng = Random(seed)
    draws = [0.0] * n_boot
    for clusters in strata.values():
        weight = sum(count for _, count in clusters) / len(seen)
        for i in range(n_boot):
            numerator = denominator = 0
            for _ in clusters:
                delta, count = rng.choice(clusters)
                numerator += delta
                denominator += count
            draws[i] += weight * numerator / denominator
    draws.sort()
    return {
        "estimate": sum(delta for _, delta, _ in by_db.values()) / len(seen),
        "ci95": [_percentile(draws, q) for q in (0.025, 0.975)],
        "questions": len(seen),
        "clusters": len(by_db),
        "strata": len(strata),
        "seed": seed,
        "n_boot": n_boot,
    }
