"""Offline execution metrics. Keep candidate order fixed before seeing the scores."""

from collections import Counter, defaultdict
from math import comb
from statistics import mean


def pass_at_k(n, correct, k):
    """Probability that at least one of k draws without replacement passes."""
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("expected 0 <= correct <= n and 1 <= k <= n")
    return 1 - comb(n - correct, k) / comb(n, k)


def execution_vote(result_hashes):
    """Index of the earliest member of the largest valid execution-set cluster."""
    counts = Counter(digest for digest in result_hashes if digest is not None)
    if not counts:
        return None
    winner = counts.most_common(1)[0][0]  # Counter breaks ties by first occurrence.
    return result_hashes.index(winner)


def group_candidates(records):
    groups = defaultdict(list)
    for row in records:
        key = (row["db_id"], row["question_id"])
        if row["ex"] not in (0, 1) or row["is_empty_gold"] not in (0, 1):
            raise ValueError("expected binary EX and gold emptiness")
        if row["ex"] and not row["result_hash"]:
            raise ValueError("EX success requires an executed result")
        group = groups[key]
        if group and any(
            row.get(name) != group[0].get(name)
            for name in ("baseline_ex", "is_empty_gold", "stratum")
        ):
            raise ValueError("inconsistent question metadata")
        group.append(row)
    if len({len(group) for group in groups.values()}) != 1:
        raise ValueError("expected nonempty groups of equal size")
    return list(groups.values())


def sampling_metrics(groups):
    """Pass@1 is the average over candidate positions. Report first EX separately."""
    k = len(groups[0])
    counts = [sum(row["ex"] for row in group) for group in groups]
    voted = []
    for group in groups:
        index = execution_vote([row["result_hash"] for row in group])
        voted.append(index is not None and group[index]["ex"])
    return {
        "k": k,
        "questions": len(groups),
        "baseline_ex": mean(group[0]["baseline_ex"] for group in groups),
        "first_ex": mean(group[0]["ex"] for group in groups),
        "pass_at_1": mean(pass_at_k(k, count, 1) for count in counts),
        "pass_at_k": mean(pass_at_k(k, count, k) for count in counts),
        "vote_at_k": mean(voted),
        "mixed_ratio": mean(0 < count < k for count in counts),
    }
