"""Declare the greedy and sampling panels independently of the order requests finish."""

from verl_sqlagent.eval.panels import PANELS


def batches(arms, splits, k8, plus_k8=False):
    if not arms or len(set(arms)) != len(arms) or set(arms) - {"0a", "0b", "2", "3"}:
        raise ValueError("invalid model request")
    if len(arms) > 1 and arms != ["0a", "0b"]:
        raise ValueError("only the unadapted base can share an engine")
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(PANELS):
        raise ValueError("unknown or repeated test split")
    if k8 and (splits != ["test_bird"] or plus_k8):
        raise ValueError("K8 only on the frozen 300-question BIRD panel")
    if plus_k8 and arms not in (["2"], ["3"]):
        raise ValueError("greedy and sampling blocks reserved for a single RL arm")
    plan = [(a, key, k8) for a in arms for key in splits]
    if plus_k8:
        plan.append((arms[0], "test_bird", True))
    return plan


def declared(protocol):
    return batches(
        protocol["arms"], protocol["splits"], protocol["k8"], protocol.get("plus_k8", False)
    )


def name(task):
    arm, key, k8 = task
    return f"{arm}-{key}-{'k8' if k8 else 'greedy'}.jsonl"
