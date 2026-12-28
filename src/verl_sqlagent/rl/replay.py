"""Offline replay of recorded optimizer updates. No model, device, SQL or test data."""

import json
import math
import re
from collections import defaultdict, deque
from statistics import fmean

from verl_sqlagent.env.sql_normalize import extract_solution
from verl_sqlagent.m1.day0_report import analyze_trace
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import sha
from verl_sqlagent.rl.metrics import check_order, rows


def call_audit(trajectory, summary):
    """Check requests using decoded assistant spans, ignoring quoted observation content."""
    assistants = [s["text"] for s in trajectory["spans"] if s["mask"]]
    if not assistants or len(trajectory["sql_trace"]) != summary["tool_count"]:
        raise ValueError("missing assistant or unrecorded tool result")
    requested = sum(len(re.findall(r"<\s*tool_call\b", s, re.I)) for s in assistants)
    extra = requested > summary["tool_count"]
    if extra and (summary["format"] or summary["outcome"] != -0.2):
        raise ValueError("unexecuted tool call received credit")
    return int(extra), int(extra and extract_solution(assistants[-1]) is not None)


def verify_dr_group(group):
    """Check recorded span advantages against unnormalised group-relative outcomes."""
    if len(group) != 8 or len({r["uid"] for r in group}) != 1:
        raise ValueError("expected exactly one G=8 group")
    rewards = [r["outcome"] for r in group]
    center = fmean(rewards)
    worst = 0.0
    for r in group:
        values = r["span_start_advantages"]
        if not values or len(values) != r["n_turns"]:
            raise ValueError("missing assistant span")
        for a in values:
            error = abs(a - (r["outcome"] - center))
            if not math.isfinite(error) or error >= 1e-6:
                raise ValueError(f"Dr. GRPO mismatch: {error}")
            worst = max(worst, error)
    return worst


def replay(out, contract, *, require_complete=True):
    start = read(out / "start.json")
    history = rows(out / "training.jsonl")
    arm = start["arm"]
    total = len(history)
    if not total or (require_complete and total != contract["design"]["updates"]):
        raise ValueError("incomplete history")
    initial = read(out / "rollout-0-0.json")
    previous = initial
    totals = defaultdict(int)
    max_grad = max_error = abs_delta = 0.0
    with (out / "actor-0.jsonl").open() as stream:
        for step, h in enumerate(history, 1):
            records = read(out / f"outcomes-{step}.json")
            raw = rows(out / f"traces-{step}.jsonl")
            if h != read(out / f"audit-{step}.json") or h["step"] != step or h["arm"] != arm:
                raise ValueError("recorded step/history mismatch")
            if check_order([r["sample"] for r in records], contract, step) != h["order"]:
                raise ValueError("order mismatch")
            grouped = defaultdict(list)
            grads = defaultdict(deque)
            for _ in records:
                entry = json.loads(next(stream))
                if entry["step"] != step or entry["rank"] != 0:
                    raise ValueError("misaligned backward record")
                grads[entry["key"]].append(entry)
            sums = 0.0
            valid = masked = 0
            for r, t in zip(records, raw, strict=True):
                if not (
                    r["uid"] == t["uid"]
                    and t["step"] == step
                    and r["key"] == t["key"]
                    and t["min_global_steps"] == t["max_global_steps"] == step - 1
                    and r["outcome"] == (float(r["ex"]) if r["format"] else -0.2)
                ):
                    raise ValueError("reward/rollout mismatch")
                if arm == "2" and not math.isclose(t["score"], r["outcome"], abs_tol=1e-6):
                    raise ValueError("incorrect terminal reward")
                m = analyze_trace(t, grads[t["key"]].popleft())
                if m["masked_grad_max"] != 0 or m["mask_ok"] != r["observation_match"]:
                    raise ValueError("mask/gradient mismatch")
                totals["decode_mismatch"] += int(not m["mask_ok"])
                totals["trajectories"] += 1
                unexecuted, rejected = call_audit(t, r)
                totals["trajectories_with_unexecuted_calls"] += unexecuted
                totals["otherwise_parseable_but_unexecuted"] += rejected
                totals["observations"] += sum(s["mask"] == 0 for s in t["spans"])
                sums += m["abs_sum"]
                masked += m["masked_tokens"]
                valid += m["assistant_tokens"]
                max_grad = max(max_grad, m["masked_grad_max"])
                grouped[r["sample"]].append(r)
            if len({g[0]["uid"] for g in grouped.values()}) != len(grouped) or any(grads.values()):
                raise ValueError("bad grouping or unmatched gradients")
            if arm == "2":
                max_error = max(max_error, *(verify_dr_group(g) for g in grouped.values()))
            active = sum(len({r["outcome"] for r in g}) > 1 for g in grouped.values())
            if not (
                valid == h["valid_tokens"]
                and masked == h["observation_tokens"]
                and math.isclose(sums / valid, h["delta"], abs_tol=1e-10)
                and active == h["active_groups"]
            ):
                raise ValueError("recorded token or active group counts disagree")
            now = read(out / f"rollout-{step}-0.json")
            changed = any(now[k] != previous[k] for k in ("a_sha256", "b_sha256"))
            if not (
                now["expected_id"] in now["ids"]
                and now["step"] == step
                and now["layers"] == 144
                and now["lora_rank"] == 32
                and h["effective"] == (changed and h["grad_norm"] > 0)
            ):
                raise ValueError("incorrect update receipt")
            totals["effective_steps"] += int(h["effective"])
            totals["active_groups"] += active
            totals["groups"] += len(grouped)
            totals["assistant_tokens"] += valid
            totals["observation_tokens"] += masked
            previous = now
            abs_delta += sums
        if require_complete and stream.readline():
            raise ValueError("extra backward records")
    result = {
        "arm": arm,
        "steps": total,
        "commit": start["commit"],
        "protocol_sha256": start["protocol_sha256"],
        "initial": {k: initial[k] for k in ("a_sha256", "b_sha256", "lora_rank")},
        "max_gradient_on_observations": max_grad,
        "mean_abs_logp_delta": abs_delta / totals["assistant_tokens"],
        "max_dr_grpo_span_error": max_error if arm == "2" else None,
        **totals,
    }
    if require_complete:
        result["files"] = {
            k: sha(out / k)
            for k in (
                "training.jsonl",
                "actor-0.jsonl",
                "config.yaml",
                "selected.json",
                "hardware.json",
                "start.json",
            )
        }
    return result
