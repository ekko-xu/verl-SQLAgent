"""Compute exactly the M1 gate quantities from saved token arrays and worker events."""

import json
from collections import defaultdict, deque

import numpy as np

from verl_sqlagent.m1.measure import trace_key, verify_observations
from verl_sqlagent.m1.runtime import check_space, sha


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.open()]


def analyze_trace(row, gradient):
    mask = np.asarray(row["response_mask"], bool)
    grad = np.asarray(gradient["d_loss_d_logp"])
    if len(grad) < len(mask) or gradient["response_mask"][: len(mask)] != row["response_mask"]:
        raise ValueError("actor and rollout masks do not align")
    if any(gradient["response_mask"][len(mask) :]) or np.any(grad[len(mask) :]):
        raise ValueError("unexpected actor padding")
    grad = grad[: len(mask)]
    old = np.asarray(row["old_log_probs"])
    rollout = np.asarray(row["rollout_log_probs"])
    if not (old.shape == rollout.shape == mask.shape) or not np.isfinite(grad).all():
        raise ValueError("unusable arrays")
    if trace_key(old, mask) != row["key"] or gradient["key"] != row["key"]:
        raise ValueError("incorrect gradient join")
    delta = np.abs(old[mask] - rollout[mask])
    if not np.isfinite(delta).all():
        raise ValueError("non-finite log probabilities")
    count = len(row["sql_trace"])
    valid = verify_observations(row["spans"], count)
    seen = []
    for s in row["spans"]:
        if s["start"] != len(seen):
            raise ValueError("non-contiguous trajectory")
        seen.extend([s["mask"]] * (s["end"] - s["start"]))
        s["max_abs_grad"] = float(np.abs(grad[s["start"] : s["end"]]).max(initial=0))
    if seen != row["response_mask"]:
        raise ValueError("spans are inconsistent with stored mask")
    return {
        "mask_ok": valid,
        "tools": count,
        "abs_sum": float(delta.sum()),
        "assistant_tokens": len(delta),
        "masked_tokens": int((~mask).sum()),
        "masked_grad_max": float(np.abs(grad[~mask]).max(initial=0)),
        "active_grad_max": float(np.abs(grad[mask]).max(initial=0)),
    }


def summarize(out):
    check_space()
    hw = read(out / "hardware.json")
    if not hw["completed"]:
        raise ValueError("incomplete Day-0")
    start = read(out / "start.json")
    world = 1 if start["host"] == "single-device" else 2
    if len(start["devices"]) != world:
        raise ValueError("unexpected number of assigned devices")
    gradients = defaultdict(deque)
    memory = {}
    for path in sorted(out.glob("actor-*.jsonl")):
        for g in records(path):
            gradients[g["step"], g["key"]].append(g)
            peak = memory.setdefault(g["rank"], {"allocated": 0, "reserved": 0})
            for k in peak:
                peak[k] = max(peak[k], g[f"max_{k}"])
    steps, excerpts = [], []
    sync = True
    updates = 0
    all_deltas = all_tokens = masked = 0
    groups = defaultdict(list)
    mask_valid = True
    grad_obs = grad_active = 0.0
    for step in (1, 2):
        current = read(out / f"step-{step}.json")
        sums = []
        changed = True
        for rank in range(world):
            prev = read(out / f"rollout-{step - 1}-{rank}.json")
            now = read(out / f"rollout-{step}-{rank}.json")
            loaded = (
                now["expected_id"] in now["ids"]
                and now.get("lora_rank") == 32
                and now.get("b_bytes", 0) > 0
            )
            changed &= loaded and now.get("b_sha256") != prev.get("b_sha256")
            sync &= loaded
        current["lora_changed"] = changed
        rows = records(out / f"traces-{step}.jsonl")
        for row in rows:
            g = gradients[step, row["key"]].popleft()
            m = analyze_trace(row, g)
            sums.append(m)
            groups[step, row["uid"]].append(row["score"])
            all_deltas += m["abs_sum"]
            all_tokens += m["assistant_tokens"]
            masked += m["masked_tokens"]
            mask_valid &= m["mask_ok"]
            grad_obs = max(grad_obs, m["masked_grad_max"])
            grad_active = max(grad_active, m["active_grad_max"])
            if m["tools"] and m["mask_ok"]:
                excerpts.append(row)
        current.update(
            {
                "sequences": len(rows),
                "observations": sum(m["tools"] for m in sums),
                "mean_abs_logp_delta": sum(m["abs_sum"] for m in sums)
                / sum(m["assistant_tokens"] for m in sums),
                "policy_versions": sorted(
                    {(r["min_global_steps"], r["max_global_steps"]) for r in rows}
                ),
            }
        )
        updates += int(changed and any(m["active_grad_max"] > 0 for m in sums))
        steps.append(current)
    if any(gradients.values()):
        raise ValueError("unmatched actor microbatches")
    if len(groups) != 8 or any(len(scores) != 8 for scores in groups.values()):
        raise ValueError("expected 2 steps of 4 groups with 8 samples each")
    selected = []
    for row in sorted(
        excerpts, key=lambda r: (not any(s["max_abs_grad"] > 0 for s in r["spans"]), len(r["ids"]))
    ):
        if len(selected) == 3:
            break
        if not any(x["uid"] == row["uid"] for x in selected):
            selected.append(row)
    for row in excerpts:
        if len(selected) == 3:
            break
        if row not in selected:
            selected.append(row)
    with (out / "examples.txt").open("w") as f:
        for i, row in enumerate(selected):
            print(
                f"Example {i + 1}  step={row['step']}  key={row['key']}  EX reward={row['score']}",
                file=f,
            )
            for segment in row["spans"]:
                print(
                    f"[{segment['start']},{segment['end']}) mask={segment['mask']} "
                    f"max |dL/dlogp|={segment['max_abs_grad']:.9g}",
                    file=f,
                )
                print(segment["text"], file=f)
            print("response_mask =", json.dumps(row["response_mask"]), file=f)
    print((out / "examples.txt").read_text(), flush=True)
    delta = all_deltas / all_tokens
    checks = {
        "two_steps_oom_free": hw["completed"]
        and len(steps) == 2
        and set(memory) == set(range(world))
        and len(hw["peak_mib"]) == world
        and "monitor_error" not in hw,
        "adapter": sync and updates == 2,
        "observation_mask": mask_valid and masked > 0 and len(selected) == 3,
        "zero_gradient": grad_obs == 0 and grad_active > 0 and masked > 0,
        "logp": delta < 0.015,
    }
    summary = {
        "pass": all(checks.values()),
        "checks": checks,
        "effective_steps": updates,
        "steps": steps,
        "actor_peak_bytes": memory,
        "gpu_peak_mib": hw["peak_mib"],
        "mean_abs_logp_delta": delta,
        "active_tokens": all_tokens,
        "masked_tokens": masked,
        "zero_var_group_ratio": sum(len(set(v)) == 1 for v in groups.values()) / len(groups),
        "max_masked_gradient": grad_obs,
        "max_assistant_gradient": grad_active,
        "start": start,
        "sha256": {
            p.name: sha(p)
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "summary.json"
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Day-0", checks, "mean |delta logp|", delta, flush=True)
    return summary
