"""Check transfer, Dr. GRPO equivalence and true outcome ranking on training records only."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.native_loop import prepare_hidden_fixture


def audit(out):
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, get_adv_estimator_fn

    from verl_sqlagent.algo.mt_sql_credit import aggregate_score, assistant_spans
    from verl_sqlagent.algo.transport import decode, encode, markers, observation_layout

    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("CPU only")
    settings = read(out / "start.json")
    arm = settings["arm"]
    summary = read(out / "summary.json")
    if (
        not summary["complete"]
        or arm not in {"2", "3"}
        or summary["history_sha256"] != rt.sha(out / "training.jsonl")
    ):
        raise ValueError("only completed training records are supported")
    counts = Counter()
    maxima = defaultdict(float)
    max_gradient = 0.0
    steps = Counter()
    fn = get_adv_estimator_fn("mt_sql_credit")
    for k in range(1, summary["steps"] + 1):
        examples = read(out / f"outcomes-{k}.json")
        raw = list(map(json.loads, (out / f"traces-{k}.jsonl").read_text().splitlines()))
        masks, encoded, ids, groups = [], [], [], defaultdict(list)
        for i, (r, t) in enumerate(zip(examples, raw, strict=True)):
            if json.loads(r["sample"])[0] != "train" or r["key"] != t["key"]:
                raise ValueError("nontraining or unpaired trajectory")
            groups[r["uid"]].append(i)
            ids.append(r["uid"])
            mask = torch.tensor(t["response_mask"])
            layout = observation_layout([s["text"] for s in t["spans"] if not s["mask"]])
            val = r["outcome"]
            codes = markers(t["sql_trace"], layout, val)
            base = torch.zeros_like(mask, dtype=torch.float32)
            base[-1] = val
            rm = encode(mask, base, codes, val)
            ends = [end - 1 for _, end in assistant_spans(mask)]
            actual = torch.tensor(r["span_end_rewards"])
            torch.testing.assert_close(
                actual, (base if arm == "2" else rm)[ends], rtol=0, atol=1e-7
            )
            if rm[mask == 0].count_nonzero():
                raise ValueError("reward in observation")
            masks.append(mask)
            encoded.append(rm)
            counts["trajectories"] += 1
            counts["observations"] += len(layout)
            steps.update(str(c) for c in codes)
        rewards = pad_sequence(encoded, batch_first=True)
        mask = pad_sequence(masks, batch_first=True)
        clean, records = decode(rewards, mask)
        terminal = torch.tensor([r["outcome"] for r in examples])
        assert torch.equal(clean.sum(1), terminal)
        index = np.array(ids, dtype=object)
        native, _ = compute_grpo_outcome_advantage(
            clean, mask, index, norm_adv_by_std_in_grpo=False
        )
        limit, _ = fn(
            rewards,
            mask,
            index,
            config={"gamma": 1.0, "lam": 0.0, "norm_adv_by_std_in_grpo": False},
        )
        adv, ret = fn(
            rewards,
            mask,
            index,
            config={"gamma": 0.90, "lam": 0.20, "norm_adv_by_std_in_grpo": False},
        )
        assert torch.equal(adv, ret) and torch.isfinite(adv).all()
        assert not adv[mask == 0].count_nonzero()
        logprobs = torch.zeros_like(adv, requires_grad=True)
        (-(logprobs.exp() * adv).sum()).backward()
        obs = logprobs.grad[mask == 0]
        if obs.numel():
            max_gradient = max(float(obs.abs().max()), max_gradient)
        if not torch.isfinite(logprobs.grad).all() or max_gradient != 0.0:
            raise ValueError("nonzero or nonfinite observation gradient")
        for i, r in enumerate(examples):
            spans = assistant_spans(mask[i])
            starts = [x[0] for x in spans]
            expected = (native if arm == "2" else adv)[i, starts]
            drift = (expected - torch.tensor(r["span_start_advantages"])).abs().max().item()
            maxima["recorded_span_max_error"] = max(maxima["recorded_span_max_error"], drift)
            for turn, (a, b) in zip(records[i], spans, strict=True):
                if turn.kind == "void":
                    counts["void"] += 1
                    assert (adv[i, a:b] <= 0).all()
                else:
                    gap = (native[i, a:b] - limit[i, a:b]).abs().max().item()
                    maxima["dr_grpo_limit_max_error"] = max(maxima["dr_grpo_limit_max_error"], gap)
                    counts["nonvoid_tokens"] += b - a
        for g in groups.values():
            assert len(g) == 8
            counts["groups"] += 1
            values = [turn.step for i in g for turn in records[i] if turn.kind == "tool"]
            center = fmean(values) if values else 0.0
            score = [aggregate_score(float(terminal[i]), records[i], group_step=center) for i in g]
            failed = [sc for sc, i in zip(score, g, strict=True) if not examples[i]["ex"]]
            successes = [sc for sc, i in zip(score, g, strict=True) if examples[i]["ex"]]
            if failed and successes:
                counts["mixed_ex_groups"] += 1
                assert max(failed) < min(successes)
            if terminal[g].max() == terminal[g].min():
                counts["uniform_reward_groups"] += 1
                counts["uniform_groups_with_nonzero_credit"] += int(
                    adv[g].abs().max().item() > 1e-6
                )
    if max(maxima.values()) >= 1.0e-6 or counts["trajectories"] != summary["num_sequences"]:
        raise ValueError("advantage equivalence failed")
    return {
        "source_arm": arm,
        "training_commit": settings["commit"],
        "cpu_commit": rt.git(),
        "history": summary["history_sha256"],
        "counts": dict(counts),
        "signals": dict(steps),
        "max_abs_gradient_observations": max_gradient,
        "checks": dict(maxima),
        "conditions": "train-only CPU replay, no optimization or decoding",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=lambda s: Path(s).resolve(strict=True))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    rt.check_space()
    os.environ.update(rt.environment())
    prepare_hidden_fixture()
    result = audit(args.run)
    if args.output:
        from verl_sqlagent.eval.panels import save

        save(args.output, result)
    print("CPU TRAINING REPLAY", json.dumps(result, allow_nan=False), flush=True)
