"""Turn credit on assistant tokens. No changes to rollout, actor or trainer code."""

from collections import defaultdict
from dataclasses import dataclass
from importlib.util import find_spec
from statistics import fmean

import torch

from verl_sqlagent.env.sql_normalize import extract_solution

MAX_TURNS = 5


@dataclass(frozen=True)
class Turn:
    kind: str
    step: float = 0.0

    def __post_init__(self):
        if self.kind not in {"tool", "solution", "void"}:
            raise ValueError("unknown assistant turn type")
        if not -0.05 <= self.step <= 0.05 or (self.kind != "tool" and self.step != 0):
            raise ValueError("invalid step signal")


def turns_from_trace(trace, final_text):
    """One entry per tool call, followed by the final assistant span."""
    if len(trace) >= MAX_TURNS:
        raise ValueError("at most four tool calls")
    turns = []
    for i, event in enumerate(trace):
        if not event["valid_call"]:
            turns.append(Turn("void"))
            continue
        status = event["status"]
        if status not in {"OK", "ERROR", "EMPTY RESULT"}:
            raise ValueError("unknown SQL status")
        repaired = i + 1 < len(trace) and trace[i + 1]["recovered"]
        if event["repeated"] or (status == "ERROR" and not repaired):
            step = -0.05
        elif status == "OK":
            step = 0.05 if event["recovered"] else 0.03
        else:
            step = 0.0
        turns.append(Turn("tool", step))
    turns.append(Turn("solution" if extract_solution(final_text) else "void"))
    return turns


def assistant_spans(mask):
    """Return half-open intervals for all runs of ones, excluding padding."""
    if mask.ndim != 1 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected a binary response mask vector")
    edges = torch.diff(torch.nn.functional.pad(mask.to(torch.int32), (1, 1)))
    starts = (edges == 1).nonzero().flatten().tolist()
    ends = (edges == -1).nonzero().flatten().tolist()
    if not 1 <= len(starts) <= MAX_TURNS:
        raise ValueError("invalid number of assistant spans")
    return list(zip(starts, ends, strict=True))


def _delta(turn, group_step, lam):
    return lam * max(-0.15, min(0.15, turn.step - group_step))


def aggregate_score(outcome, turns, *, group_step=0.0, lam=0.20):
    """Audit outcome ranking under summed bounded shaping. Not the policy reward."""
    if not 1 <= len(turns) <= MAX_TURNS:
        raise ValueError("invalid trajectory length")
    return outcome + sum(_delta(t, group_step, lam) for t in turns)


def _groups(index):
    groups = defaultdict(list)
    for i, key in enumerate(index):
        groups[key.item() if isinstance(key, torch.Tensor) else key].append(i)
    return list(groups.values())


def zero_var_group_ratio(outcomes, index):
    if not len(outcomes) or len(outcomes) != len(index):
        raise ValueError("one group id per outcome is required")
    return fmean(len({float(outcomes[i]) for i in g}) == 1 for g in _groups(index))


@torch.no_grad()
def mt_sql_credit(
    token_level_rewards, response_mask, index, config=None, *, turn_records=None, **kwargs
):
    """veRL estimator signature plus explicit metadata for the M0 CPU harness."""
    if turn_records is None:
        raise ValueError("missing turn_records, verify veRL metadata transport before Arm 3")
    if token_level_rewards.ndim != 2 or token_level_rewards.shape != response_mask.shape:
        raise ValueError("rewards and response_mask must have shape [batch, tokens]")
    if not token_level_rewards.is_floating_point() or not torch.isfinite(token_level_rewards).all():
        raise ValueError("expected finite floating point rewards")
    if not len(index) or len(index) != len(response_mask) or len(turn_records) != len(index):
        raise ValueError("group ids and traces must cover the batch")
    config = config or {}
    gamma, lam = float(config.get("gamma", 0.90)), float(config.get("lam", 0.20))
    if not 0 <= gamma <= 1 or not 0 <= lam <= 0.20:
        raise ValueError("unsupported credit parameters outside M0 safety bounds")
    if config.get("norm_adv_by_std_in_grpo", False):
        raise ValueError("this estimator requires Dr. GRPO without std normalization")
    scores = token_level_rewards.sum(dim=-1)
    advantages = torch.zeros_like(token_level_rewards)
    for group in _groups(index):
        # veRL's Dr. GRPO special-cases singletons with mean=0.
        mean = scores[group].mean() if len(group) > 1 else 0.0
        steps = [t.step for i in group for t in turn_records[i] if t.kind == "tool"]
        group_step = fmean(steps) if steps else 0.0
        for i in group:
            spans = assistant_spans(response_mask[i])
            turns = turn_records[i]
            if (
                len(spans) != len(turns)
                or any(t.kind == "solution" for t in turns[:-1])
                or sum(t.kind == "tool" for t in turns) >= MAX_TURNS
            ):
                raise ValueError("assistant spans and tool/solution trace are misaligned")
            for pos, ((start, end), turn) in enumerate(zip(spans, turns, strict=True)):
                signal = gamma ** (len(turns) - 1 - pos) * (scores[i] - mean)
                signal = signal + _delta(turn, group_step, lam)
                if turn.kind == "void":
                    signal = signal.clamp(max=0.0)
                advantages[i, start:end] = signal
    return advantages, advantages.clone()


# Do not simulate a successful framework registration in the offline environment.
if find_spec("verl") is not None:
    from verl.trainer.ppo.core_algos import register_adv_est

    @register_adv_est("mt_sql_credit")
    def _registered_credit(token_level_rewards, response_mask, index, config=None, **kwargs):
        if "turn_records" in kwargs:
            return mt_sql_credit(token_level_rewards, response_mask, index, config, **kwargs)
        from verl_sqlagent.algo.transport import estimate

        return estimate(token_level_rewards, response_mask, index, config, **kwargs)
