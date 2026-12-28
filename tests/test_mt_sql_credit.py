from itertools import product

import pytest
import torch

from verl_sqlagent.algo.mt_sql_credit import (
    Turn,
    aggregate_score,
    assistant_spans,
    mt_sql_credit,
    turns_from_trace,
    zero_var_group_ratio,
)


def test_spans_and_misalignment():
    mask = torch.tensor([[0, 1, 1, 0, 0, 1, 0]])
    assert assistant_spans(mask[0]) == [(1, 3), (5, 6)]
    with pytest.raises(ValueError, match="misaligned"):
        mt_sql_credit(mask.float(), mask, [0], turn_records=[[Turn("solution")]])
    with pytest.raises(ValueError, match="metadata transport"):
        mt_sql_credit(mask.float(), mask, [0])
    for invalid in ([0, 0], [1, 2], [1, 0] * 6):
        with pytest.raises(ValueError):
            assistant_spans(torch.tensor(invalid))


def test_step_priority_and_void():
    def event(status, **kw):
        return dict(
            {"status": status, "valid_call": True, "repeated": False, "recovered": False}, **kw
        )

    turns = turns_from_trace(
        [event("ERROR"), event("OK", recovered=True), event("OK", repeated=True), event("ERROR")],
        "<solution>SELECT 1</solution>",
    )
    assert [t.step for t in turns] == [0, 0.05, -0.05, -0.05, 0]
    assert turns_from_trace([event("OK"), event("EMPTY RESULT")], "oops") == [
        Turn("tool", 0.03),
        Turn("tool"),
        Turn("void"),
    ]
    assert turns_from_trace([event("ERROR", valid_call=False)], "")[0].kind == "void"


def test_discount_exploration_mean_and_void_gradient():
    # Independent role sequence, including padding and a void assistant span.
    roles = ["assistant", "tool", "observation", "assistant", "padding"]
    mask = torch.tensor([[int(r == "assistant") for r in roles]] * 2)
    rewards = torch.zeros(2, 5)
    rewards[0, 3] = 1
    turns = [[Turn("void"), Turn("solution")], [Turn("tool", -0.05), Turn("void")]]
    adv, returns = mt_sql_credit(rewards, mask, [3, 3], turn_records=turns)
    # Only exploration signals enter the step mean, here -0.05.
    torch.testing.assert_close(
        adv, torch.tensor([[0.0, 0.0, 0.0, 0.51, 0.0], [-0.45, 0.0, 0.0, -0.49, 0.0]])
    )
    assert torch.equal(adv, returns)
    logp = torch.zeros_like(adv, requires_grad=True)
    (-(logp.exp() * adv).sum()).backward()
    assert torch.count_nonzero(logp.grad[mask == 0]) == 0
    assert logp.grad[0, 0] == 0 and logp.grad[1, 3] > 0
    assert logp.grad[0, 3] < 0


def test_no_step_farming_reverses_outcomes():
    for fail_len, success_len, center in product(range(1, 6), range(1, 6), [-0.05, 0.0, 0.05]):
        failed = [Turn("tool", 0.05)] * (fail_len - 1) + [Turn("solution")]
        success = [Turn("tool", -0.05)] * (success_len - 1) + [Turn("solution")]
        assert aggregate_score(0.0, failed, group_step=center) < aggregate_score(
            1.0, success, group_step=center
        )
    with pytest.raises(ValueError):
        Turn("tool", 1.0)


def test_dr_grpo_limit_multiple_groups_and_masks():
    mask = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 0], [1, 0, 1, 1], [1, 1, 1, 1], [0, 1, 0, 0]])
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    rewards[0, 3], rewards[1, 0], rewards[2, 3], rewards[3, 3], rewards[4, 1] = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    index = ["a", "b", "a", "b", "single"]
    turns = [
        [Turn("tool", 0.03)] * (len(assistant_spans(row)) - 1) + [Turn("solution")] for row in mask
    ]
    adv, ret = mt_sql_credit(rewards, mask, index, {"gamma": 1.0, "lam": 0.0}, turn_records=turns)
    expected = torch.tensor([0.5, 0.0, -0.5, 0.0, 1.0]).unsqueeze(1) * mask
    assert (adv - expected).abs().max().item() < 1e-6
    assert torch.equal(ret, adv)
    assert zero_var_group_ratio(rewards.sum(-1), index) == pytest.approx(2 / 3)


def test_dr_grpo_against_inspected_source_when_available():
    """Default offline reference plus a hash-pinned source comparison on paired."""
    import ast
    import hashlib
    import os
    from collections import defaultdict
    from pathlib import Path

    import numpy as np

    source = os.environ.get("VERL_CORE_ALGOS_SOURCE")
    generator = torch.Generator(device="cpu").manual_seed(42)
    index = np.repeat(np.arange(8), 8)
    mask = torch.randint(0, 2, (64, 8), generator=generator)
    mask[:, -1] = 1
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    rewards[:, -1] = torch.tensor([-0.2, 0.0, 1.0])[torch.randint(3, (64,), generator=generator)]
    turns = [
        [Turn("tool", -0.05)] * (len(assistant_spans(row)) - 1) + [Turn("solution")] for row in mask
    ]
    adv, ret = mt_sql_credit(rewards, mask, index, {"gamma": 1.0, "lam": 0.0}, turn_records=turns)
    scores = rewards.sum(-1).reshape(8, 8)
    expected = (scores - scores.mean(-1, keepdim=True)).reshape(-1, 1) * mask
    assert (adv - expected).abs().max().item() < 1e-6 and torch.equal(adv, ret)
    if source:
        raw = Path(source).read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "a54b6d812db4441e8b0989ae69d2c46b0a0a7b584296f73d8316f264462c37cb"
        ):
            raise ValueError("veRL source changed, check VERL_COMPAT.md before running it")
        # Load just the original CPU math, with no package initialization or Ray.
        [fn] = [
            n
            for n in ast.parse(raw).body
            if isinstance(n, ast.FunctionDef) and n.name == "compute_grpo_outcome_advantage"
        ]
        fn.decorator_list = []
        scope = {"torch": torch, "np": np, "defaultdict": defaultdict}
        import __future__

        code = compile(
            ast.Module([fn], type_ignores=[]),
            source,
            "exec",
            flags=__future__.annotations.compiler_flag,
        )
        exec(code, scope)
        native = scope[fn.name](rewards, mask, index, norm_adv_by_std_in_grpo=False)
        error = max((a - b).abs().max().item() for a, b in zip((adv, ret), native, strict=True))
        print(f"veRL Dr. GRPO raw function: batch=64 groups=8 max_abs_error={error}")
        assert error < 1e-6
