from itertools import product

import numpy as np
import pytest
import torch

from verl_sqlagent.algo.mt_sql_credit import Turn, aggregate_score, mt_sql_credit
from verl_sqlagent.algo.transport import VOID, decode, encode, estimate, markers, observation_layout


def event(status, repeat=False, recovery=False, valid=True):
    return dict(status=status, repeated=repeat, recovered=recovery, valid_call=valid)


def test_raw_status_not_observation_cells_or_sql_text():
    def wrapped(text):
        return "\n<|im_start|>user\n<tool_response>\n" + text + "\n</tool_response>"

    layout = observation_layout(
        [
            wrapped(x)
            for x in (
                "Status: OK | Total rows: 0 (EMPTY RESULT)",
                "Status: OK | Total rows: 3\nStatus: ERROR | some data",
                "Unknown function 'execute'. Available tools: ['execute_sql']",
                "Status: ERROR | incorrect syntax",
            )
        ]
    )
    assert layout == ["EMPTY RESULT", "OK", None, "ERROR"]
    trace = [event("EMPTY RESULT"), event("OK", recovery=True), event("ERROR")]
    assert markers(trace, layout, 1) == [0, 0.05, VOID, -0.05]
    with pytest.raises(ValueError, match="disagree"):
        markers(trace, ["OK"], 1)
    with pytest.raises(ValueError, match="boundary"):
        observation_layout(["Status: OK "])
    with pytest.raises(ValueError, match="identify"):
        observation_layout([wrapped("42")])


def test_repeats_unfixed_errors_and_last_truncated_tool():
    log = [event("OK"), event("OK", repeat=True), event("ERROR"), event("OK", recovery=True)]
    assert markers(log, [e["status"] for e in log], 1) == [0.03, -0.05, 0, 0.05]
    assert markers(log, ["OK", "OK", "ERROR"], -0.2) == [0.03, -0.05, -0.05]
    with pytest.raises(ValueError, match="trailing"):
        markers(log, ["OK", "OK", "ERROR"], 0)
    assert markers([event("ERROR", valid=False)], ["ERROR"], 0) == [VOID]


def test_terminal_ex_preserved_mask_and_void_filtering_in_backward():
    mask = torch.tensor([[1, 1, 0, 0, 1, 1], [1, 0, 1, 1, 0, 1]])
    end = torch.zeros_like(mask, dtype=torch.float32)
    end[0, -1] = 1.0
    encoded = torch.stack(
        [encode(mask[0], end[0], [VOID], 1.0), encode(mask[1], end[1], [-0.05, 0.03], 0)]
    )
    assert torch.equal(encoded[:, -1], end[:, -1])
    assert not encoded[~mask.bool()].count_nonzero()
    clean, records = decode(encoded, mask)
    assert torch.equal(clean, end)
    assert records == [
        [Turn("void"), Turn("solution")],
        [Turn("tool", -0.05), Turn("tool", 0.03), Turn("solution")],
    ]
    adv, ret = estimate(encoded, mask, ["g", "g"], {"gamma": 0.9, "lam": 0.2})
    expected = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.502, 0.502], [-0.413, 0.0, -0.442, -0.442, 0.0, -0.498]]
    )
    torch.testing.assert_close(adv, expected)
    torch.testing.assert_close(adv, ret)
    lp = torch.zeros_like(adv, requires_grad=True)
    (-(lp.exp() * adv).sum()).backward()
    assert not lp.grad[mask == 0].count_nonzero()
    assert not lp.grad[0, :2].count_nonzero()
    assert lp.grad[0, -1] < 0 and lp.grad[1, -1] > 0


def test_runtime_limit_matches_unnormalized_native_grpo_with_padding():
    seed = torch.Generator().manual_seed(42)
    mask = torch.tensor([[1, 1, 0, 1, 0, 0], [1, 0, 1, 0, 1, 1]] * 32)
    encoded = torch.zeros_like(mask, dtype=torch.float32)
    encoded[:, 1] = 0.03
    encoded[1::2, 1] = 0
    encoded[1::2, 0] = 0.05
    encoded[1::2, 2] = -0.05
    end = torch.tensor([3, 5] * 32)
    encoded[torch.arange(64), end] = torch.randint(2, (64,), generator=seed).float()
    raw = encoded.clone()
    group = np.repeat(np.arange(8), 8)
    clean, records = decode(encoded, mask)
    config = {"gamma": 1.0, "lam": 0.0}
    got, _ = estimate(encoded, mask, group, config)
    direct, _ = mt_sql_credit(clean, mask, group, config, turn_records=records)
    scores = clean.sum(1).view(8, 8)
    expected = (scores - scores.mean(1, keepdim=True)).reshape(-1, 1) * mask
    assert (expected - got).abs().max() < 1e-6
    assert torch.equal(got, direct) and torch.equal(encoded, raw)


def test_failure_cannot_overtake_success_even_with_maximal_steps():
    for n, m, fail, center in product(range(1, 6), range(1, 6), [-0.2, 0], [-0.05, 0, 0.05]):

        def draw(length, value, step, center=center):
            mask = torch.tensor([1, 0] * (length - 1) + [1])
            end = torch.zeros_like(mask, dtype=torch.float32)
            end[-1] = value
            coded = encode(mask, end, [step] * (length - 1), value)
            scores, turns = decode(coded.unsqueeze(0), mask.unsqueeze(0))
            assert scores.sum().item() == pytest.approx(value)
            return coded.sum().item(), aggregate_score(value, turns[0], group_step=center)

        a = draw(n, fail, 0.05)
        b = draw(m, 1, -0.05)
        assert a[0] < b[0] and a[1] < b[1]


@pytest.mark.parametrize(
    "i,value", [(0, 0.05), (2, -0.05), (5, 1), (1, 0.031), (4, 0.05), (1, float("nan"))]
)
def test_reject_unexpected_location_or_value(i, value):
    mask = torch.tensor([[1, 1, 0, 1, 1, 0]])
    encoded = torch.tensor([[0.0, 0.03, 0.0, 0.0, 1.0, 0.0]])
    encoded[0, i] = value
    with pytest.raises(ValueError):
        decode(encoded, mask)


def test_native_terminal_must_not_be_overwritten():
    with pytest.raises(ValueError, match="terminal"):
        encode(torch.ones(4), torch.zeros(4), [], 1.0)
    with pytest.raises(ValueError, match="exploration"):
        encode(torch.ones(4), torch.zeros(4), [0.03], 0.0)
    with pytest.raises(ValueError, match="assistant"):
        encode(torch.tensor([1, 1, 0]), torch.zeros(3), [], 0.0)


def test_per_step_proof_fails_on_wrong_credit_even_when_the_mask_matches():
    from verl_sqlagent.rl.credit_audit import check_credit

    trace = {
        "uid": "g",
        "response_mask": [1, 1, 0, 1],
        "spans": [
            {"mask": 1},
            {"mask": 0, "text": "<tool_response>\nStatus: OK | Total rows: 1</tool_response>"},
            {"mask": 1},
        ],
        "sql_trace": [event("OK")],
    }
    good = {
        "result": {"score": 1.0},
        "rewards": [0.0, 0.03, 0.0, 1.0],
        "advantages": [0.45, 0.45, 0.0, 0.494],
    }
    bad = {
        "result": {"score": 0.0},
        "rewards": [0.0, 0.03, 0.0, 0.0],
        "advantages": [-0.45, -0.45, 0.0, -0.506],
    }
    x = check_credit([trace, trace], [good, bad])
    assert x["explorations"] == 2 and x["max_advantage_error"] < 1e-6
    bad["advantages"][1] = 0.45
    with pytest.raises(AssertionError):
        check_credit([trace, trace], [good, bad])
