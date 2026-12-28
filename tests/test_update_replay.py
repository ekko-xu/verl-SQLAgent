import pytest

from verl_sqlagent.rl.replay import verify_dr_group


def test_replay_includes_penalties_and_all_assistant_spans():
    rewards = [1.0, 0.0, -0.2, 1.0, 1.0, 0.0, 1.0, 0.0]
    rows = [
        {"uid": "u", "outcome": r, "n_turns": n, "span_start_advantages": [r - 0.475] * n}
        for n, r in zip([1, 2, 3, 4, 5, 4, 3, 2], rewards, strict=True)
    ]
    assert verify_dr_group(rows) < 1e-7
    with pytest.raises(ValueError, match="G=8"):
        verify_dr_group(rows[1:])
    with pytest.raises(ValueError, match="G=8"):
        verify_dr_group([*rows[:-1], {**rows[-1], "uid": "v"}])
    rows[4]["span_start_advantages"][3] += 0.002
    with pytest.raises(ValueError, match="mismatch"):
        verify_dr_group(rows)


def test_replay_zero_variance():
    row = {"uid": "a", "outcome": -0.2, "n_turns": 1, "span_start_advantages": [0.0]}
    assert verify_dr_group([row] * 8) == 0.0
    row["span_start_advantages"] = []
    with pytest.raises(ValueError, match="missing"):
        verify_dr_group([row] * 8)


def test_no_credit_for_earlier_skipped_call():
    from verl_sqlagent.rl.replay import call_audit

    trace = {
        "sql_trace": [{}],
        "spans": [
            {"mask": 1, "text": "<tool_call>hi</tool_call><tool_call>bad</tool_call>"},
            {"mask": 0, "text": "<tool_response> <tool_call> </tool_response>"},
            {"mask": 1, "text": "<solution>SELECT 1</solution>"},
        ],
    }
    assert call_audit(trace, {"tool_count": 1, "format": False, "outcome": -0.2}) == (1, 1)
    with pytest.raises(ValueError, match="credit"):
        call_audit(trace, {"tool_count": 1, "format": True, "outcome": 1.0})
    trace["spans"][0]["text"] = "<tool_call>hi</tool_call>"
    assert call_audit(trace, {"tool_count": 1, "format": True, "outcome": 1.0}) == (0, 0)
