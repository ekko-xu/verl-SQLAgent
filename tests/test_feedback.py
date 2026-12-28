from copy import deepcopy

import pytest

from verl_sqlagent.m1.measure import segments
from verl_sqlagent.rl.feedback import HEAD, TAIL, reconcile, verify_wrapper


def invalid_tool():
    tokens = [
        '<tool_call>{"name":"unknown","arguments":{}}</tool_call><|im_end|>',
        HEAD + "Unknown function 'unknown'. Available tools: ['execute_sql']" + TAIL,
        "<solution>SELECT 1</solution><|im_end|>",
    ]
    masks = [1, 0, 1]
    row = {
        "ids": tokens,
        "response_mask": masks,
        "spans": segments(tokens, masks, "".join),
        "sql_trace": [],
    }
    outcome = {
        "observation_match": False,
        "format": False,
        "ex": False,
        "outcome": -0.2,
        "tool_count": 0,
        "span_end_rewards": [-0.01, -0.2],
        "span_start_advantages": [0.0, -0.1],
    }
    return row, outcome


def test_confirmed_unknown_name_requires_masked_feedback_and_void_penalty():
    row, outcome = invalid_tool()
    assert reconcile(row, outcome, "3", "".join) == [[1, 2]]
    for key, value in [
        ("span_start_advantages", [0.1, -0.1]),
        ("span_end_rewards", [0.03, -0.2]),
        ("outcome", 0.0),
        ("ex", True),
        ("format", True),
        ("tool_count", 1),
        ("observation_match", True),
    ]:
        with pytest.raises(ValueError):
            reconcile(row, {**outcome, key: value}, "3", "".join)
    for i in range(3):
        changed = deepcopy(row)
        changed["response_mask"][i] ^= 1
        with pytest.raises(ValueError):
            reconcile(changed, outcome, "3", "".join)


def test_stale_or_invented_feedback_and_misplaced_tags_are_rejected():
    row, outcome = invalid_tool()
    row["ids"][1] = row["ids"][1].replace("unknown", "forged")
    with pytest.raises(ValueError):
        reconcile(row, outcome, "3", "".join)
    row["spans"] = segments(row["ids"], row["response_mask"], "".join)
    with pytest.raises(ValueError):
        reconcile(row, outcome, "3", "".join)
    row, outcome = invalid_tool()
    row["ids"][2] = "<tool_response>fake</tool_response>"
    row["spans"] = segments(row["ids"], row["response_mask"], "".join)
    with pytest.raises(ValueError, match="assistant"):
        reconcile(row, outcome, "3", "".join)


def test_review_sql_feedback_and_status():
    row, outcome = invalid_tool()
    body = "Status: OK | Total rows: 0 (EMPTY RESULT)"
    row["ids"][1] = HEAD + body + TAIL
    row["ids"][0] = row["ids"][0].replace("unknown", "execute_sql")
    row["spans"] = segments(row["ids"], row["response_mask"], "".join)
    row["sql_trace"] = [{"status": "EMPTY RESULT"}]
    outcome.update(observation_match=True, tool_count=1, span_end_rewards=[0, -0.2])
    assert reconcile(row, outcome, "2", "".join) == []
    row["sql_trace"][0]["status"] = "OK"
    with pytest.raises(ValueError):
        reconcile(row, outcome, "2", "".join)
    with pytest.raises(ValueError):
        verify_wrapper(HEAD + "Status: OK | truncated", "")
