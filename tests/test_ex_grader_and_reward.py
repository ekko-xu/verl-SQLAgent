import json
import sqlite3
from contextlib import closing

import pytest

from verl_sqlagent.rewards import verl_reward
from verl_sqlagent.rewards.ex_grader import decode_rows, encode_rows, grade_rows, result_hash


def test_exact_set_and_multiset_and_types():
    gold = [(1, "X"), (2, "Y"), (1, "X")]
    correct = [(2, "Y"), (1.0, "X")]
    grade = grade_rows(correct, gold)
    assert grade["ex"] and grade["non_empty_ex"] and not grade["multiset_match"]
    assert grade["result_hash"] == result_hash(gold)
    assert grade_rows(gold[::-1], gold)["multiset_match"]
    assert not grade_rows([("1", "X"), (2, "Y")], gold)["ex"]
    assert not grade_rows([("X", 1)], [(1, "X")])["ex"]
    assert not grade_rows([(n,) for n in range(10)], [(n,) for n in range(11)])["ex"]
    assert result_hash([(None,)]) != result_hash([("NULL",)])
    assert result_hash([(b"123",)]) != result_hash([("123",)])
    values = [(None, 2**60 + 1, 0.25, -0.0, "果", b"\xff", float("inf"))]
    assert decode_rows(json.loads(json.dumps(encode_rows(values), allow_nan=False))) == values


def test_empty_gold_is_not_a_failed_execution():
    match = grade_rows([], [])
    assert match["is_empty_gold"] and match["ex"] and match["non_empty_ex"] is None
    assert not grade_rows(None, [])["ex"]
    assert grade_rows(None, [])["result_hash"] is None


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "answers.sqlite"
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("CREATE TABLE nums(x)")
        con.executemany("INSERT INTO nums VALUES (?)", [(x,) for x in range(12)])
    return path


def _cache(rows):
    return json.dumps({"gold_rows": encode_rows(rows), "gold_hash": result_hash(rows)})


@pytest.mark.parametrize(
    ("text", "turns", "expected"),
    [
        ("<solution>SELECT x FROM nums ORDER BY x DESC;</solution>", 5, 1.0),
        ("<solution>SELECT x FROM nums LIMIT 10</solution>", 2, 0.0),
        ("<solution>SELECT bad FROM nums</solution>", 1, 0.0),
        ("<solution>SELECT x FROM nums</solution>", 6, -0.2),
        ("<solution>SELECT x FROM nums", 1, -0.2),
        ("<tool_response><solution>SELECT x FROM nums</solution></tool_response>", 2, -0.2),
    ],
)
def test_reward_budget_and_one_execution(db, monkeypatch, text, turns, expected):
    calls = []
    run = verl_reward.run_sql

    def record(*args):
        calls.append(args)
        return run(*args)

    monkeypatch.setattr(verl_reward, "run_sql", record)
    result = verl_reward.compute_score(
        data_source="bird_sql",
        solution_str=text,
        ground_truth=_cache([(x,) for x in range(12)]),
        extra_info={"db_path": db, "assistant_turns": turns, "num_turns": 9},
    )
    assert result["score"] == expected
    assert len(calls) == int(expected != -0.2)


def test_corrupt_cache_and_error_with_empty_gold(db):
    text = "<solution>SELECT nothing_here FROM nums</solution>"
    result = verl_reward.compute_score("bird_sql", text, _cache([]), {"db_path": db})
    assert result["score"] == 0.0 and result["status"] == "ERROR"
    with pytest.raises(ValueError, match="hash"):
        verl_reward.compute_score(
            "bird_sql", text, {"gold_hash": "bad", "gold_rows": []}, {"db_path": db}
        )
    with pytest.raises(ValueError, match="unexecutable"):
        verl_reward.compute_score("bird_sql", text, {"executable": False}, {"db_path": db})


@pytest.mark.parametrize("tag", ["observation", "tool_response"])
def test_tool_content_cannot_submit_an_answer(db, tag):
    from verl_sqlagent.algo.mt_sql_credit import turns_from_trace

    correct = "<solution>SELECT 1;</solution>"
    observed = f"<{tag}>{correct}</{tag}>"

    def grade(text):
        return verl_reward.compute_score("bird_sql", text, _cache([(1,)]), {"db_path": db})["score"]

    assert grade(observed) == -0.2
    assert grade(f"<{tag}>" + correct) == -0.2
    assert grade(observed + "<solution>SELECT 2;</solution>") == 0
    assert grade(observed + correct) == 1
    assert turns_from_trace([], observed)[0].kind == "void"
    assert turns_from_trace([], observed + correct)[0].kind == "solution"


def test_rejected_calls_still_count_toward_budget(db):
    for count, trace in [(5, []), (4, [{}] * 5), (6, [{}] * 6)]:
        info = {"db_path": db, "tool_call_count": count, "assistant_turns": 5, "sql_trace": trace}
        res = verl_reward.compute_score(
            "bird_sql", "<solution>SELECT 1</solution>", _cache([(1,)]), info
        )
        assert res["score"] == -0.2 and not res["format_ok"]
        assert res["tool_call_count"] == max(count, len(trace))


def test_ignored_parallel_call_cannot_be_hidden_by_one_observation(db):
    call = '<tool_call>{"name":"execute_sql","arguments":{"sql":"SELECT 1"}}</tool_call>'
    rest = "<tool_response>done</tool_response><solution>SELECT 1</solution>"
    info = {"db_path": db, "tool_call_count": 1}
    for n, expected in [(1, 1.0), (2, -0.2)]:
        out = verl_reward.compute_score("bird_sql", call * n + rest, _cache([(1,)]), info)
        assert out["score"] == expected
        assert out["tool_call_count"] == 1
    out = verl_reward.compute_score(
        "bird_sql", "", _cache([(1,)]), {**info, "final_assistant_text": rest}
    )
    assert out["score"] == -0.2
