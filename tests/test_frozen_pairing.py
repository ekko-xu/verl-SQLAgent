import pytest

from verl_sqlagent.eval.pairing import compare, paired_columns


def test_pairs_all_columns_by_db_and_question_even_if_order_differs():
    a = {("x", 1): 1, ("y", 1): 0, ("y", 2): 1}
    reverse = dict(reversed(list(a.items())))
    r = paired_columns({"0a": a, "0b": reverse, "2": dict.fromkeys(a, 1)})
    assert (r["databases"], r["n"]) == (2, 3)
    assert r["intervals"]["0b-0a"] == {"estimate": 0.0, "ci95": [0.0, 0.0]}
    assert r["intervals"]["2-0b"] == {"estimate": 1 / 3, "ci95": [0.0, 0.5]}
    with pytest.raises(ValueError, match="same questions"):
        paired_columns({"0a": a, "2": {("x", 1): 0}})
    with pytest.raises(ValueError, match="outcomes"):
        paired_columns({"2": {("x", 1): -0.2}})


def test_gold_failures_and_empty_sets_are_distinct():
    scores = {
        ("x", 1): [
            dict(
                ex=False,
                executable=False,
                is_empty_gold=None,
                difficulty="simple",
                status="INVALID",
            )
        ],
        ("x", 2): [
            dict(
                ex=True,
                executable=True,
                is_empty_gold=True,
                difficulty="moderate",
                status="EMPTY RESULT",
            )
        ],
        ("y", 2): [
            dict(
                ex=False,
                executable=True,
                is_empty_gold=False,
                difficulty="challenging",
                status="ERROR",
            )
        ],
    }
    r = compare({"0a": scores, "0b": scores}, "test_bird")
    assert r["unexecutable"] == r["empty_gold"] == 1
    assert [r["rates"][key]["n"] for key in ("all", "executable", "non_empty")] == [3, 2, 1]
    assert [
        r["rates"][key]["intervals"]["0b"]["estimate"] for key in ("all", "executable", "non_empty")
    ] == [1 / 3, 0.5, 0]
    assert sum(r["rates"][key]["n"] for key in ("simple", "moderate", "challenging")) == 3
    other = {**scores, ("x", 2): [{**scores["x", 2][0], "difficulty": "simple"}]}
    with pytest.raises(ValueError, match="denominator"):
        compare({"0a": scores, "2": other}, "test_bird")
