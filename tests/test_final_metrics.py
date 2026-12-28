import pytest

from verl_sqlagent.eval.final_metrics import behavior, counterfactual, ratios, sampled, sampling
from verl_sqlagent.eval.pairing import paired_columns


def test_cluster_intervals_and_missing_condition_are_distinct():
    questions = {("a", 1): 1, ("b", 2): 0, ("a", 3): 1}
    paired = {"a": questions, "b": dict.fromkeys(questions, 1)}
    rate = ratios({a: {k: (v, 1) for k, v in rows.items()} for a, rows in paired.items()})
    reference = paired_columns(paired)
    for key, raw in reference["intervals"].items():
        assert rate["intervals"][key]["estimate"] == pytest.approx(
            raw["estimate"], abs=1e-12, rel=0
        )
        assert rate["intervals"][key]["ci95"] == pytest.approx(raw["ci95"], abs=1e-12, rel=0)
    z = ratios(
        {"a": {("x", 1): (0, 0), ("y", 1): (0, 0)}, "b": {("x", 1): (0, 0), ("y", 1): (1, 1)}}
    )
    assert z["intervals"]["a"]["estimate"] is None
    assert z["intervals"]["b-a"]["valid_draws"] == 0
    assert 14000 < z["intervals"]["b"]["valid_draws"] < 16000
    assert z["intervals"]["b"]["ci95"] == [1, 1]
    with pytest.raises(ValueError):
        ratios({"a": {("x", 1): (1, 1)}, "b": {("y", 1): (1, 1)}})


def greedy(status, ex):
    trace = [{"status": s, "repeated": i > 0} for i, s in enumerate(status)]
    return [
        dict(
            trace=trace,
            ex=ex,
            events=[{"new_tokens": 5}] * (len(trace) + 1),
            grade_ms=4,
            compliant=True,
            format_ok=True,
        )
    ]


def test_recovery_matrix_denominators_and_paired_gaps():
    data = {
        ("db", 1): greedy(["ERROR", "OK"], True),
        ("db", 2): greedy(["ERROR"], False),
        ("db", 3): greedy([], True),
        ("db", 4): greedy(["EMPTY RESULT"], True),
    }
    output = behavior({"0a": {k: greedy([], False) for k in data}, "2": data})
    z = output["arms"]["2"]
    assert z["error_to_pass"] == 0.5 and z["empty_to_pass"] == 1
    assert z["repeat_rate"] == 0.25 and z["mean_turns"] == 2
    assert z["first_error_rate"] == 2 / 3
    assert output["metrics"]["mean_tool_calls"]["intervals"]["2"]["estimate"] == 1
    assert output["metrics"]["error_to_pass"]["intervals"]["0a"]["estimate"] is None
    assert output["metrics"]["used_tool"]["intervals"]["2-0a"]["estimate"] == 0.75


def test_sampling_tie_uses_seed_order_and_invalid_votes_do_not_count():
    votes = [None, "wrong", "right", None, "right", "wrong", None, None]
    group = [
        dict(
            result_hash=x,
            ex=x == "right",
            draw=i + 1,
            compliant=bool(x),
            db_id="d",
            difficulty="simple",
            executable=True,
        )
        for i, x in enumerate(votes)
    ]
    panel = {("d", 1): group}
    out = sampling({"2": panel}, {"2": {("d", 1): [{"ex": False}]}})
    assert out["counts"]["2"] == {
        "correct_draws": 2,
        "any_correct": 1,
        "vote_correct": 0,
        "ties": 1,
        "no_vote": 0,
    }
    assert out["within_arm"]["2"]["intervals"]["pass8-pass1"]["estimate"] == 0.75
    assert out["within_arm"]["2"]["intervals"]["vote8-pass1"]["estimate"] == -0.25
    with pytest.raises(ValueError, match="draws"):
        sampled(group[::-1])
    invalid = sampled([{**s, "ex": False, "result_hash": None} for s in group])
    assert invalid["no_vote"] and not invalid["vote8"]


def test_perturbation_keeps_failed_gold_out_and_distinguishes_no_support():
    records = []
    for i, (x, y, changed) in enumerate(
        [(1, 1, True), (1, 0, False), (0, 1, True), (0, None, None)]
    ):
        records.append(
            dict(
                db_id="suite",
                question_id=i,
                gold_status="OK" if y is not None else "ERROR",
                original_available=True,
                difficulty="simple",
                changed=changed,
                arms={"2": {"ex": x, "new_ex": y}},
            )
        )
    out = counterfactual(records, ["2"])
    assert out["n"] == 4 and out["evaluable"] == 3 and out["changed"] == 2
    assert out["metrics"]["retention"]["intervals"]["2"]["estimate"] == 0.5
    assert out["metrics"]["on_changed_retention"]["intervals"]["2"]["estimate"] == 1
    assert out["metrics"]["after"]["intervals"]["2"]["estimate"] == 2 / 3
    assert out["metrics"]["change"]["intervals"]["2"]["estimate"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        counterfactual(records * 2, ["2"])
