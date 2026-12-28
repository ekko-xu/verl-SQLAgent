import json

import pytest

from verl_sqlagent.eval.frozen_run import clean_input, profile, resume
from verl_sqlagent.m1 import runtime
from verl_sqlagent.m1.gates import design, evidence_matches
from verl_sqlagent.rewards.verl_reward import compute_score


@pytest.mark.parametrize("sec,updates,n_prompts", [(120, 120, 4), (121, 80, 4), (333.58, 80, 2)])
def test_gate_budget_requires_two_real_updates(sec, updates, n_prompts):
    smoke = {
        "pass": True,
        "checks": dict.fromkeys(
            ["two_steps_oom_free", "adapter", "observation_mask", "zero_gradient", "logp"], True
        ),
        "effective_steps": 2,
        "steps": [
            {"step": i, "wall_s": sec, "lora_changed": True, "sequences": 32} for i in (1, 2)
        ],
        "masked_tokens": 10,
        "max_masked_gradient": 0,
        "max_assistant_gradient": 1,
        "mean_abs_logp_delta": 0.014999,
    }
    d = design(smoke)
    assert (d["updates"], d["prompts_per_step"], d["G"], d["val_and_save_every"]) == (
        updates,
        n_prompts,
        8,
        20,
    )
    for patch in (
        {"mean_abs_logp_delta": 0.015},
        {"max_masked_gradient": 1e-10},
        {"effective_steps": 1},
    ):
        with pytest.raises(ValueError):
            design({**smoke, **patch})


def test_evidence_matches_only_actual_events():
    row = {
        "index": 2,
        "draw": 3,
        "ids": [91, 12, 13, 6],
        "mask": [1, 0, 0, 1],
        "spans": [
            {"start": 0, "end": 1, "mask": 1},
            {"start": 1, "end": 3, "mask": 0},
            {"start": 3, "end": 4, "mask": 1},
        ],
        "ex": True,
        "result_hash": "correct",
        "events": [{"new_tokens": 1}, {"new_tokens": 1}],
        "trace": [{}],
        "tool_call_count": 1,
        "sampling": {"seed": 63, "temperature": 0.8, "top_p": 0.95},
    }
    q = {"executable": True, "gold_hash": "correct"}
    assert evidence_matches(row, q)
    for changes in [
        {"draw": 4},
        {"mask": [1, 1, 0, 1]},
        {"ex": False},
        {"tool_call_count": 0},
        {"events": [{"new_tokens": 4}]},
    ]:
        assert not evidence_matches({**row, **changes}, q)


def test_gold_failure_never_counted_as_empty_or_correct(tmp_path):
    db = tmp_path / "eval.sqlite"
    db.touch()
    ground = {"executable": False, "gold_rows": None, "gold_hash": None}
    response = "<solution>SELECT 1 WHERE 0</solution>"
    with pytest.raises(ValueError):
        compute_score("bird_sql", response, ground, {"db_path": str(db), "evaluation_only": True})
    r = compute_score("test_bird", response, ground, {"db_path": str(db), "evaluation_only": True})
    assert r["status"] == "EMPTY RESULT" and r["result_hash"]
    assert r["score"] == 0.0 and not r["ex"] and r["is_empty_gold"] is None


def test_public_prompt_never_contains_reference():
    from verl_sqlagent.data.prompt_budget import MULTI

    q = {
        "content": MULTI + "Question: hi",
        "db_path": "/tmp/fake",
        "gold_sql": "SECRET",
        "gold_rows": "PRIVATE",
    }
    for multi in (False, True):
        messages, tool = clean_input(q, multi)
        assert bool(tool) == multi
        assert "SECRET" not in str(messages) and "PRIVATE" not in str(messages)
        assert (
            "execute_sql" in messages[0]["content"]
            if multi
            else "execute_sql" not in messages[0]["content"]
        )


def test_resume_ignores_only_trailing_partial_record(tmp_path):
    p = tmp_path / "prior.jsonl"
    q = {"index": 0, "question_id": 2, "split": "test_spider", "db_id": "d"}
    previous = {**q, "draw": 0, "arm": "0b", "sampling": profile(0, 0)}
    p.write_text(json.dumps(previous) + "\n{")
    assert resume(p, [q], "0b", {(0, 0)}) == {(0, 0): previous}
    with pytest.raises(ValueError):
        resume(p, [q], "0a", {(0, 0)})
    with pytest.raises(ValueError):
        resume(p, [q], "0b", {(0, 1)})


def test_never_open_later_stages_on_paired(monkeypatch):
    monkeypatch.setattr(runtime, "SINGLE", False)
    with pytest.raises(RuntimeError, match="SINGLE"), runtime.project_devices("baseline", extra={}):
        pytest.fail("must not acquire devices")
