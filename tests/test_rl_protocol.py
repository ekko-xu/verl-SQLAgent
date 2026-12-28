import json

import pytest
import torch

from verl_sqlagent.rl.adapters import canonical, expected_keys
from verl_sqlagent.rl.inputs import ordered
from verl_sqlagent.rl.metrics import check_order, selected, validation
from verl_sqlagent.rl.outcome import compute_score
from verl_sqlagent.rl.verify import baseline_receipt


def test_native_lora_keys_cannot_hide_dense_checkpoint():
    assert len(expected_keys(36)) == 504
    state = {
        key.replace(".weight", ".default.weight"): torch.ones(
            (32, 6) if ".lora_A." in key else (6, 32), dtype=torch.bfloat16
        )
        for key in expected_keys(1)
    }
    assert set(canonical(state, 1)) == expected_keys(1)
    with pytest.raises(ValueError, match="unexpected"):
        canonical({**state, "model.embed_tokens.weight": torch.ones(2)}, 1)
    with pytest.raises(ValueError, match="missing"):
        canonical(state, 2)
    with pytest.raises(ValueError, match="all LoRA"):
        canonical({k: torch.zeros_like(v) for k, v in state.items()}, 1)
    state[next(iter(state))][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        canonical(state, 1)


def test_arms_share_complete_question_order_even_when_rollouts_finish_asynchronously():
    keys = ["a", "b", "c", "d"]
    contract = {"design": {"prompts_per_step": 2, "G": 8}, "files": {"train": {"order": keys}}}
    assert check_order(["b", "a"] * 8, contract, 1) == keys[:2]
    assert check_order(["c"] * 8 + ["d"] * 8, contract, 2) == keys[2:]
    for invalid in (["a"] * 16, ["b", "d"] * 8, ["a", "b"] * 7, ["a", "b"] * 9):
        with pytest.raises(ValueError):
            check_order(invalid, contract, 1)


def test_shuffling_is_fixed_and_rejects_frozen_groups():
    rows = [
        {"extra_info": {"split": "train", "index": i, "db_id": "d", "question_id": i}}
        for i in range(8)
    ]
    shuffled = ordered(rows, 42)
    assert shuffled != rows and shuffled == ordered(rows, 42)
    rows[0]["extra_info"]["split"] = "test_bird"
    with pytest.raises(ValueError):
        ordered(rows, 42)
    with pytest.raises(ValueError):
        compute_score("bird_sql", "<solution>SELECT 1</solution>", {}, rows[0]["extra_info"])


def test_val_only_selection_and_earliest_tie(tmp_path):
    val = tmp_path / "validation"
    val.mkdir()

    def inputs(step, correct):
        data = [
            {
                "sql_key": str(i),
                "step": step,
                "ex": i < correct,
                "score": 1 if i < correct else -0.2,
                "format_ok": i < correct,
                "tool_call_count": 1,
            }
            for i in range(200)
        ]
        (val / f"{step}.jsonl").write_text("".join(json.dumps(q) + "\n" for q in data[::-1]))
        return data

    contract = {"files": {"val-200": {"order": [str(i) for i in range(200)]}}}
    stats = []
    for step, correct in ((20, 49), (40, 80), (60, 80), (80, 69)):
        inputs(step, correct)
        stats.append(validation(tmp_path, step, contract, correct / 200))
    assert selected(stats[::-1])["step"] == 40
    with pytest.raises(ValueError, match="logged"):
        validation(tmp_path, 20, contract, 0.2)
    with pytest.raises(ValueError, match="denominator"):
        selected([{**stats[0], "n": 199}])
    data = inputs(20, 49)
    data[-1]["sql_key"] = "9"
    (val / "20.jsonl").write_text("".join(json.dumps(q) + "\n" for q in data))
    with pytest.raises(ValueError, match="duplicated"):
        validation(tmp_path, 20, contract, 0.245)


def test_no_training_without_baseline_inventory(tmp_path):
    with pytest.raises(ValueError):
        baseline_receipt(tmp_path)
