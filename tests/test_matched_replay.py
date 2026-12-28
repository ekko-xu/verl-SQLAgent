import json

import pytest

from verl_sqlagent.rl.matched import credit_receipt, val_scores


def test_training_or_duplicate_keys_cannot_enter_val_comparison():
    record = {"sql_key": json.dumps(["val", "held", "12", 99]), "ex": 1}
    assert val_scores([record]) == {("held", "12"): 1}
    with pytest.raises(ValueError):
        val_scores([record, dict(record)])
    for split in ["train", "test_bird", "test_spider", "test_spider_real"]:
        with pytest.raises(ValueError):
            val_scores([{**record, "sql_key": json.dumps([split, "held", "12", 99])}])


def test_credit_receipt_distinguishes_intermediate_void_and_terminal_void():
    proof = {
        "max_advantage_error": 1.0e-8,
        "void_turns": 2,
        "explorations": 2,
        "signal_0.03": 1,
        "signal_0.0": 1,
    }
    signal = {
        "counts": {"observations": 6, "void": 4},
        "signals": {"0.03": 2, "-0.01": 2, "0.0": 2},
    }
    series = [{"credit_proof": proof}] * 2
    receipt = credit_receipt(series, signal)
    assert receipt["explorations"] == receipt["void_turns"] == 4
    assert receipt["codes"] == {"0.03": 2, "0.0": 2}
    for key, val in [
        ("max_advantage_error", 1.0e-6),
        ("max_advantage_error", float("nan")),
        ("signal_0.03", 0),
        ("void_turns", 1),
        ("explorations", 3),
    ]:
        with pytest.raises(ValueError):
            credit_receipt([series[0], {"credit_proof": {**proof, key: val}}], signal)
    signal["signals"]["-0.01"] = 1
    with pytest.raises(ValueError):
        credit_receipt(series, signal)
