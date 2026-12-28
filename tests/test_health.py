import json

import pytest

from verl_sqlagent.rl.health import classify_groups, progress, utilization


def test_telemetry_includes_idle_and_reports_missing_samples():
    samples = [[2.0, {"0": 13}, 0], [3.0, {"0": 17}, 95], [8.0, {"0": 16}, 100]]
    data = utilization(samples, 1, 10)
    assert data["mean_sampled_busy_pct"] == 65 and data["peak_mib"] == 17
    assert data["median_busy_pct"] == 95 and data["max_sample_gap_s"] == 5
    assert utilization(samples, 3, 10)["samples"] == 2
    with pytest.raises(ValueError):
        utilization(samples[::-1], 1, 10)
    with pytest.raises(ValueError):
        utilization([[2.0, {"1": 13}, 0]], 1, 10)
    with pytest.raises(ValueError):
        utilization(samples, 4, 5)


def test_constant_ex_can_still_have_a_format_penalty():
    step = {
        "step": 1,
        "sequences": 16,
        "order": ["q", "r"],
        "active_groups": 2,
        "mixed_ex_group_ratio": 0.5,
        "wall_s": 100,
        "timing": {"gen": 75},
        "effective": True,
        "valid_tokens": 500,
    }
    info = progress([step, {**step, "step": 2, "active_groups": 0, "mixed_ex_group_ratio": 0}])
    assert info["groups_differing_only_by_format_penalty"] == 1
    assert info["zero_var_group_ratio"] == 0.5 and info["uniform_ex_ratio"] == 0.75
    assert info["timing_totals_s"]["gen"] == 150
    assert info["steps_no_reward_spread"] == [2] and info["no_weight_update"] == []
    with pytest.raises(ValueError):
        progress([{**step, "step": 2}])
    with pytest.raises(ValueError):
        progress([{**step, "active_groups": 0}])


def test_observed_group_classes(tmp_path):
    cases = [[1.0] * 8, [0.0] * 8, [-0.2] * 8, [0.0, -0.2] * 4, [0.0, 1.0] * 4, [-0.2, 1.0] * 4]
    data = [{"sample": i, "outcome": r} for i, s in enumerate(cases) for r in s]
    (tmp_path / "outcomes-1.json").write_text(json.dumps(data))
    assert classify_groups(tmp_path, [{"step": 1, "order": list(range(6))}]) == dict(
        all_correct=1, all_valid_wrong=1, all_invalid=1, mixed_ex=2, format_only=1
    )
