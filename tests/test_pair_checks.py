import copy

import pytest

from verl_sqlagent.rl.pair_checks import TREATMENT, compare_configs


def nested(side):
    cfg = {
        "train": {"G": 8, "seed": 42, "files": ["train.parquet"]},
        "trainer": {"experiment_name": str(side)},
    }
    for k, values in TREATMENT.items():
        parts = k.split(".")
        parent = cfg
        for key in parts[:-1]:
            parent = parent.setdefault(key, {})
        parent[parts[-1]] = values[side]
    return cfg


def test_credit_arms_allow_only_the_declared_differences():
    a, b = nested(0), nested(1)
    result = compare_configs(a, b)
    assert result["identical_fields"] == 3 and len(result["shared_sha256"]) == 64
    assert (
        result["shared_sha256"]
        == compare_configs(copy.deepcopy(a), copy.deepcopy(b))["shared_sha256"]
    )
    for k, x in [("seed", 0), ("G", 4), ("files", ["test.parquet"]), ("G", 8.0)]:
        other = copy.deepcopy(b)
        other["train"][k] = x
        with pytest.raises(ValueError, match="control"):
            compare_configs(a, other)
    b["algorithm"]["gamma"] = 0.99
    with pytest.raises(ValueError, match="credit ablation"):
        compare_configs(a, b)
    b["added"] = True
    with pytest.raises(ValueError, match="keys"):
        compare_configs(a, b)
