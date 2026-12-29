"""No device, Ray or veRL imports are required for the Scaled-v2 design tests."""

import copy
from datetime import datetime, timedelta, timezone

import pytest

from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.rl.inputs import ordered
from verl_sqlagent.scaled import config, plan


def stats(b2, b3, v2, v3):
    return {
        "manifest": MANIFEST,
        "greedy": {
            "test_bird": {
                "rates": {"all": {"n": 1534, "databases": 11, "correct": {"2": b2, "3": b3}}}
            }
        },
        "m3": {
            "arms": {
                a: {"summary": {"complete": True, "effective_steps": 80, "best_val_ex": v}}
                for a, v in [("2", v2), ("3", v3)]
            }
        },
    }


@pytest.mark.parametrize(
    "counts,arm",
    [
        ((31, 23, 0.2, 0.7), "2"),
        ((5, 6, 0.4, 0.3), "3"),
        ((2, 2, 0.4, 0.5), "3"),
        ((2, 2, 0.5, 0.5), "2"),
    ],
)
def test_decision(counts, arm):
    original = stats(*counts)
    frozen = copy.deepcopy(original)
    proof = plan.choose(original)
    assert proof["algorithm_arm"] == arm and proof["selection_exposed"] == ["test_bird"]
    assert frozen == original


def test_require_m4():
    data = stats(50, 40, 0.1, 0.8)
    data["m3"]["arms"]["3"]["summary"]["effective_steps"] = 79
    with pytest.raises(ValueError):
        plan.choose(data)
    data = stats(50, 40, 0.1, 0.8)
    data["greedy"]["test_bird"]["rates"]["all"]["n"] = 1533
    with pytest.raises(ValueError):
        plan.choose(data)


def test_identical_seeded_prefix_and_source_preserved(monkeypatch, tmp_path):
    pin = tmp_path / "pin"
    pin.write_text("original")
    monkeypatch.setattr(config, "PIN", pin)
    source = [
        {"extra_info": {"split": "train", "db_id": i % 60, "question_id": str(i), "index": i}}
        for i in range(5834)
    ]
    base = {
        "design": {
            "G": 8,
            "val_and_save_every": 20,
            "seed": 42,
            "prompts_per_step": 2,
            "updates": 80,
        },
        "files": {"train": {"order": ["main"], "rows": 5834}, "val-200": {"order": ["keep"]}},
    }
    before = copy.deepcopy(base)
    rows = ordered(source, plan.SEED)
    assert rows == ordered(source, 1042) and rows != ordered(source, 42)
    main = config.schedule(base, rows, "digest", 8, "3")
    fallback = config.schedule(base, rows, "digest", 4, "3")
    assert source[0]["extra_info"]["index"] == 0 and base == before
    assert main["files"]["val-200"] == before["files"]["val-200"]
    assert main["design"]["seed"] == 1042 and main["design"]["kl_loss_coef"] == 0.0015
    assert main["design"]["updates"] == 80 and fallback["design"]["updates"] == 100
    keys = main["files"]["train"]["order"]
    assert len(set(keys)) == 640 and keys[:400] == fallback["files"]["train"]["order"]
    rows[-1]["extra_info"]["split"] = "test_bird"
    with pytest.raises(ValueError):
        config.schedule(base, rows, "digest", 8, "3")


def test_extension_is_only_for_evaluation():
    early = plan.evaluation_window(plan.EXTRA_END - 1)
    assert early["before_1215_cst"] and early["extras_eligible"]
    for stamp in (plan.EXTRA_END, plan.SEAL_END, plan.FROZEN_END - 1):
        window = plan.evaluation_window(stamp)
        assert not window["before_1215_cst"] and window["extras_eligible"]
        assert not plan.another_step([dict(step=57, wall_s=460, timing={})], stamp)["continue"]
    assert not plan.evaluation_window(plan.FROZEN_END)["extras_eligible"]


def test_deadlines_cst_and_forecast():
    local = timezone(timedelta(hours=8))
    for hour, minute, limit in [
        (10, 15, plan.TRAIN_END),
        (12, 15, plan.EXTRA_END),
        (13, 30, plan.SEAL_END),
        (14, 15, plan.FROZEN_END),
    ]:
        assert datetime(2026, 12, 29, hour, minute, tzinfo=local).timestamp() == limit
    point = {"step": 18, "wall_s": 400, "timing": {}}
    now = plan.TRAIN_END - 900
    assert plan.another_step([point], now)["continue"]
    assert not plan.another_step([{**point, "step": 19}], now)["continue"]
    assert not plan.another_step([point], plan.TRAIN_END - 20)["continue"]


@pytest.mark.parametrize(
    "text,step,done,ok",
    [
        ("torch.OutOfMemoryError", 1, False, True),
        ("HIP out of memory. Tried to allocate", 1, False, True),
        ("HIP out of memory", 1, True, False),
        ("HIP out of memory", 2, False, False),
        ("ValueError: tensor shape", 1, False, False),
        ("loss nan", 1, False, False),
    ],
)
def test_fallback_requires_initial_memory_failure(text, step, done, ok):
    assert plan.oom_at_first_step(text, step, done) is ok


def test_separate_and_immutable(tmp_path):
    assert plan.TRAIN.parent == plan.EVAL.parent == plan.ROOT
    assert plan.ROOT.parent == plan.MAIN.parent and plan.ROOT != plan.MAIN
    p = tmp_path / "sealed.json"
    plan.once(p, {"name": "a"})
    t = p.stat().st_mtime_ns
    plan.once(p, {"name": "a"})
    assert t == p.stat().st_mtime_ns
    with pytest.raises(ValueError):
        plan.once(p, {"name": "b"})
    with pytest.raises(ValueError):
        plan.contract_path(2)


def test_rebind_round_trip_and_hash_rejection(tmp_path, monkeypatch):
    from verl_sqlagent.data.export_verl_parquet import write_records

    bound = tmp_path / "isolated"
    original = tmp_path / "original"
    pin = tmp_path / "main-protocol"
    pin.write_text("sealed")
    train = [
        {"extra_info": dict(split="train", db_id=f"db{i % 60}", question_id=i, index=i)}
        for i in range(5834)
    ]
    val = [
        {"extra_info": dict(split="val", db_id=f"val{i % 9}", question_id=i, index=i)}
        for i in range(200)
    ]
    write_records(val, original / "val-200.parquet")
    base = {"files": {"train": {"rows": 5834}, "val-200": {"rows": 200}}, "design": {"G": 8}}
    data = {"train": train, "val-200": val}
    monkeypatch.setattr(config, "BOUND", bound)
    monkeypatch.setattr(config, "LOCAL", original)
    monkeypatch.setattr(config, "PIN", pin)
    monkeypatch.setattr(config, "verify_inputs", lambda: base)
    monkeypatch.setattr(plan, "ROOT", tmp_path)
    monkeypatch.setattr(config, "inventory", lambda *a: ({}, {"files": dict.fromkeys(data)}))
    monkeypatch.setattr(config, "verify_parquet", lambda d, m, name, ref, **kw: data[name])
    config.inputs(base, "2")
    config.inputs(base, "2")
    assert (
        config.load(8)[1]["files"]["train"]["order"][:400]
        == config.load(4)[1]["files"]["train"]["order"]
    )
    assert not (original / "train.parquet").exists()
    path = bound / "train.parquet"
    path.chmod(0o600)
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="training input changed"):
        config.load(8)


def test_only_the_authorized_hyperparameters_can_change():
    before = {
        "data": {"seed": 42},
        "trainer": {"experiment_name": "base"},
        "algorithm": {"gamma": 0.9},
    }
    after = {**before, "data": {"seed": 1042}, "trainer": {"experiment_name": "scaled_v2"}}
    assert config.compare_active_fields(before, after) == {
        "different": ["data.seed"],
        "unchanged_fields": 1,
    }
    with pytest.raises(ValueError, match="algorithm.gamma"):
        config.compare_active_fields(before, {**after, "algorithm": {"gamma": 0.8}})
    with pytest.raises(ValueError, match="fields changed"):
        config.compare_active_fields(before, {**after, "extra": 1})
