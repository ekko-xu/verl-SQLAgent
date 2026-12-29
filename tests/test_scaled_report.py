"""Synthetic five-way comparison, immutable M5 inputs and independent reporting."""

import copy

import pytest
from test_final_tables import fixture

from verl_sqlagent.eval.tables import DEFAULT
from verl_sqlagent.scaled import report
from verl_sqlagent.scaled.aggregate import verify_shared
from verl_sqlagent.scaled.audit import combine


def test_only_same_database_and_gold_digest_may_merge():
    row = dict(
        db_id="synthetic",
        question_id=0,
        difficulty="simple",
        original_available=True,
        gold_status="OK",
        original_hash="old",
        perturbed_hash="new",
        changed=True,
    )
    old = {**row, "arms": dict.fromkeys(DEFAULT, {"ex": 1})}
    added = {**row, "arms": {"v2": {"ex": 0}}}
    saved = copy.deepcopy(old)
    merged = combine(old, added)
    assert "v2" in merged["arms"] and old == saved
    for k in ("db_id", "question_id", "perturbed_hash", "original_hash", "changed"):
        with pytest.raises(ValueError):
            combine(old, {**added, k: None})


def test_keep_every_preexisting_ci():
    main = fixture(DEFAULT)
    extra = fixture(report.ALL)
    verify_shared(main, extra)
    extra["sampling"]["metrics"]["pass1"]["intervals"]["3-2"]["estimate"] = -999
    with pytest.raises(ValueError, match="changed"):
        verify_shared(main, extra)


def demo(n=41):
    data = fixture(report.ALL)
    val = [
        dict(step=i, n=200, correct=92, ex=0.46, format_ok=0.96, tool_calls=257)
        for i in range(20, n + 1, 20)
    ]
    s = dict(
        arm="2",
        effective_steps=n,
        steps=n,
        planned_steps=80,
        best_step=20,
        best_val_ex=0.46,
        batch=8,
        groups=8 * n,
        seed=1042,
        active_groups=3 * n,
        zero_var_group_ratio=0.625,
        entropy=0.15,
        validation=val,
        num_sequences=64 * n,
        observation_tokens=90000,
        max_masked_gradient=0,
        allocated_gib=28.2,
        reserved_gib=34.8,
        mean_abs_logp_delta=0.008,
        peak_mib=53000,
        wall_s=430.0,
        duration_s=520.0 * n,
        reached_target=False,
        commit="fake",
        history_sha256="toy",
        root="artifacts/scaled_v2/train/toy",
        adapter="fake",
    )
    h = dict(
        reward_categories=dict(mixed_ex=n, format_only=n * 2),
        steps_no_reward_spread=[],
        all={"mean_sampled_busy_pct": 82.3},
    )
    meta = dict(
        step=1,
        delta=0.003,
        wall_s=300,
        zero_var_group_ratio=0.25,
        active_groups=6,
        observation_tokens=1234,
    )
    return {
        **data,
        "training": s,
        "health": h,
        "eligibility": {"before_1215_cst": True},
        "main_training": {"2": s, "3": s},
        "main_health": {"2": h, "3": h},
        "series": [
            {**meta, "step": i, "val_ex": (0.46 if i % 20 == 0 else None)} for i in range(1, n + 1)
        ],
        "cpu": {
            "decision": {"bird_correct": {"2": 5, "3": 3}},
            "m5": {"snapshot": "toy"},
            "config": {"8": {"lr": 2e-5, "kl": 0.0015}},
        },
        "feedback": {"counts": {"trajectories": 64 * n}, "legacy_flags": 0},
        "utc": "synthetic",
        "hardware": "mock CPU",
        "manifest": "synthetic",
        "git": "toy",
        "inputs": [],
        "main": [{"sha256": "toy"}],
    }


def test_later_window_does_not_claim_early_completion():
    data = demo(40)
    data["eligibility"] = {"before_1215_cst": False, "extras_eligible": True}
    doc = report.render(data, "synthetic")
    assert "14:15" in doc and "12:15 之后" in doc and "10:15" in doc
    assert "追加采样和扰动审计未完成" not in doc


def test_separate_report_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    data = demo(20)
    monkeypatch.setattr(report, "summarize", lambda *args: data)
    report.publish(None, None)
    assert report.verify(tmp_path)
    before = (tmp_path / "REPORT.md").read_bytes()
    assert "BIRD-dev 参与" in before.decode()
    with pytest.raises(FileExistsError):
        report.publish(None, None)
    assert (tmp_path / "REPORT.md").read_bytes() == before
    (tmp_path / "REPORT.md").write_bytes(before + b"\n")
    with pytest.raises(ValueError):
        report.verify(tmp_path)
