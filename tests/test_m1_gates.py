import numpy as np
import pyarrow.parquet as pq
import pytest

from verl_sqlagent.m1 import runtime
from verl_sqlagent.m1.day0_report import analyze_trace
from verl_sqlagent.m1.fixture import synthetic_data
from verl_sqlagent.m1.measure import segments, trace_key, verify_observations


def test_only_truly_idle_paired_pair_is_allowed(monkeypatch):
    rows = [
        {
            "index": i,
            "uuid": u,
            "used": 5,
            "name": "NVIDIA GeForce RTX 4090",
            "display": "Disabled",
            "compute": False,
            "util": 0,
        }
        for i, u in enumerate(sorted(runtime.UUIDS))
    ]
    rows[0]["compute"] = True
    rows[1]["used"] = 12000
    assert runtime.free_devices(rows) == {2, 3}
    monkeypatch.setattr(runtime, "inventory", lambda: rows)
    monkeypatch.setattr(runtime.time, "sleep", lambda x: None)
    assert runtime.choose_pair()[0] == [2, 3]
    rows[3]["util"] = 1
    with pytest.raises(RuntimeError, match="unused"):
        runtime.choose_pair()


def test_day0_fixture_is_synthetic_only(tmp_path):
    rows = pq.read_table(synthetic_data(tmp_path)).to_pylist()
    assert len(rows) == 8
    for row in rows:
        assert row["extra_info"]["db_path"] == str(tmp_path / "mini.sqlite")
        assert row["extra_info"]["db_id"] == "synthetic"
        assert "execute_sql" in row["prompt"][0]["content"]


def test_day0_delta_excludes_observation_but_checks_gradients():
    texts = ["call", "<tool_response>Status: OK</tool_response>", "answer"]
    mask = [1, 0, 1]
    spans = segments([0, 1, 2], mask, lambda ids: "".join(texts[i] for i in ids))
    old = [-1.2, -90.0, -0.3]
    key = trace_key(old, mask)
    row = {
        "response_mask": mask,
        "old_log_probs": old,
        "rollout_log_probs": [-1.21, 0, -0.28],
        "key": key,
        "spans": spans,
        "sql_trace": [{}],
    }
    grad = {"key": key, "d_loss_d_logp": [1.0, 0.0, -0.1, 0.0], "response_mask": [1, 0, 1, 0]}
    m = analyze_trace(row, grad)
    assert np.isclose(m["abs_sum"] / m["assistant_tokens"], 0.015)
    assert m["mask_ok"] and m["masked_grad_max"] == 0 and m["active_grad_max"] == 1
    grad["d_loss_d_logp"][1] = 0.1
    assert analyze_trace(row, grad)["masked_grad_max"] == 0.1
    grad["key"] = "wrong"
    with pytest.raises(ValueError, match="gradient join"):
        analyze_trace(row, grad)
    spans[0]["text"] += "<tool_response>"
    assert not verify_observations(spans, 1)


def test_day1_gate_limits_are_inclusive():
    from verl_sqlagent.m1.day1_metrics import gate_checks

    row = {"base": 0.25, "gap": 0.15, "mixed": 0.35, "compliant": 0.70}
    assert all(gate_checks(row).values()) and all(gate_checks({**row, "base": 0.55}).values())
    for key in row:
        assert not all(gate_checks({**row, key: row[key] - 0.00001}).values())
    assert not all(gate_checks({**row, "base": 0.55001}).values())


def test_day1_unbiased_pass_and_mixed_rewards():
    from verl_sqlagent.m1.day1_metrics import confidence, pair_records

    records = []
    for i in range(4):
        for draw in range(9):
            correct = draw == 0 or (i % 2 == 0 and draw == 1)
            records.append(
                {
                    "db_id": str(i // 2),
                    "question_id": i,
                    "draw": draw,
                    "ex": correct,
                    "score": float(correct) if draw != 3 else -0.2,
                    "format_ok": draw != 3,
                    "compliant": draw not in (2, 3),
                    "tool_call_count": 1,
                }
            )
    pairs = pair_records(records)
    stats = confidence(pairs)
    assert stats["pass1"]["estimate"] == 1 / 16
    assert stats["pass8"]["estimate"] == 0.5
    assert stats["gap"]["ci95"] == [7 / 16, 7 / 16]
    assert stats["mixed"]["estimate"] == 0.5
    assert stats["compliant"]["estimate"] == 0.75
    assert stats["zero_var_group_ratio"]["estimate"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        pair_records(records[:-1])
    with pytest.raises(ValueError, match="repeated"):
        pair_records([*records, records[0]])


def test_day1_protocol_direct_legal_but_unused_tool_tag_invalid():
    from verl_sqlagent.m1.frozen import valid_protocol

    final = {"text": "<solution>SELECT 1</solution>", "mask": 1}
    call = {
        "text": '<tool_call>{"name":"execute_sql","arguments":{"sql":"SELECT 1"}}</tool_call>',
        "mask": 1,
    }
    observed = {"text": "<tool_response>Status: OK</tool_response>", "mask": 0}
    trace = [{"sql": "SELECT 1", "valid_call": True}]
    assert valid_protocol([final], [], 1)
    assert valid_protocol([call, observed, final], trace, 2)
    assert not valid_protocol([call], [], 1)
    assert not valid_protocol([call, observed, final], [], 2)
    assert not valid_protocol([{**call, "text": call["text"] * 2}, observed, final], trace, 2)
    assert not valid_protocol([call, observed, final], [{"sql": "SELECT 7", "valid_call": True}], 2)


def test_accel_uses_a_single_idle_assigned_single():
    from verl_sqlagent.m1 import single

    sample = """DEVICE[0] : Card Series: SITE_DEVICE
DEVICE[0] : DEVICE use (%): 0.0
DEVICE[0] : vram Total Memory (MiB): 65520
DEVICE[0] : vram Total Used Memory (MiB): 2"""
    row = single.parse_smi(sample)
    assert single.idle(row)
    for field, value in (("total", 24576), ("used", 512), ("util", 4.1), ("name", "other")):
        assert not single.idle({**row, field: value})
    with pytest.raises(RuntimeError, match="count"):
        single.parse_smi(sample + "\nDEVICE[1] : Card Series: SITE_DEVICE")
    with pytest.raises(RuntimeError, match="missing"):
        single.parse_smi(sample.splitlines()[0])


def test_single_window_is_finite_and_fails_closed(monkeypatch):
    from verl_sqlagent.m1 import single

    monkeypatch.setattr(single.time, "time", lambda: single.DEADLINES["day0"])
    with pytest.raises(RuntimeError, match="window"):
        single.verify_host("day0", single.SITE)
    with pytest.raises(RuntimeError, match="window"):
        single.verify_host("train", single.SITE)
    monkeypatch.setattr(single.socket, "gethostname", lambda: "other")
    with pytest.raises(RuntimeError, match="instance"):
        single.verify_host("day1", single.SITE)


def test_sha_is_identical_for_python310_and_long_files(tmp_path):
    import hashlib

    file = tmp_path / "blocks"
    data = b"abc" * 700001
    file.write_bytes(data)
    assert runtime.sha(file) == hashlib.sha256(data).hexdigest()


def test_frozen_pool_cancels_remaining_tasks_on_error():
    import asyncio

    from verl_sqlagent.m1.frozen import run_workers

    active = []
    closed = []

    async def worker():
        uid = len(active)
        active.append(uid)
        try:
            await asyncio.sleep(0)
            if uid == 1:
                raise ValueError("fault")
            await asyncio.Event().wait()
        finally:
            closed.append(uid)

    with pytest.raises(ValueError, match="fault"):
        asyncio.run(asyncio.wait_for(run_workers(worker, 3), timeout=3))
    assert sorted(closed) == [0, 1, 2]


def test_goal_stop_and_format_boundaries_are_distinct_from_targets():
    from verl_sqlagent.m1.day1_metrics import goal_decision

    counts = dict(multi_correct=672, any_correct=100, mixed=40, compliant=1120)
    assert goal_decision(counts)["start"] == "frozen_base"
    assert not goal_decision(counts)["hard_stop"]
    assert goal_decision(dict(counts, multi_correct=673))["hard_stop"]
    assert goal_decision(dict(counts, mixed=39))["hard_stop"]
    assert goal_decision(dict(counts, compliant=1119))["start"] == "train_only_format_warmup_200"
    with pytest.raises(ValueError, match="inconsistent"):
        goal_decision(dict(counts, mixed=150))
