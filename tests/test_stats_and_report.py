import hashlib
import json
from xml.etree import ElementTree

import pytest
from PIL import Image

from verl_sqlagent.eval.error_recovery import recovery_matrix
from verl_sqlagent.eval.evaluate import (
    execution_vote,
    group_candidates,
    pass_at_k,
    sampling_metrics,
)
from verl_sqlagent.eval.report_builder import LABEL, build_smoke_report
from verl_sqlagent.eval.stats import paired_cluster_bootstrap


def _row(db, qid, ex, baseline, statuses=(), digest=None):
    return {
        "db_id": db,
        "question_id": qid,
        "ex": ex,
        "baseline_ex": baseline,
        "result_hash": digest,
        "is_empty_gold": False,
        "turns": len(statuses) + 1,
        "statuses": list(statuses),
        "repeats": 0,
    }


def test_whole_database_resampling_and_fixed_stratum_weights():
    # Nine paired wins in one DB, one loss in another. Individual-question
    # resampling would not put 25% of the draws at the all-loss extreme.
    rows = [_row("a", i, 1, 0) for i in range(9)] + [_row("b", 0, 0, 1)]
    result = paired_cluster_bootstrap(rows)
    assert result == paired_cluster_bootstrap(reversed(rows))
    assert result["n_boot"] == 20_000
    assert result["estimate"] == pytest.approx(0.8)
    assert result["ci95"] == [-1, 1]
    split = [dict(row, stratum=row["db_id"]) for row in rows]
    assert paired_cluster_bootstrap(split, n_boot=128)["ci95"] == pytest.approx([0.8, 0.8])


def test_bootstrap_rejects_ambiguous_pairs():
    row = _row("db", 1, 1, 0)
    for bad in (
        [],
        [row, row],
        [row, dict(row, question_id=2, stratum="other")],
        [dict(row, ex=-0.2)],
    ):
        with pytest.raises(ValueError):
            paired_cluster_bootstrap(bad)


def test_execution_vote_and_pass_at_k():
    assert execution_vote([None, "a", "b", "b", "a"]) == 1
    assert execution_vote([None, None]) is None
    assert pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        pass_at_k(4, 2, 5)
    rows = [
        _row("db", 1, 0, 0, digest="x"),
        _row("db", 1, 1, 0, digest="y"),
        _row("db", 1, 1, 0, digest="y"),
    ]
    stats = sampling_metrics(group_candidates(rows))
    assert stats["pass_at_1"] == pytest.approx(2 / 3)
    assert stats["pass_at_k"] == stats["vote_at_k"] == 1
    assert stats["first_ex"] == 0
    with pytest.raises(ValueError):
        group_candidates(rows + [_row("db", 2, 0, 0)])
    with pytest.raises(ValueError):
        group_candidates(rows + [_row("db", 1, 0, 1)])


def test_recovery_counts_direct_answers_and_uncorrected_errors():
    records = [
        _row("db", 1, 1, 0, ["ERROR", "OK"], "a"),
        dict(_row("db", 2, 0, 0, ["ERROR", "ERROR"]), repeats=1),
        _row("db", 3, 1, 0, digest="c"),
    ]
    result = recovery_matrix(records)
    assert result["error_to_pass"] == 0.5
    assert result["first_error_rate"] == 1
    assert result["empty_to_pass"] is None
    assert result["repeat_rate"] == 0.25
    assert result["matrix"]["NO TOOL"]["pass"] == 1
    assert result["mean_turns"] == pytest.approx(7 / 3)
    assert recovery_matrix(records[-1:])["repeat_rate"] is None


def test_rendered_smoke_report_is_traceable(tmp_path):
    manifest = tmp_path / "splits_manifest.json"
    manifest.write_text('{"synthetic":true}', encoding="utf-8")
    rows = [
        dict(_row("a", 1, 1, 0, ["ERROR", "OK"], "a"), counterfactual_ex=False),
        dict(_row("b", 1, 1, 1, ["EMPTY RESULT"], "b"), is_empty_gold=True),
    ]
    result = build_smoke_report(tmp_path, rows, n_boot=500, diagnostics={"mask_ok": True})
    assert json.loads((tmp_path / "statistics.json").read_text()) == result
    assert result["diagnostics"]["mask_ok"]
    assert result["audit"]["retention"] == 0
    assert result["audit"]["non_empty_ex"] == 1
    assert result["audit"]["empty_gold_ratio"] == 0.5
    assert result["recovery"]["empty_to_pass"] == 1
    report = (tmp_path / "report.md").read_text()
    assert LABEL in report and "N/A" in report
    raw = tmp_path / "mock_rollouts.jsonl"
    assert [json.loads(line) for line in raw.read_text().splitlines()] == rows
    for source in (manifest, raw):
        assert hashlib.sha256(source.read_bytes()).hexdigest() in report
    assert len(list(tmp_path.glob("*.svg"))) == len(list(tmp_path.glob("*.png"))) == 4
    for svg in tmp_path.glob("*.svg"):
        title = ElementTree.parse(svg).find("{http://www.w3.org/2000/svg}title")
        assert LABEL in title.text and svg.name in report
        with Image.open(svg.with_suffix(".png")) as png:
            assert png.format == "PNG" and png.width > png.height
            assert png.convert("L").getextrema()[0] < 200
