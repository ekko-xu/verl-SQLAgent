import sqlite3
from contextlib import closing

import pytest

from verl_sqlagent.data.frozen_copy import EXPECTED
from verl_sqlagent.eval import row_audit as audit
from verl_sqlagent.eval.final_inputs import ARMS, assert_sources
from verl_sqlagent.eval.panels import PANELS
from verl_sqlagent.rewards.ex_grader import result_hash


def test_missing_duplicate_or_incomplete_panel():
    sources = {(a, k, False): {"n": EXPECTED[k][1]} for a in ARMS for k in PANELS}
    with pytest.raises(ValueError):
        assert_sources(sources, EXPECTED)
    sources.update({(a, "test_bird", True): {"n": 2400} for a in ARMS})
    assert_sources(sources, EXPECTED)
    with pytest.raises(ValueError, match="missing or extra"):
        assert_sources({**sources, ("1", "test_bird", True): {"n": 2400}}, EXPECTED)
    sources["3", "test_spider_real", False]["n"] -= 1
    with pytest.raises(ValueError, match="denominator"):
        assert_sources(sources, EXPECTED)


def test_one_copy_for_all_arms_and_checked_cache(monkeypatch, tmp_path):
    db = tmp_path / "fixture.sqlite"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE t(a)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(20)])
    q = dict(db_id="same", question_id=1, difficulty="easy")
    gold = dict(
        q, gold_sql="SELECT count(*) FROM t", gold_hash=result_hash([(20,)]), executable=True
    )
    pred = {
        a: dict(q, ex=1, sql=gold["gold_sql"] if a in ["2", "3"] else "SELECT 20") for a in ARMS
    }
    original = audit.rt.sha(db)
    src = (
        {"same": [(db, gold, pred)]},
        {"same": {"path": db.name, "sha256": original}},
        {"seed": 42},
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(audit, "audit_inputs", lambda *args: src)
    monkeypatch.setattr(audit, "PROCESSED", tmp_path)
    monkeypatch.setattr(audit.rt, "ROOT", tmp_path)
    monkeypatch.setattr(audit.rt, "TMP", tmp_path)
    monkeypatch.setattr(audit.rt, "git", lambda: "synthetic")
    monkeypatch.setattr(audit.rt, "check_space", lambda size: None)
    record = audit.score_audit({}, [])
    assert record["counts"]["0b"]["pass_fail"] == 1
    assert record["counts"]["2"]["pass_pass"] == 1
    assert record["changed"] == 1 and record["tables"]["same"]["removed"] == 2
    assert audit.rt.sha(db) == original
    assert audit.score_audit({}, []) == record
    out = tmp_path / record["inputs"][0]["file"]
    out.write_text(out.read_text() + " ")
    with pytest.raises(ValueError, match="damaged"):
        audit.score_audit({}, [])
