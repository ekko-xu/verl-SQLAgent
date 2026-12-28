import random
import sqlite3
from contextlib import closing

import pytest

from verl_sqlagent.eval.perturbation import remove_rows, rescore, temporary_sample
from verl_sqlagent.m1.runtime import sha
from verl_sqlagent.rewards.ex_grader import result_hash


def make_db(path):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE t(rowid INTEGER)")
        conn.execute("CREATE TABLE u(x, y, PRIMARY KEY (x,y)) WITHOUT ROWID")
        conn.execute("CREATE TABLE e(x)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(100)])
        conn.executemany("INSERT INTO u VALUES (?,?)", [(i // 10, i % 10) for i in range(127)])


def test_batched_perturbation_is_reproducible_and_never_changes_source(tmp_path):
    path = tmp_path / "f.sqlite"
    make_db(path)
    expected = sha(path)
    key = dict(question_id=99, db_id="example", difficulty="simple")
    ref = dict(
        key, gold_sql="SELECT count(*) FROM t", gold_hash=result_hash([(100,)]), executable=True
    )
    queries = ["SELECT 100", ref["gold_sql"], "DELETE FROM u", None]
    arms = {str(i): dict(key, sql=q, ex=i < 2) for i, q in enumerate(queries)}
    with temporary_sample(path, expected) as (copy, record):
        assert record["tables"]["e"]["removed"] == 0
        assert record["tables"]["t"]["removed"] == 10
        assert record["tables"]["u"]["removed"] == 12
        assert copy.stat().st_mode & 0o777 == 0o400
        row = rescore(copy, ref, arms)
        assert row["changed"] is True
        assert [r["new_ex"] for r in row["arms"].values()] == [0, 1, 0, 0]
        row = rescore(copy, dict(ref, gold_sql="SELECT missing"), arms)
        assert row["changed"] is None and all(r["new_ex"] is None for r in row["arms"].values())
    assert not copy.exists() and sha(path) == expected
    with temporary_sample(path, expected) as (_, other):
        assert record == other
    with pytest.raises(ValueError, match="unexpected source"), temporary_sample(path, "unknown"):
        pass


def test_deletion_pages_advance_even_if_boundary_key_removed(tmp_path):
    path = tmp_path / "f.sqlite"
    make_db(path)
    with closing(sqlite3.connect(path)) as conn:
        for name, no_rowid, n in [("t", False, 100), ("u", True, 127)]:
            result = remove_rows(conn, name, no_rowid, random.Random(42), lambda: None, page=4)
            assert result["before"] == n and result["removed"] == n // 10


def test_trigger_cannot_change_other_tables(tmp_path):
    path = tmp_path / "f.sqlite"
    make_db(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TRIGGER bad AFTER DELETE ON t BEGIN DELETE FROM u; END")
    digest = sha(path)
    with pytest.raises(sqlite3.DatabaseError), temporary_sample(path, digest):
        pass
    assert sha(path) == digest
