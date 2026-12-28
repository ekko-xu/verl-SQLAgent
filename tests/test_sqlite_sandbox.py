import sqlite3
import subprocess
from contextlib import closing

import pytest

from verl_sqlagent.env.sqlite_sandbox import close_pool, run_sql


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "档案 ? #.sqlite"  # URI metacharacters must not change the connection mode.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE items(id INTEGER PRIMARY KEY)")
        conn.executemany("INSERT INTO items VALUES (?)", [(i,) for i in range(1, 26)])
        conn.commit()
    return path


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO items VALUES (30)",
        "UPDATE items SET id=30 WHERE id=1",
        "DELETE FROM items",
        "DROP TABLE items",
        "ALTER TABLE items ADD COLUMN value TEXT",
        "CREATE TEMP TABLE scratch(i)",
        "PRAGMA writable_schema = ON",
        "PRAGMA query_only = OFF",
        "PRAGMA journal_mode = WAL",
        "SELECT 1; DELETE FROM items",
        "SELECT load_extension('x')",
    ],
)
def test_read_only(database, sql):
    original = database.read_bytes()
    result = run_sql(database, sql)
    assert result.status == "ERROR" and not result.rows
    assert database.read_bytes() == original


def test_no_cross_database_or_new_file(database, tmp_path):
    path = tmp_path / "absent.sqlite"
    escaped = str(path).replace("'", "''")
    for sql in (f"ATTACH DATABASE '{escaped}' AS other", f"VACUUM INTO '{escaped}'"):
        assert run_sql(database, sql).status == "ERROR"
    assert run_sql(path, "SELECT 1").status == "ERROR"
    assert not path.exists()


def test_read_only_inspection_and_empty(database):
    assert run_sql(database, "PRAGMA query_only").rows == ((1,),)
    assert run_sql(database, "PRAGMA table_info(items)").rows[0][1] == "id"
    assert run_sql(database, "SELECT name FROM sqlite_master").rows == (("items",),)
    result = run_sql(database, "SELECT * FROM items WHERE id < 0")
    assert (result.status, result.rows, result.error) == ("EMPTY RESULT", (), None)
    assert result.observation == "Status: OK | Total rows: 0 (EMPTY RESULT)"
    assert run_sql(database, "-- comment only").status == "ERROR"


def test_preview_does_not_truncate_ex(database):
    result = run_sql(database, "SELECT id FROM items ORDER BY id")
    assert result.status == "OK" and result.columns == ("id",)
    assert result.rows == tuple((i,) for i in range(1, 26))
    assert "Total rows: 25" in result.observation
    assert "(10,)" in result.observation and "(11,)" not in result.observation
    assert result.observation.endswith("\n...[truncated]")
    assert len(result.observation.encode()) <= 250


def test_unicode_and_blob_preserved_with_bounded_preview(database):
    value = "果" * 800
    result = run_sql(database, f"SELECT '{value}' AS name, x'FF00', NULL")
    assert result.rows == ((value, b"\xff\x00", None),)
    assert "果" in result.observation and "�" not in result.observation
    assert len(result.observation.encode()) <= 250
    assert result.observation.endswith("\n...[truncated]")
    error = run_sql(database, f'SELECT * FROM "{value}"')
    assert error.status == "ERROR" and error.observation.startswith("Status: ERROR | ")
    assert len(error.error) <= 200 and len(error.observation.encode()) <= 200
    assert error.observation.endswith("\n...[truncated]")


def test_inner_deadline_interrupts_running_vm(database):
    result = run_sql(
        database,
        "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n) SELECT max(x) FROM n",
    )
    assert result.status == "ERROR" and result.error == "SQLite timeout (3.0s)"
    assert 3 <= result.elapsed_s < 5


def test_outer_deadline_reaps_blocked_worker_and_recovers(database, monkeypatch):
    close_pool()
    workers = []
    popen = subprocess.Popen

    def track_worker(*args, **kwargs):
        worker = popen(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(subprocess, "Popen", track_worker)
    # SQLite's busy handler waits for an exclusive writer outside the query VM,
    # where the progress callback cannot run. No synthetic sleep or shortened limit.
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        result = run_sql(database, "SELECT count(*) FROM items")
        assert result.status == "ERROR" and result.error == "Worker timeout (5.0s)"
        assert 5 <= result.elapsed_s < 6.5
        assert workers[0].returncode is not None and workers[0].returncode != 0
    assert run_sql(database, "SELECT count(*) FROM items").rows == ((25,),)
    assert run_sql(database, "SELECT 42").rows == ((42,),)
    assert len(workers) == 2 and workers[1].poll() is None
    close_pool()
    assert workers[1].poll() is not None


def test_preview_never_drains_unbounded_query(database):
    sql = "WITH RECURSIVE s(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM s) SELECT n FROM s"
    preview = run_sql(database, sql, preview_only=True)
    assert preview.status == "OK" and preview.has_more
    assert preview.rows == tuple((x,) for x in range(1, 11))
    assert ">=11" in preview.observation and "(11,)" not in preview.observation
    assert preview.elapsed_s < 1.5
    capped = run_sql(database, sql, max_rows=500)
    assert capped.status == "ERROR" and "row limit" in capped.error and not capped.rows
    exact = run_sql(database, "SELECT id FROM items LIMIT 10", preview_only=True)
    assert len(exact.rows) == 10 and not exact.has_more
    assert not run_sql(database, "SELECT * FROM items", max_rows=25).has_more


def test_tokenized_budget_includes_marker(database):
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [*range(sum(1 if c.isascii() else 6 for c in text) // 4 + 1)]

    tokenizer = Tokenizer()
    for char in ["x", "果"]:
        result = run_sql(
            database, f"SELECT '{char * 1400}' AS words", preview_only=True, tokenizer=tokenizer
        )
        assert result.status == "OK" and len(result.observation) <= 900
        assert len(tokenizer.encode(result.observation)) <= 250
        assert result.observation.endswith("\n...[truncated]")
        if char == "x":
            assert len(result.observation) > 250


def test_pool_does_not_reuse_connections_between_databases(database, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    other = tmp_path / "other.sqlite"
    with closing(sqlite3.connect(other)) as con:
        con.executescript("CREATE TABLE items(id); INSERT INTO items VALUES(1000);")

    def get(i):
        return run_sql(other if i % 2 else database, "SELECT MAX(id) FROM items").rows

    with ThreadPoolExecutor(max_workers=6) as threads:
        assert list(threads.map(get, range(40))) == [((25,),), ((1000,),)] * 20


def test_sqlite_length_guard_survives_worker_interpreter_change(database):
    result = run_sql(database, "SELECT zeroblob(8388609)", preview_only=True)
    assert result.status == "ERROR" and "too big" in result.error.lower()
    assert run_sql(database, "SELECT 1").rows == ((1,),)


def test_schema_virtual_tables_do_not_relax_authorization(database):
    result = run_sql(database, "SELECT name FROM pragma_table_info('items')")
    assert result.status == "OK" and ("id",) in result.rows
    bad = run_sql(database, "/* pragma_ */ UPDATE items SET id=7")
    assert bad.status == "ERROR"
    assert run_sql(database, "SELECT COUNT(*) FROM items").rows == ((25,),)
