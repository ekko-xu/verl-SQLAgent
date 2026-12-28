"""Deterministic row perturbation of disposable copies for the held-out panel."""

import hashlib
import json
import random
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from verl_sqlagent.env.sqlite_sandbox import SQL_TIMEOUT_S, run_sql
from verl_sqlagent.eval.antihack_audit import _quote
from verl_sqlagent.m1.runtime import sha
from verl_sqlagent.rewards.ex_grader import grade_rows, result_hash


def _schema(conn):
    items = conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
    ).fetchall()
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def _keys(conn, table, no_rowid):
    columns = conn.execute(f"PRAGMA main.table_xinfo({table})").fetchall()
    if no_rowid:
        names = [_quote(c[1]) for c in sorted(columns, key=lambda c: c[5]) if c[5]]
    else:
        reserved = {c[1].lower() for c in columns}
        names = [k for k in ("rowid", "_rowid_", "oid") if k not in reserved][:1]
    if not names:
        raise ValueError("no unambiguous row key")
    return ", ".join(names), ", ".join("?" for _ in names)


def remove_rows(conn, name, no_rowid, rng, renew, page=10_000):
    """Select a seeded 10% sample per table, at least one row for nonempty tables.

    Use bounded, ordered batches. The cursor is exhausted before its table changes.
    Each page receives its proportional share of the integer deletion budget.
    """
    table = "main." + _quote(name)
    keys, marks = _keys(conn, _quote(name), no_rowid)
    count_sql = f"SELECT COUNT(*) FROM {table}"
    renew()
    n = conn.execute(count_sql).fetchone()[0]
    target = max(1, n // 10) if n else 0
    prev = None
    seen = removed = 0
    while seen < n:
        renew()
        where = "" if prev is None else f"WHERE ({keys}) > ({marks})"
        values = conn.execute(
            f"SELECT {keys} FROM {table} {where} ORDER BY {keys} LIMIT ?",
            (*(prev or ()), page),
        ).fetchall()
        if not values:
            raise ValueError("row traversal ended early")
        prev = values[-1]
        seen += len(values)
        wanted = seen * target // n - removed
        if wanted:
            selected = rng.sample(values, wanted)
            renew()
            removed += conn.executemany(
                f"DELETE FROM {table} WHERE ({keys}) = ({marks})", selected
            ).rowcount
    renew()
    after = conn.execute(count_sql).fetchone()[0]
    if removed != target or after + removed != n or seen != n:
        raise ValueError("deletions outside the agreed budget")
    return {"before": n, "removed": removed, "after": after}


@contextmanager
def temporary_sample(original, expected, *, seed=42, parent=None):
    source = Path(original).resolve(strict=True)
    for suffix in ("-wal", "-journal"):
        side = source.with_name(source.name + suffix)
        if side.exists() and side.stat().st_size:
            raise ValueError("open database with changes")
    if sha(source) != expected:
        raise ValueError("unexpected source")
    with TemporaryDirectory(dir=parent) as work:
        copy = Path(work) / "sample.sqlite"
        copyfile(source, copy)
        if sha(copy) != expected:
            raise ValueError("database copy mismatch")
        rng = random.Random(seed)
        tables = {}
        with closing(sqlite3.connect(copy, timeout=0.5)) as conn, conn:

            def renew():
                end = time.monotonic() + SQL_TIMEOUT_S
                conn.set_progress_handler(lambda: int(time.monotonic() >= end), 10_000)

            renew()
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("PRAGMA foreign_keys=OFF")
            schema = _schema(conn)
            listing = conn.execute("PRAGMA main.table_list").fetchall()
            conn.set_authorizer(lambda op, a, b, db, trigger: int(trigger is not None))
            for _, name, kind, _, wr, _ in sorted(listing):
                if kind == "table" and not name.startswith("sqlite_"):
                    tables[name] = remove_rows(conn, name, wr, rng, renew)
            renew()
            if not sum(t["removed"] for t in tables.values()) or _schema(conn) != schema:
                raise ValueError("empty perturbation or modified schema")
        copy.chmod(0o400)
        digest = sha(copy)
        yield (
            copy,
            {
                "seed": seed,
                "tables": tables,
                "schema_sha256": schema,
                "original": expected,
                "perturbed": digest,
            },
        )
        if sha(copy) != digest or sha(source) != expected:
            raise ValueError("an evaluation database changed during scoring")


def rescore(path, ref, predictions):
    gold = run_sql(path, ref["gold_sql"])
    available = gold.status != "ERROR"
    original_valid = bool(ref["executable"])
    new_hash = result_hash(gold.rows) if available else None
    record = {
        "db_id": ref["db_id"],
        "question_id": ref["question_id"],
        "difficulty": ref["difficulty"],
        "original_available": original_valid,
        "gold_status": gold.status,
        "gold_error": gold.error,
        "original_hash": ref["gold_hash"],
        "perturbed_hash": new_hash,
        "changed": (new_hash != ref["gold_hash"]) if available and original_valid else None,
        "arms": {},
    }
    for a, row in predictions.items():
        if any(row[k] != ref[k] for k in ("question_id", "db_id", "difficulty")):
            raise ValueError("counterfactual prediction does not belong to question")
        query = row["sql"]
        result = run_sql(path, query) if query else None
        values = result.rows if result and result.status != "ERROR" else None
        record["arms"][a] = {
            "ex": int(row["ex"]),
            "new_ex": int(grade_rows(values, gold.rows)["ex"]) if available else None,
            "status": result.status if result else "INVALID",
            "new_hash": result_hash(values) if values is not None else None,
            "sql_sha256": hashlib.sha256(query.encode()).hexdigest() if query else None,
        }
    return record
