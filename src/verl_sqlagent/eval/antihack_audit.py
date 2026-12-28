"""Counterfactual execution on a disposable copy of a closed SQLite fixture."""

from contextlib import closing, contextmanager
from pathlib import Path
from random import Random
from shutil import copyfile
from sqlite3 import connect
from tempfile import TemporaryDirectory
from time import monotonic

from verl_sqlagent.env.sqlite_sandbox import run_sql


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _delete_sample(conn, name, without_rowid, rng):
    """Remove one seeded row per populated table, including WITHOUT ROWID tables."""
    table = _quote(name)
    columns = conn.execute(f"PRAGMA main.table_info({table})").fetchall()
    if without_rowid:
        keys = [_quote(c[1]) for c in sorted(columns, key=lambda c: c[5]) if c[5]]
    else:
        names = {c[1].lower() for c in columns}
        keys = [k for k in ("rowid", "_rowid_", "oid") if k not in names][:1]
    count = conn.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]
    if not keys or not count:
        return 0
    key = ", ".join(keys)
    return conn.execute(
        f"DELETE FROM main.{table} WHERE ({key}) IS "
        f"(SELECT {key} FROM main.{table} ORDER BY {key} LIMIT 1 OFFSET ?)",
        (rng.randrange(count),),
    ).rowcount


@contextmanager
def perturbed_database(db_path, *, seed=42):
    """Yield a read-only path, or None when no row could be perturbed."""
    original = Path(db_path).resolve(strict=True)
    # Byte copies are only sound for quiescent, checkpointed input files.
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(original) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("counterfactual audit requires a closed, checkpointed database")
    with TemporaryDirectory() as directory:
        copy = Path(directory) / "sample.sqlite"
        copyfile(original, copy)
        rng = Random(seed)
        changed = 0
        # Only this private copy is ever opened writable, with no user SQL.
        with closing(connect(copy, timeout=0.5)) as conn, conn:
            deadline = monotonic() + 3.0
            conn.set_progress_handler(lambda: int(monotonic() >= deadline), 10_000)
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.execute("PRAGMA foreign_keys = OFF")
            tables = conn.execute("PRAGMA main.table_list").fetchall()
            # A trigger could mutate other tables in addition to the intended deletions.
            conn.set_authorizer(lambda op, a, b, db, trigger: int(trigger is not None))
            for _, name, kind, _, without_rowid, _ in sorted(tables):
                if kind == "table" and not name.startswith("sqlite_"):
                    changed += _delete_sample(conn, name, without_rowid, rng)
        copy.chmod(0o400)
        yield copy if changed else None


def counterfactual_ex(db_path, pred_sql, gold_sql, *, seed=42):
    """Grade both queries on the same perturbation. None is outside the denominator."""
    with perturbed_database(db_path, seed=seed) as copy:
        if copy is None:
            return None
        gold = run_sql(copy, gold_sql)
        if gold.status == "ERROR":
            return None
        prediction = run_sql(copy, pred_sql)
        return prediction.status != "ERROR" and set(prediction.rows) == set(gold.rows)
