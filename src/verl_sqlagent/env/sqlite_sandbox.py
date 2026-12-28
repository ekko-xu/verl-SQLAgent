"""Bounded read-only SQLite queries in reusable, individually disposable workers."""

import atexit
import marshal
import os
import queue
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

SQL_TIMEOUT_S = 3.0
WORKER_TIMEOUT_S = 5.0
MAX_ROWS = 10
MAX_EX_ROWS = 100_000
MAX_FRAME = 64 * 1024**2
MAX_OBSERVATION_CHARS = 900
MAX_OBSERVATION_TOKENS = 250
# The model's byte-level tokenizer is absent in M0. A byte budget is conservative
# even for strings that produce one token per byte, including the truncation mark.
MAX_OBSERVATION_BYTES = 250
_TRUNCATED = "\n...[truncated]"


@dataclass(frozen=True)
class SQLResult:
    status: str
    rows: tuple[tuple, ...]  # Full for EX. For preview_only this holds at most ten rows.
    columns: tuple[str, ...]
    observation: str
    elapsed_s: float
    error: str | None = None
    has_more: bool = False


def _authorize(action, first, second, database, source):
    # mode=ro protects the main file. Also deny writes to temp, ATTACH,
    # transactions, unsafe pragmas and extension loading at statement preparation.
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second.lower() not in {
        "load_extension",
        "readfile",
        "writefile",
        "fts3_tokenizer",
    }:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA:
        if first.lower() in {
            "table_info",
            "table_xinfo",
            "foreign_key_list",
            "index_list",
            "index_info",
            "index_xinfo",
            "table_list",
        } or (first.lower() == "query_only" and second is None):
            return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _query(path: str, sql: str, preview_only: bool, max_rows: int):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, check_same_thread=False)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 * 1024**2)
        deadline = time.monotonic() + SQL_TIMEOUT_S
        conn.set_progress_handler(lambda: time.monotonic() >= deadline, 10_000)
        if "pragma_" in sql.casefold():
            # SQLite 3.37 asks the authorizer for SQLITE_UPDATE on sqlite_master
            # when first registering these built-in virtual tables. Prepare only
            # this fixed zero-row query, with the connection already read-only.
            conn.execute(
                "SELECT 1 FROM pragma_table_info('sqlite_master'),"
                "pragma_foreign_key_list('sqlite_master') LIMIT 0"
            )
        conn.set_authorizer(_authorize)
        try:
            cursor = conn.execute(sql)
            if cursor.description is None:
                raise ValueError("Expected a read-only query returning columns")
            columns = tuple(field[0] for field in cursor.description)
            if preview_only:
                window = cursor.fetchmany(MAX_ROWS + 1)
                more = len(window) > MAX_ROWS
                rows = tuple(window[:MAX_ROWS])
            else:
                rows = tuple(cursor.fetchmany(max_rows + 1))
                if len(rows) > max_rows:
                    raise ValueError(f"EX row limit exceeded ({max_rows})")
                more = False
        except sqlite3.OperationalError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SQLite timeout ({SQL_TIMEOUT_S}s)") from exc
            raise
        if time.monotonic() >= deadline:
            raise TimeoutError(f"SQLite timeout ({SQL_TIMEOUT_S}s)")
        return rows, columns, more


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _read_exact(sock, size, deadline=None):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        if deadline is not None:
            sock.settimeout(_remaining(deadline))
        n = sock.recv_into(view)
        if not n:
            raise EOFError
        view = view[n:]
    return buf


def _receive(sock, deadline=None):
    (length,) = struct.unpack("!I", _read_exact(sock, 4, deadline))
    if length > MAX_FRAME:
        raise ValueError("SQLite IPC size limit")
    return marshal.loads(_read_exact(sock, length, deadline))


def _send(sock, data, deadline=None):
    payload = marshal.dumps(data)
    if len(payload) > MAX_FRAME:
        raise ValueError("SQLite IPC size limit")
    for part in (struct.pack("!I", len(payload)), payload):
        if deadline is not None:
            sock.settimeout(_remaining(deadline))
        sock.sendall(part)


def _serve(sock, request):
    try:
        rows, columns, more = _query(*request)
        _send(sock, (rows, columns, more, None))
    except (sqlite3.Error, sqlite3.Warning, OSError, ValueError, MemoryError) as exc:
        _send(sock, ((), (), False, str(exc)[:200] or type(exc).__name__))


def _worker():
    if sys.platform.startswith("linux"):
        # Limit runaway allocations (e.g. enormous blobs) in the child only.
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = 512 * 1024**2
        if soft == resource.RLIM_INFINITY or soft > cap:
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))

    with socket.socket(fileno=int(sys.argv[1])) as sock:
        while True:
            try:
                _serve(sock, _receive(sock))
            except (EOFError, ConnectionError):
                break


class _Slot:
    """One private local socket per subprocess. No daemon or listener."""

    def __init__(self):
        self.child = None
        self.sock = None

    def start(self):
        self.sock, remote = socket.socketpair()
        with remote:
            python3 = Path(sys.executable).with_name("python3")
            exe = (
                python3 if python3.exists() and python3.samefile(sys.executable) else sys.executable
            )
            # On site the site runtime requires CPython 3.10. Keep the standard
            # library SQLite subprocess on the image's 3.11 to retain setlimit().
            # The socket transports plain values only, never code objects.
            if not hasattr(sqlite3.Connection, "setlimit"):
                exe = Path("/usr/local/bin/python3.11")
                if not exe.is_file():
                    raise RuntimeError("SQLite worker requires Python >=3.11 for setlimit")
            self.child = subprocess.Popen(
                [exe, "-I", "-S", __file__, str(remote.fileno())],
                pass_fds=(remote.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        if self.child is not None:
            if self.child.poll() is None:
                self.child.kill()
            self.child.wait()
            self.child = None

    def run(self, args, deadline):
        try:
            if self.child is None or self.child.poll() is not None:
                self.close()
                self.start()
            _send(self.sock, args, deadline)
            reply = _receive(self.sock, deadline)
            _remaining(deadline)
            return reply
        except BaseException:
            # Discard the socket, including any partly written result. A fresh
            # interpreter is started on the next checkout of this slot.
            self.close()
            raise


def _pool():
    slots = queue.LifoQueue()
    for _ in range(4):
        slots.put(_Slot())
    return slots


_slots = _pool()


def _after_fork():
    global _slots
    _slots = _pool()


def close_pool():
    """Release idle workers, e.g. before exit or during isolated tests."""
    idle = []
    while True:
        try:
            slot = _slots.get_nowait()
        except queue.Empty:
            break
        slot.close()
        idle.append(slot)
    for slot in idle:
        _slots.put(slot)


if __name__ != "__main__":
    atexit.register(close_pool)
    os.register_at_fork(after_in_child=_after_fork)


def _bounded(text, clipped=False, *, limit=MAX_OBSERVATION_CHARS, tokenizer=None):
    def fits(value):
        if len(value) > limit:
            return False
        if tokenizer is None:
            return len(value.encode("utf-8")) <= min(limit, MAX_OBSERVATION_BYTES)
        tokens = tokenizer.encode(value, add_special_tokens=False)
        return len(getattr(tokens, "ids", tokens)) <= MAX_OBSERVATION_TOKENS

    if not clipped and fits(text):
        return text
    lo, hi = 0, min(len(text), limit - len(_TRUNCATED))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(text[:mid] + _TRUNCATED):
            lo = mid
        else:
            hi = mid - 1
    result = text[:lo] + _TRUNCATED
    if not fits(result):
        raise ValueError("tokenizer cannot encode the truncation marker within budget")
    return result


def _preview(rows, columns, more, tokenizer):
    if not rows:
        return "EMPTY RESULT", "Status: OK | Total rows: 0 (EMPTY RESULT)"
    shown = [
        tuple(v[:MAX_OBSERVATION_CHARS] if isinstance(v, (str, bytes)) else v for v in row)
        for row in rows[:MAX_ROWS]
    ]
    total = f">={MAX_ROWS + 1}" if more else str(len(rows))
    text = (
        f"Status: OK | Total rows: {total} (showing first {len(shown)})"
        f" | Columns: {list(columns)!r} | Rows: {shown!r}"
    )
    return "OK", _bounded(text, more or len(rows) > MAX_ROWS, tokenizer=tokenizer)


def run_sql(
    db_path: str | Path,
    sql: str,
    *,
    preview_only: bool = False,
    tokenizer=None,
    max_rows: int = MAX_EX_ROWS,
) -> SQLResult:
    """Use preview_only only for exploration. Oversized EX queries fail closed."""
    started = time.monotonic()
    deadline = started + WORKER_TIMEOUT_S

    def failure(message: str) -> SQLResult:
        observation = _bounded("Status: ERROR | " + message, limit=200, tokenizer=tokenizer)
        return SQLResult("ERROR", (), (), observation, time.monotonic() - started, message)

    if not isinstance(sql, str) or not sql.strip():
        return failure("Expected a non-empty SQL string")
    if not 1 <= max_rows <= MAX_EX_ROWS:
        raise ValueError("invalid EX row cap")
    try:
        slot = _slots.get(timeout=_remaining(deadline))
        try:
            rows, columns, more, error = slot.run(
                (str(Path(db_path).resolve()), sql, preview_only, max_rows), deadline
            )
        finally:
            _slots.put(slot)
    except (TimeoutError, queue.Empty):
        return failure(f"Worker timeout ({WORKER_TIMEOUT_S}s)")
    except (OSError, EOFError, ValueError) as exc:
        return failure(f"SQLite worker error: {type(exc).__name__}")
    if error:
        return failure(error)
    status, observation = _preview(rows, columns, more, tokenizer)
    return SQLResult(status, rows, columns, observation, time.monotonic() - started, has_more=more)


if __name__ == "__main__":
    _worker()
