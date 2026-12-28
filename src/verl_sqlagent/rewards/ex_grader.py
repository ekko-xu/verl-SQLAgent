"""Grade exact SQLite row sets. Keep duplicates for a separate diagnostic."""

import base64
import hashlib
import json
from collections import Counter


def _encode(value):
    if isinstance(value, bytes):
        return {"blob": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float):
        # SQLite may produce +/-inf. Python's set equality also equates 1.0 with 1.
        return int(value) if value.is_integer() else {"real": value.hex()}
    if value is None or isinstance(value, (str, int)):
        return value
    raise TypeError(f"unsupported SQLite value: {type(value)!r}")


def _decode(value):
    if isinstance(value, dict):
        if value.keys() == {"blob"}:
            return base64.b64decode(value["blob"], validate=True)
        if value.keys() == {"real"}:
            return float.fromhex(value["real"])
        raise ValueError("invalid encoded SQLite value")
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise ValueError("invalid SQLite scalar")


def encode_rows(rows):
    return [[_encode(v) for v in row] for row in rows]


def decode_rows(encoded):
    if not isinstance(encoded, list) or any(not isinstance(row, list) for row in encoded):
        raise ValueError("gold_rows must be a list of rows")
    return [tuple(_decode(v) for v in row) for row in encoded]


def result_hash(rows):
    """Stable execution-vote key. Never use a digest alone to award EX."""
    unique = {json.dumps(row, separators=(",", ":")) for row in encode_rows(rows)}
    return hashlib.sha256("\n".join(sorted(unique)).encode("ascii")).hexdigest()


def grade_rows(pred_rows, gold_rows):
    """None means execution failed. An empty iterable means successful execution."""
    gold = Counter(map(tuple, gold_rows))
    pred = None if pred_rows is None else Counter(map(tuple, pred_rows))
    ex = pred is not None and pred.keys() == gold.keys()
    return {
        "ex": ex,
        "multiset_match": pred is not None and pred == gold,
        "is_empty_gold": not gold,
        "non_empty_ex": ex if gold else None,
        "result_hash": result_hash(pred) if pred is not None else None,
    }
