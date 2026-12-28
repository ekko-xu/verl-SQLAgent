"""Small pure-CPU helpers for joining veRL measurements to their decoded trajectories."""

import hashlib
from itertools import groupby

import numpy as np


def trace_key(logp, mask):
    """Use the recomputed (pre-update) log probabilities as a per-sample fingerprint."""
    mask = np.asarray(mask, dtype=bool)
    valid = np.asarray(logp, dtype="<f4")[mask]
    if not len(valid) or not np.isfinite(valid).all():
        raise ValueError("invalid training likelihoods")
    return hashlib.sha256(valid.tobytes()).hexdigest()


def segments(tokens, mask, decode):
    if len(tokens) != len(mask) or not tokens or any(v not in (0, 1) for v in mask):
        raise ValueError("malformed response mask")
    result = []
    pos = 0
    for value, group in groupby(mask):
        end = pos + sum(1 for _ in group)
        result.append(
            {"start": pos, "end": end, "mask": int(value), "text": decode(tokens[pos:end])}
        )
        pos = end
    return result


def verify_observations(spans, expected):
    text = "".join(x["text"] for x in spans)
    masked = [x for x in spans if x["mask"] == 0]
    # Check the independently decoded boundaries too, not just the sum of the mask.
    if (
        len(masked) != expected
        or text.count("<tool_response>") != expected
        or text.count("</tool_response>") != expected
    ):
        return False
    return all(
        x["text"].count("<tool_response>") == x["text"].count("</tool_response>") == 1
        and "Status:" in x["text"]
        for x in masked
    )
