"""Keep a trajectory's EX separate from any intermediate signals carried through veRL."""

import math
import re

import torch

from verl_sqlagent.algo.mt_sql_credit import Turn, assistant_spans, mt_sql_credit, turns_from_trace

# The five step cases are {-0.05,0,+0.03,+0.05} and invalid.
# The reserved value denotes invalid. It is decoded to zero before group centering.
VOID = -0.01
SIGNALS = (-0.05, 0.0, 0.03, 0.05)
OUTCOMES = (-0.2, 0.0, 1.0)


def _checked(value, choices):
    value = float(value)
    for expected in choices:
        if math.isclose(value, expected, abs_tol=1.0e-7, rel_tol=0):
            return expected
    raise ValueError(f"invalid reward code {value}")


def observation_layout(texts):
    """Classify only the trusted tool wrappers, never assistant text or SQL cell values."""
    layout = []
    for text in texts:
        _, sep, content = text.partition("<tool_response>")
        if not sep:
            raise ValueError("missing observation boundary")
        body = content.lstrip()
        m = re.match(r"Status: (OK|ERROR|EMPTY RESULT)(?=\s|\|)", body)
        if body.startswith("Status: OK | Total rows: 0 (EMPTY RESULT)"):
            layout.append("EMPTY RESULT")
        elif m:
            layout.append(m[1])
        elif body.startswith(
            ("Unknown function '", "Invalid JSON in arguments for '", "Error executing tool '")
        ):
            # The upstream parser returned a tool response without calling SQLiteTool.
            layout.append(None)
        else:
            raise ValueError("cannot identify observed tool result")
    return layout


def markers(trace, layout, terminal):
    """Use the SQLiteTool records as the sole source of the actual step rewards."""
    outcome = _checked(terminal, OUTCOMES)
    used = 0
    aligned = []
    for status in layout:
        if status is None:
            aligned.append({"valid_call": False, "recovered": False})
            continue
        if used >= len(trace) or trace[used]["status"] != status:
            raise ValueError("observations and tool trace disagree")
        aligned.append(trace[used])
        used += 1
    # ToolAgentLoop can run the final tool, then discover there is no space to
    # append its observation. In that case preserve only the final format penalty.
    if used != len(trace) and not (used + 1 == len(trace) and outcome == -0.2):
        raise ValueError("unexpected trailing tool execution")
    turns = turns_from_trace(aligned, "")[:-1]
    return [VOID if t.kind == "void" else t.step for t in turns]


def encode(mask, rewards, codes, terminal):
    """Write each code on the final assistant token preceding that observation."""
    if (
        mask.ndim != 1
        or rewards.shape != mask.shape
        or not len(mask)
        or not mask[0]
        or not mask[-1]
    ):
        raise ValueError("native output must start and end with an assistant span")
    spans = assistant_spans(mask)
    if len(codes) != len(spans) - 1 or not rewards.is_floating_point():
        raise ValueError("wrong number of exploration signals")
    if rewards[:-1].count_nonzero() or _checked(rewards[-1], OUTCOMES) != _checked(
        terminal, OUTCOMES
    ):
        raise ValueError("unexpected native terminal reward")
    result = rewards.clone()
    for code, (_, end) in zip(codes, spans[:-1], strict=True):
        result[end - 1] = _checked(code, (*SIGNALS, VOID))
    return result


def decode(rewards, mask):
    """Return a terminal-only tensor and exactly one record per assistant span."""
    if rewards.ndim != 2 or rewards.shape != mask.shape or not rewards.is_floating_point():
        raise ValueError("expected a two-dimensional floating reward tensor and mask")
    clean = torch.zeros_like(rewards)
    records = []
    for i, r in enumerate(rewards):
        spans = assistant_spans(mask[i])
        ends = [e - 1 for _, e in spans]
        if r.count_nonzero() != r[ends].count_nonzero():
            raise ValueError("signal on an observation, padding, or span interior")
        final = ends[-1]
        outcome = _checked(r[final], OUTCOMES)
        clean[i, final] = r[final]
        turns = []
        for end in ends[:-1]:
            step = _checked(r[end], (*SIGNALS, VOID))
            turns.append(Turn("void") if step == VOID else Turn("tool", step))
        turns.append(Turn("void" if outcome == -0.2 else "solution"))
        records.append(turns)
    return clean, records


@torch.no_grad()
def estimate(token_level_rewards, response_mask, index, config=None, **kwargs):
    clean, records = decode(token_level_rewards, response_mask)
    return mt_sql_credit(clean, response_mask, index, config, turn_records=records, **kwargs)
