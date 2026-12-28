"""Score one final assistant answer against cached gold, with no model dependency."""

import json
import re

from verl_sqlagent.env.sql_normalize import extract_solution
from verl_sqlagent.env.sqlite_sandbox import run_sql
from verl_sqlagent.rewards.ex_grader import decode_rows, grade_rows, result_hash


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """The naive manager calls by keyword. Never derive a DB path from model text."""
    info = extra_info or {}
    cache = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    missing = not cache.get("executable", True)
    if missing and not (
        info.get("evaluation_only")
        and data_source in {"test_bird", "test_spider", "test_spider_real"}
    ):
        raise ValueError("cannot grade an unexecutable gold query")
    gold = None if missing else decode_rows(cache["gold_rows"])
    if not missing and result_hash(gold) != cache["gold_hash"]:
        raise ValueError("gold cache hash mismatch")

    # veRL's num_turns includes user messages. It is not the assistant budget.
    trace = info.get("sql_trace", [])
    calls = max(len(trace), int(info.get("tool_call_count", 0)))
    turns = info.get("assistant_turns", calls + 1)
    valid_turn = 1 <= turns <= 5 and calls < turns
    text = info.get("final_assistant_text", solution_str)
    # Native max_parallel_calls=1 may skip extra calls in an earlier assistant
    # message. An untrusted closing tag cannot turn those into executed calls.
    if isinstance(text, str):
        outside = re.sub(r"<(tool_response|observation)>.*?</\1>", "", text, flags=re.S)
        requested = len(re.findall(r"<\s*tool_call\b", outside, flags=re.I))
        if requested > calls or ("final_assistant_text" in info and outside != text):
            valid_turn = False
    sql = extract_solution(text) if valid_turn else None
    result = run_sql(info["db_path"], sql) if sql else None
    passed = result is not None and result.status != "ERROR"
    if missing:
        # A frozen reference failure remains in the denominator and cannot earn credit.
        metrics = {
            "ex": False,
            "multiset_match": None,
            "is_empty_gold": None,
            "non_empty_ex": None,
            "result_hash": result_hash(result.rows) if passed else None,
        }
    else:
        metrics = grade_rows(result.rows if passed else None, gold)
    return {
        "score": float(metrics["ex"]) if sql else -0.2,
        "format_ok": sql is not None,
        "tool_call_count": calls,
        "status": result.status if result else "INVALID",
        **metrics,
    }
