"""Timed sequential sandbox replay on the frozen val sample. No model inference."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.env.sqlite_sandbox import run_sql  # noqa: E402
from verl_sqlagent.m1 import runtime  # noqa: E402
from verl_sqlagent.m1.day1_data import PROCESSED, validation_inputs  # noqa: E402
from verl_sqlagent.rewards.verl_reward import compute_score  # noqa: E402


def main():
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    if torch.cuda.device_count():
        raise ValueError("expected hidden CUDA devices")
    rows, protocol = validation_inputs()
    gold = [json.loads(line) for line in (PROCESSED / "val-200.gold.jsonl").open()]
    fast = Tokenizer.from_file(str(runtime.MODEL / "tokenizer.json"))
    checker = AutoTokenizer.from_pretrained(runtime.MODEL, local_files_only=True)
    measured = []
    for row, q in zip(rows, gold, strict=True):
        meta = row["extra_info"]
        start = time.perf_counter_ns()
        result = run_sql(meta["db_path"], q["gold_sql"], preview_only=True, tokenizer=fast)
        ms = (time.perf_counter_ns() - start) / 1e6
        observed = result.observation
        n = len(checker.encode(observed, add_special_tokens=False))
        if n > 250 or len(observed) > 900 or len(result.rows) > 10:
            raise ValueError("unbounded observation")
        measured.append(
            {
                "index": meta["index"],
                "db_id": q["db_id"],
                "question_id": q["question_id"],
                "preview_ms": ms,
                "preview_status": result.status,
                "n_rows": len(result.rows),
                "n_chars": len(observed),
                "n_tokens": n,
                "has_more": result.has_more,
            }
        )
    for item, row, q in zip(measured, rows, gold, strict=True):
        answer = "<solution>" + q["gold_sql"] + "</solution>"
        start = time.perf_counter_ns()
        score = compute_score(
            row["data_source"], answer, row["reward_model"]["ground_truth"], row["extra_info"]
        )
        item["grade_ms"] = (time.perf_counter_ns() - start) / 1e6
        item["replay_match"] = score["ex"]
        item["grade_status"] = score["status"]
    stats = {
        "n": len(measured),
        "maxima": {k: max(x[k] for x in measured) for k in ("n_rows", "n_tokens", "n_chars")},
        "previews": dict(Counter(r["preview_status"] for r in measured)),
        "replay_match": sum(x["replay_match"] for x in measured),
        "more_than_10_rows": sum(x["has_more"] for x in measured),
    }
    for k in ("preview_ms", "grade_ms"):
        a = np.array([x[k] for x in measured])
        stats[k] = {
            "mean": a.mean(),
            "p50": np.median(a),
            "p95": np.percentile(a, 95),
            "max": a.max(),
            "below_5_ms": int((a < 5).sum()),
            "slowest_5pct_time_fraction": np.sort(a)[-10:].sum() / a.sum(),
        }
    report = {"git": runtime.git(), "protocol": protocol, "summary": stats, "samples": measured}
    print(json.dumps(stats, indent=2), flush=True)
    runtime.check_space()
    (runtime.OUT / "val_sql_replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
