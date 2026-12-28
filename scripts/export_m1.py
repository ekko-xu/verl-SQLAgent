"""Generate training and validation files, measure real cached-gold grading on val-200."""

import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import yaml
from receive_data import ROOT, check_space, digest

sys.path.insert(0, str(ROOT / "src"))
from verl_sqlagent.data import prepare_datasets as data  # noqa: E402
from verl_sqlagent.data.export_verl_parquet import verl_record, write_records  # noqa: E402
from verl_sqlagent.data.prompt_budget import MAX_PROMPT, bounded_prompt, chat_ids, single_turn  # noqa: E402
from verl_sqlagent.env.schema_builder import build_schema  # noqa: E402
from verl_sqlagent.rewards.verl_reward import compute_score  # noqa: E402

OUT = ROOT / "data/processed"
LOG = ROOT / "artifacts/m1"


def export():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["SQLAGENT_TOKENIZER_PATH"], local_files_only=True
    )
    tools = [
        yaml.safe_load((ROOT / "configs/tools_sqlite.yaml").read_text())["tools"][0]["tool_schema"]
    ]

    def count(prompt):
        return len(chat_ids(tokenizer, prompt, tools))

    path = OUT / "splits_manifest.json"
    print("verifying", digest(path), flush=True)
    manifest = data.verify_manifest(path)
    info = {
        "manifest": digest(path),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "tools_sha256": digest(ROOT / "configs/tools_sqlite.yaml"),
        "files": {},
    }
    ddl = {}
    for name in ["val-200", "val", "train"]:
        check_space(250_000_000)
        split = "train" if name == "train" else "val"
        ref = (manifest["val_subset"] if name == "val-200" else manifest["splits"][split])["gold"]
        samples = data._read_jsonl(OUT, ref)
        rows, stats = [], []
        for i, q in enumerate(samples):
            db = q["db_id"]
            if q["split"] != split or not manifest["source_versions"][split].startswith(
                "birdsql/bird23-train-filtered@"
            ):
                raise ValueError("expected pinned train or val")
            dbpath = OUT / manifest["databases"][db]["path"]
            if db not in ddl:
                ddl[db] = build_schema(dbpath)
            prompt, original, variant = bounded_prompt(ddl[db], q["question"], q["evidence"], count)
            n = count(prompt) if variant != "full" else original
            if n > MAX_PROMPT or len(chat_ids(tokenizer, single_turn(prompt))) > MAX_PROMPT:
                raise ValueError("prompt overflow")
            rows.append(verl_record(q, dbpath, i, prompt))
            stats.append([q["question_id"], n, original, variant])
            if (i + 1) % 500 == 0:
                print(name, i + 1, flush=True)
        file = OUT / f"{name}.parquet"
        write_records(rows, file)
        if pq.read_table(file).to_pylist() != rows:
            raise ValueError("Parquet readback does not match")
        summary = {
            "sha256": digest(file),
            "rows": len(rows),
            "max_prompt_tokens": max(s[1] for s in stats),
            "original_max": max(s[2] for s in stats),
            "schema_modes": dict(Counter(s[3] for s in stats)),
        }
        info["files"][name] = summary
        print(name, summary, flush=True)
        (LOG / f"{name}.lengths.json").write_text(json.dumps(stats) + "\n")
        if name == "val-200":
            latency(rows, samples, info["manifest"])
    check_space(1000000)
    (OUT / "exports.json").write_text(json.dumps(info, indent=2) + "\n")


def latency(rows, samples, manifest):
    results = []
    for q, r in zip(samples, rows, strict=True):
        pred = "<solution>" + q["gold_sql"] + "</solution>"
        start = time.perf_counter_ns()
        out = compute_score(
            r["data_source"], pred, r["reward_model"]["ground_truth"], r["extra_info"]
        )
        elapsed = (time.perf_counter_ns() - start) / 1e6
        results.append(
            {
                "id": q["question_id"],
                "db": q["db_id"],
                "ms": elapsed,
                "status": out["status"],
                "format_ok": out["format_ok"],
                "exact_replay": out["ex"],
            }
        )
    values = [r["ms"] for r in results]
    summary = {
        "n": len(values),
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": max(values),
        "format_ok": sum(x["format_ok"] for x in results),
        "exact_replays": sum(x["exact_replay"] for x in results),
    }
    print("cached-gold wall ms, sequential SQL replay only (no model)", summary, flush=True)
    check_space(1000000)
    (LOG / "val-200.latency.json").write_text(
        json.dumps({"manifest": manifest, "summary": summary, "samples": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    export()
