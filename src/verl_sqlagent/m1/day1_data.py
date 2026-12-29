"""Read only the pinned validation sample and validate its relationship to the gold cache."""

import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from verl_sqlagent.m1.runtime import ROOT, SINGLE, sha

PROCESSED = ROOT / "data/processed"
MANIFEST = "70e8c9cecfd5780e1cad6a647ba61fe88759e3b99764c1167f7a0eaafed347a4"


def validation_inputs():
    manifest = PROCESSED / "splits_manifest.json"
    if sha(manifest) != MANIFEST:
        raise ValueError("M1 freeze changed")
    meta = json.loads(manifest.read_bytes())
    exports = json.loads((PROCESSED / "exports.json").read_bytes())
    file = PROCESSED / "val-200.parquet"
    subset = meta["val_subset"]
    gold = PROCESSED / subset["gold"]["path"]
    if (
        exports["manifest"] != MANIFEST
        or sha(file) != exports["files"]["val-200"]["sha256"]
        or sha(gold) != subset["gold"]["sha256"]
        or sha(ROOT / "configs/tools_sqlite.yaml") != exports["tools_sha256"]
    ):
        raise ValueError("changed M1 files")
    rows = pq.read_table(file).to_pylist()
    sample = [json.loads(line) for line in gold.open()]
    seen = set()
    for index, (row, q) in enumerate(zip(rows, sample, strict=True)):
        item = row["extra_info"]
        db = item["db_id"]
        key = (db, item["question_id"])
        local = PROCESSED / meta["databases"][db]["path"]
        path = (
            Path("/srv/example/verl-SQLAgent/data/processed") / meta["databases"][db]["path"]
            if SINGLE
            else local
        )
        if (
            key in seen
            or key != (q["db_id"], q["question_id"])
            or index != item["index"]
            or item["split"] != "val"
            or q["split"] != "val"
            or db not in meta["splits"]["val"]["db_ids"]
            or item["db_path"] != str(path)
            or item["tools_kwargs"] != {"execute_sql": {"create_kwargs": {"db_path": str(path)}}}
            or json.loads(row["reward_model"]["ground_truth"])
            != {k: q[k] for k in ("gold_hash", "gold_rows")}
            or not row["prompt"][0]["content"].endswith(
                f"Evidence: {q['evidence'] or ''}\nQuestion: {q['question']}"
            )
        ):
            raise ValueError("unexpected inputs for val-200")
        if SINGLE:
            if local.resolve() != PROCESSED / "train_databases" / f"{db}.sqlite":
                raise ValueError("unexpected local SQLite path")
            item["db_path"] = str(local)
            item["tools_kwargs"]["execute_sql"]["create_kwargs"]["db_path"] = str(local)
        seen.add(key)
    if len(seen) != 200 or Counter(k[0] for k in seen) != subset["db_counts"]:
        raise ValueError("validation sample changed")
    for db in subset["db_counts"]:
        ref = meta["databases"][db]
        if sha(PROCESSED / ref["path"]) != ref["sha256"]:
            raise ValueError("validation database changed")
    return rows, {
        "manifest": MANIFEST,
        "val200": sha(file),
        "tools": exports["tools_sha256"],
        "temperature": 0.8,
        "top_p": 0.95,
        "seed": 42,
        "G": 8,
        "max_prompt": 2048,
        "max_response": 3072,
        "single": "greedy",
        "multi": "native_tool_agent",
        "frozen": True,
    }
