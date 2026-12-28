"""Freeze verified inputs and all gold results once. Resume at database boundaries."""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from receive_data import LOG, RAW, ROOT, check_space, digest

sys.path.insert(0, str(ROOT / "src"))
from verl_sqlagent.data import prepare_datasets as data  # noqa: E402

OUT = ROOT / "data/processed"
AUDIT = ROOT / "artifacts/m1/gold"
FILES = {
    "train": ("bird_train.jsonl", 6601),
    "test_bird": ("bird_dev.json", 1534),
    "test_spider": ("spider_dev.parquet", 1034),
    "test_spider_real": ("spider_realistic.json", 508),
}


def sources():
    splits, versions, inputs = {}, {}, {}
    for split, (name, count) in FILES.items():
        path = RAW / name
        meta = json.loads((LOG / f"{name}.meta.json").read_bytes())
        receipt = json.loads((LOG / f"{name}.json").read_bytes())
        if receipt["sha256"] != digest(path) or receipt["revision"] != meta["sha"]:
            raise ValueError("source hash or revision mismatch")
        inputs[name] = receipt
        versions[split] = f"{meta['id']}@{meta['sha']}"
        if name.endswith(".parquet"):
            rows = pq.read_table(path).to_pylist()
        elif name.endswith(".jsonl"):
            rows = [json.loads(line) for line in path.open()]
        else:
            rows = json.loads(path.read_bytes())
        if len(rows) != count:
            raise ValueError(f"unexpected {split} size")
        normalized = [
            {
                "db_id": q["db_id"],
                "question": q["question"],
                "question_id": q.get("question_id", i),
                "evidence": q.get("evidence", ""),
                "difficulty": q.get("difficulty", "unknown"),
                "gold_sql": q["SQL"] if "SQL" in q else q["query"],
                "split": split,
            }
            for i, q in enumerate(rows)
        ]
        if split == "train":
            splits.update(data.split_by_db(normalized, seed=42))
            versions["val"] = versions["train"]
        else:
            splits[split] = normalized
    ids = data.check_disjoint(splits)
    if [len(ids[k]) for k in data.SPLITS] != [60, 9, 11, 20, 19] or not ids[
        "test_spider_real"
    ] <= ids["test_spider"]:
        raise ValueError("unexpected DB inventory")
    print(
        "pre-filter db_id isolation passed",
        {k: [len(v), len(splits[k])] for k, v in ids.items()},
        flush=True,
    )
    return splits, versions, inputs


def inventory(inputs):
    paths, expected = {}, {}
    for name in ["bird_train", "bird_dev", "spider_data"]:
        receipt = json.loads((LOG / f"{name}.extracted.json").read_bytes())
        for db, meta in receipt.pop("databases").items():
            if db in paths or Path(db).name != db or meta["file"] != f"{db}.sqlite":
                raise ValueError("unexpected inventory")
            folder = "train_databases" if name == "bird_train" else "databases"
            paths[db] = OUT / folder / meta["file"]
            expected[db] = meta["sha256"]
        inputs[name + ".zip"] = receipt
    return paths, expected


def build_cache(expected, code):
    def cache(split, questions, paths):
        by_db = defaultdict(list)
        for q in questions:
            by_db[q["db_id"]].append(q)

        def execute(db):
            key = hashlib.sha256(
                json.dumps([split, by_db[db], expected[db], code], sort_keys=True).encode()
            ).hexdigest()
            file = AUDIT / f"{split}-{db}.json"
            checksum = file.with_suffix(".sha256")
            if (
                file.is_file()
                and checksum.is_file()
                and digest(file) == checksum.read_text().strip()
            ):
                obj = json.loads(file.read_bytes())
                if obj["key"] == key:
                    return obj
            rows = []
            kept, removed = data._gold_cache(split, by_db[db], paths, audit=rows)
            obj = {"key": key, "kept": kept, "removed": removed, "audit": rows}
            payload = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
            check_space(len(payload) + 4096)
            tmp = file.with_suffix(".part")
            tmp.write_bytes(payload)
            tmp.replace(file)
            checksum.write_text(digest(file) + "\n")
            return obj

        kept, counts, audit = {}, Counter(), []
        with ThreadPoolExecutor(max_workers=4) as workers:
            futures = {workers.submit(execute, db): db for db in by_db}
            for i, future in enumerate(as_completed(futures)):
                obj = future.result()
                for row in obj["kept"]:
                    kept[row["db_id"], row["question_id"]] = row
                counts.update(obj["removed"])
                audit.extend(obj["audit"])
                print(
                    split,
                    i + 1,
                    "/",
                    len(by_db),
                    "completed",
                    len(audit),
                    "kept",
                    len(kept),
                    "filtered",
                    dict(counts),
                    flush=True,
                )
        check_space(500_000_000)
        latency = np.array([q["elapsed_s"] for q in audit]) * 1000
        stats = {
            "input": len(questions),
            "retained": len(kept),
            "filtered": dict(counts),
            "status": dict(Counter(q["status"] for q in audit)),
            "issue": dict(Counter(q["reason"] for q in audit if q["reason"])),
            "ms": {
                "mean": latency.mean(),
                "p50": np.median(latency),
                "p95": np.percentile(latency, 95),
                "max": latency.max(),
            },
        }
        print(split, json.dumps(stats), flush=True)
        (AUDIT / f"{split}.summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        ordered = [kept[k] for q in questions if (k := (q["db_id"], q["question_id"])) in kept]
        return ordered, dict(counts)

    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    splits, versions, inputs = sources()
    if args.check_inputs:
        return
    path = OUT / "splits_manifest.json"
    if path.exists():
        data.verify_manifest(path)
        print("verified existing freeze", digest(path), flush=True)
        return
    paths, expected = inventory(inputs)
    if set(paths) != set.union(*data.check_disjoint(splits).values()):
        raise ValueError("unexpected databases")
    check_space(1_200_000_000)
    AUDIT.mkdir(exist_ok=True, parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    code = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            Path(__file__).resolve(),
            Path(data.__file__),
            ROOT / "src/verl_sqlagent/env/sqlite_sandbox.py",
            ROOT / "src/verl_sqlagent/rewards/ex_grader.py",
        ]
    }
    provenance = {
        "git": commit,
        "inputs": inputs,
        "sqlite_sha256": expected,
        "seed": 42,
        "sqlite_version": sqlite3.sqlite_version,
        "code": code,
        "training_difficulty": "absent in published filtered train; kept as unknown",
        "filter": "train and val only, failures or wall time >2 s; full frozen denominators",
    }
    print("commit", commit, "checking all SQLite SHA-256 values before execution", flush=True)
    data.prepare_splits(
        OUT,
        splits,
        paths,
        source_versions=versions,
        provenance=provenance,
        val_size=200,
        cache_fn=build_cache(expected, code),
    )
    print(
        "verified manifest",
        digest(path),
        "elapsed",
        round(time.monotonic() - started, 2),
        flush=True,
    )


if __name__ == "__main__":
    main()
