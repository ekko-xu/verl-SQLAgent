"""Validate the copied inputs as one read-only set, then publish new files only."""

import json
import os
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from verl_sqlagent.data.prepare_datasets import verify_manifest
from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.m1.runtime import sha

EXPORTS = "6e41f769bef42e34fc620d80ce567b4239c76a0c27bde95ca2e3e6b5674db62a"
EXPECTED = {
    "train": (60, 5834),
    "val": (9, 705),
    "test_bird": (11, 1534),
    "test_spider": (20, 1034),
    "test_spider_real": (19, 508),
}
ORIGINAL = Path("/srv/example/verl-SQLAgent/data/processed")


def inventory(directory, config):
    manifest = directory / "splits_manifest.json"
    exports = directory / "exports.json"
    if sha(manifest) != MANIFEST or sha(exports) != EXPORTS:
        raise ValueError("unexpected manifest or export index")
    exp = json.loads(exports.read_bytes())
    if exp["manifest"] != MANIFEST or exp["tools_sha256"] != sha(config):
        raise ValueError("tool or manifest mismatch")
    return json.loads(manifest.read_bytes()), exp


def verify_parquet(directory, meta, name, ref, *, rebind_to=None):
    """Check both paths of each row. Never allow a test file into the trainer."""
    if name not in {"train", "val", "val-200"}:
        raise ValueError("no training export allowed for test dbs")
    file = directory / f"{name}.parquet"
    if sha(file) != ref["sha256"]:
        raise ValueError(f"bad parquet: {name}")
    split = name.split("-")[0]
    info = meta["splits"][split]
    gold = (meta["val_subset"] if name == "val-200" else info)["gold"]
    if sha(directory / gold["path"]) != gold["sha256"]:
        raise ValueError(f"bad gold: {name}")
    rows = pq.read_table(file).to_pylist()
    if len(rows) != ref["rows"]:
        raise ValueError("incorrect row count")
    with (directory / gold["path"]).open() as f:
        for i, (row, line) in enumerate(zip(rows, f, strict=True)):
            q = json.loads(line)
            item = row["extra_info"]
            db = item["db_id"]
            rel = meta["databases"][db]["path"]
            src = str(ORIGINAL / rel)
            if (
                item["split"] != split
                or q["split"] != split
                or item["index"] != i
                or db != q["db_id"]
                or db not in info["db_ids"]
                or item["question_id"] != q["question_id"]
                or not q["executable"]
                or rel != f"train_databases/{db}.sqlite"
                or item["db_path"] != src
                or item["tools_kwargs"] != {"execute_sql": {"create_kwargs": {"db_path": src}}}
                or json.loads(row["reward_model"]["ground_truth"])
                != {k: q[k] for k in ("gold_hash", "gold_rows")}
            ):
                raise ValueError(f"invalid row binding {name} #{i}")
            if rebind_to is not None:
                dest = (rebind_to / rel).resolve(strict=True)
                if dest != rebind_to / rel:
                    raise ValueError("refuse redirected database")
                item["db_path"] = str(dest)
                item["tools_kwargs"]["execute_sql"]["create_kwargs"]["db_path"] = str(dest)
    return rows


def verified_copy(directory, stage, config):
    meta, exports = inventory(directory, config)
    files = ["splits_manifest.json", "splits_manifest.sha256", "exports.json"]
    files += [s[k]["path"] for s in meta["splits"].values() for k in ("gold", "source")]
    files += [meta["val_subset"]["gold"]["path"]]
    files += [f"{name}.parquet" for name in exports["files"]]
    files += [ref["path"] for ref in meta["databases"].values()]
    pending = []
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".verify-") as scratch:
        root = Path(scratch)
        for rel in files:
            dest = directory / rel
            if dest.exists():
                source = dest
            else:
                source = stage / rel
                pending.append((source, dest))
            if source.resolve(strict=True) != source or not source.is_file():
                raise ValueError(f"expected regular file {source}")
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            os.link(source, root / rel)
        print("verifying raw rows, gold caches, disjoint dbs and SQLite digests", flush=True)
        checked = verify_manifest(root / files[0])
        counts = {s: (len(i["db_ids"]), i["sample_count"]) for s, i in checked["splits"].items()}
        if counts != EXPECTED or len(checked["databases"]) != 100:
            raise ValueError("unexpected frozen data")
        print("verifying parquet bindings", flush=True)
        for key, ref in exports["files"].items():
            verify_parquet(root, checked, key, ref)
        for source, dest in pending:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.parent.resolve() != dest.parent:
                raise ValueError("unexpected parent")
            os.link(source, dest)
            source.unlink()
        return {
            "manifest_sha256": MANIFEST,
            "exports_sha256": EXPORTS,
            "tools_sha256": exports["tools_sha256"],
            "files": len(files),
            "new_files": len(pending),
            "total_bytes": sum((root / f).stat().st_size for f in files),
            "databases": len(meta["databases"]),
            "db_and_sample_counts": counts,
            "parquets": exports["files"],
            "validation": "all hashes, partitions, source, gold and parquet bindings passed",
        }
