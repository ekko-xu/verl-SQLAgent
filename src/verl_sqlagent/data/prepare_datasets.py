"""Offline split checks and gold cache for local fixtures and pinned inputs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

from verl_sqlagent.env.sqlite_sandbox import run_sql
from verl_sqlagent.rewards.ex_grader import decode_rows, encode_rows, result_hash

SPLITS = ("train", "val", "test_bird", "test_spider", "test_spider_real")
DEVELOPMENT = {"train", "val"}


def split_by_db(questions, *, val_dbs=9, seed=42):
    """Split BIRD training questions by whole databases, independently of row order."""
    questions = list(questions)
    if any(q.get("split", "train") != "train" for q in questions):
        raise ValueError("only train questions may be repartitioned")
    ids = sorted({q["db_id"] for q in questions})
    if not 0 < val_dbs < len(ids):
        raise ValueError("both train and val require at least one database")
    held_out = set(Random(seed).sample(ids, val_dbs))
    parts = {"train": [], "val": []}
    for q in questions:
        split = "val" if q["db_id"] in held_out else "train"
        parts[split].append({**q, "split": split})
    return parts


def stratified_sample(questions, size, *, seed=42, field="difficulty"):
    """Fixed-size, proportional sample using largest remainders."""
    buckets = defaultdict(list)
    for q in questions:
        buckets[q.get(field, "unknown")].append(q)
    total = sum(map(len, buckets.values()))
    if not 0 < size <= total:
        raise ValueError("invalid sample size")
    quota = {key: size * len(bucket) for key, bucket in buckets.items()}
    order = sorted(quota, key=lambda key: (-(quota[key] % total), key))
    extra = size - sum(value // total for value in quota.values())
    rng = Random(seed)
    sample = []
    for i, key in enumerate(order):
        bucket = sorted(buckets[key], key=lambda q: (q["db_id"], str(q["question_id"])))
        sample.extend(rng.sample(bucket, quota[key] // total + (i < extra)))
    rng.shuffle(sample)
    return sample


def check_disjoint(splits):
    """Check raw questions *before* filtering or running any SQL."""
    if set(splits) != set(SPLITS):
        raise ValueError("expected all five splits")
    ids = {}
    for split, samples in splits.items():
        seen = set()
        ids[split] = set()
        for sample in samples:
            db = sample["db_id"]
            if not isinstance(db, str) or not db.strip() or db != db.strip():
                raise ValueError("invalid db_id")
            if sample.get("split", split) != split:
                raise ValueError(f"wrong split for {db}")
            key = (db, str(sample["question_id"]))
            if key in seen:
                raise ValueError(f"duplicate question in {split}: {key}")
            seen.add(key)
            ids[split].add(db)
        if not ids[split]:
            raise ValueError(f"empty source split: {split}")
    # Spider-Realistic deliberately shares databases with Spider dev.
    for left, right in combinations(SPLITS, 2):
        if (left, right) == ("test_spider", "test_spider_real"):
            continue
        overlap = ids[left] & ids[right]
        if overlap:
            raise ValueError(f"db_id leakage between {left} and {right}: {sorted(overlap)}")
    return ids


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ref(root, path):
    path = Path(path).resolve(strict=True)
    relative = path.relative_to(root)
    return {"path": relative.as_posix(), "sha256": _sha256(path)}


def _check_databases(ids, databases):
    if set.union(*ids.values()) != set(databases):
        raise ValueError("database inventory mismatch")
    # A renamed copy is still a leak. The two Spider subsets share one partition.
    owners = {}
    for split, db_ids in ids.items():
        partition = "test_spider" if split == "test_spider_real" else split
        for db in db_ids:
            digest = databases[db]["sha256"]
            if owners.setdefault(digest, partition) != partition:
                raise ValueError(f"SHA-256 database leakage: {db}")


def _write_jsonl(root, name, rows):
    path = root / name
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    return _ref(root, path)


def _read_jsonl(root, ref):
    path = root / ref["path"]
    if _ref(root, path) != ref:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _gold_cache(split, questions, db_paths, *, audit=None):
    kept, removed = [], Counter()
    for q in questions:
        result = run_sql(db_paths[q["db_id"]], q["gold_sql"])
        ok = result.status != "ERROR"
        reason = None
        if not ok:
            reason = "timeout" if "timeout" in result.error.lower() else "error"
        elif result.elapsed_s > 2.0:
            reason = "slow"
        if audit is not None:
            audit.append(
                {
                    "db_id": q["db_id"],
                    "question_id": q["question_id"],
                    "elapsed_s": result.elapsed_s,
                    "status": result.status,
                    "reason": reason,
                    "error": None if ok else result.error,
                }
            )
        if split in DEVELOPMENT and reason:
            removed[reason] += 1
            continue
        # An execution error on a frozen split is never an empty gold result.
        kept.append(
            {
                **q,
                "split": split,
                "executable": ok,
                "gold_error": None if ok else result.error,
                "gold_rows": encode_rows(result.rows) if ok else None,
                "gold_hash": result_hash(result.rows) if ok else None,
                "row_count": len(result.rows) if ok else None,
                "is_empty": not result.rows if ok else None,
            }
        )
    return kept, dict(removed)


def _counts(source, cache):
    def difficulty(rows):
        return dict(Counter(q.get("difficulty", "unknown") for q in rows))

    return {
        "db_ids": sorted({q["db_id"] for q in source}),
        "source_count": len(source),
        "sample_count": len(cache),
        "executable_count": sum(q["executable"] for q in cache),
        "source_difficulty": difficulty(source),
        "difficulty": difficulty(cache),
    }


def prepare_splits(
    out, splits, db_paths, *, source_versions=None, cache_fn=None, provenance=None, val_size=None
):
    """Persist portable raw inputs, gold cache and checksums under one evidence root."""
    splits = {split: list(rows) for split, rows in splits.items()}
    ids = check_disjoint(splits)
    versions = dict.fromkeys(SPLITS, "synthetic-v1") if source_versions is None else source_versions
    if set(versions) != set(SPLITS) or not all(versions.values()):
        raise ValueError("a source version is required for every split")
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    databases = {db: _ref(root, db_paths[db]) for db in sorted(set.union(*ids.values()))}
    _check_databases(ids, databases)
    manifest = {"source_versions": versions, "databases": databases, "splits": {}}
    if provenance:
        for db, ref in databases.items():
            if ref["sha256"] != provenance["sqlite_sha256"][db]:
                raise ValueError(f"unexpected database hash: {db}")
        manifest["provenance"] = provenance
    prepared = {}
    for split in SPLITS:
        questions = splits[split]
        cache, removed = (cache_fn or _gold_cache)(split, questions, db_paths)
        prepared[split] = cache
        manifest["splits"][split] = {
            **_counts(questions, cache),
            "filtered": removed,
            "source": _write_jsonl(root, f"{split}.source.jsonl", questions),
            "gold": _write_jsonl(root, f"{split}.gold.jsonl", cache),
        }
    if val_size is not None:
        subset = stratified_sample(prepared["val"], val_size, field="db_id")
        manifest["val_subset"] = {
            "seed": 42,
            "field": "db_id",
            "size": val_size,
            "db_counts": dict(Counter(q["db_id"] for q in subset)),
            "gold": _write_jsonl(root, f"val-{val_size}.gold.jsonl", subset),
        }
    path = root / "splits_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path.with_suffix(".sha256").write_text(f"{_sha256(path)}  {path.name}\n", encoding="ascii")
    verify_manifest(path)
    return prepared


def verify_manifest(path):
    """Recompute on-disk digests, actual split membership and denominator counts."""
    path = Path(path).resolve(strict=True)
    root = path.parent
    expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if expected != f"{_sha256(path)}  {path.name}":
        raise ValueError("manifest SHA-256 mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    versions = manifest["source_versions"]
    if set(versions) != set(SPLITS) or not all(versions.values()):
        raise ValueError("incomplete source versions")
    sources = {}
    for split, info in manifest["splits"].items():
        source = sources[split] = _read_jsonl(root, info["source"])
        cache = _read_jsonl(root, info["gold"])
        removed = sum(info["filtered"].values())
        if removed + len(cache) != len(source) or (split not in DEVELOPMENT and removed):
            raise ValueError(f"incorrect denominator: {split}")
        if any(info[key] != value for key, value in _counts(source, cache).items()):
            raise ValueError(f"incorrect counts: {split}")
        originals = {(q["db_id"], q["question_id"]): q for q in source}
        for q in cache:
            original = originals.pop((q["db_id"], q["question_id"]), None)
            if (
                q["split"] != split
                or not original
                or any(q.get(k) != v for k, v in original.items())
            ):
                raise ValueError(f"misplaced gold sample: {split}")
            if q["executable"]:
                rows = decode_rows(q["gold_rows"])
                if (len(rows), not rows, result_hash(rows)) != (
                    q["row_count"],
                    q["is_empty"],
                    q["gold_hash"],
                ):
                    raise ValueError("incorrect gold cache")
            elif split in DEVELOPMENT or q["gold_rows"] is not None:
                raise ValueError("invalid gold error record")
    if "val_subset" in manifest:
        subset = manifest["val_subset"]
        val = _read_jsonl(root, manifest["splits"]["val"]["gold"])
        sample = _read_jsonl(root, subset["gold"])
        if (
            subset["seed"] != 42
            or subset["field"] != "db_id"
            or sample != stratified_sample(val, subset["size"], field="db_id")
            or Counter(q["db_id"] for q in sample) != subset["db_counts"]
        ):
            raise ValueError("invalid validation subset")
    ids = check_disjoint(sources)
    _check_databases(ids, manifest["databases"])
    for db, ref in manifest["databases"].items():
        if _ref(root, root / ref["path"]) != ref:
            raise ValueError(f"SHA-256 mismatch: {db}")
    return manifest


def development_rows(manifest_path, split):
    """Yield verified train/val rows and trusted paths for local consumers only."""
    if split not in DEVELOPMENT:
        raise ValueError("frozen splits cannot be exported for development")
    root = Path(manifest_path).resolve().parent
    manifest = verify_manifest(manifest_path)
    source = manifest["source_versions"][split]
    if source != "synthetic-v1" and not source.startswith("birdsql/bird23-train-filtered@"):
        raise ValueError("expected synthetic fixtures or pinned BIRD train")
    for q in _read_jsonl(root, manifest["splits"][split]["gold"]):
        path = root / manifest["databases"][q["db_id"]]["path"]
        yield q, path
