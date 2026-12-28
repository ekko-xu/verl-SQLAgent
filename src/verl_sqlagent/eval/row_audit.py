"""Run all four fixed SQL predictions and the gold query on each shared temporary copy."""

import os
from collections import defaultdict
from pathlib import Path

from verl_sqlagent.env.sqlite_sandbox import close_pool
from verl_sqlagent.eval.final_inputs import ARMS, fingerprint
from verl_sqlagent.eval.final_metrics import counterfactual
from verl_sqlagent.eval.pairing import evidence, key
from verl_sqlagent.eval.panels import BASE, load, save
from verl_sqlagent.eval.perturbation import rescore, temporary_sample
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST, PROCESSED
from verl_sqlagent.m1.gates import read


def audit_inputs(greedy, sources):
    if set(greedy) != set(ARMS):
        raise ValueError("the four frozen arms are required before row auditing")
    manifest = read(PROCESSED / "splits_manifest.json")
    selected = set(read(BASE / "index.json")["bird_200"])
    public, refs = load("test_bird")
    groups = defaultdict(list)
    for q, ref in zip(public, refs, strict=True):
        if ref["question_id"] in selected:
            preds = {a: greedy[a][key(q)][0] for a in ARMS}
            if any(p["arm"] != a or p["draw"] != 0 for a, p in preds.items()):
                raise ValueError("expected a single greedy prediction per arm")
            groups[ref["db_id"]].append((Path(q["db_path"]), ref, preds))
    frozen = [q["sha256"] for q in sources if q["file"].endswith("-test_bird-greedy.jsonl")]
    ids = [q["question_id"] for g in groups.values() for _, q, _ in g]
    if len(frozen) != 4 or len(selected) != len(ids) or len(ids) != 200 or set(ids) != selected:
        raise ValueError("expected exactly the preselected 200 held-out questions")
    if set(groups) - set(manifest["splits"]["test_bird"]["db_ids"]):
        raise ValueError("database outside BIRD-dev")
    return (
        groups,
        manifest["databases"],
        {
            "manifest": MANIFEST,
            "index": rt.sha(BASE / "index.json"),
            "sources": sorted(frozen),
            "seed": 42,
            "sampling": "floor(n / 10), at least 1 per populated table, ordered pages of 10000",
            "implementation": rt.sha(Path(__file__).with_name("perturbation.py")),
            "driver": rt.sha(Path(__file__)),
        },
    )


def score_audit(greedy, sources):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("audit must run on CPU")
    groups, databases, protocol = audit_inputs(greedy, sources)
    root = rt.ROOT / "artifacts/evaluation/row_audit" / fingerprint(protocol)[:20]
    rt.check_space(1_800_000_000)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    evidence_files = []
    totals = {}
    try:
        for i, (db, items) in enumerate(sorted(groups.items()), 1):
            file = root / f"database-{i:02d}.json"
            digest = databases[db]["sha256"]
            original = items[0][0]
            if (
                any(p != original for p, _, _ in items)
                or original != PROCESSED / databases[db]["path"]
                or rt.sha(original) != digest
            ):
                raise ValueError("database binding changed")
            print("counterfactual", i, "/", len(groups), "questions", len(items), flush=True)
            if not file.exists():
                rt.check_space(original.stat().st_size * 2 + 2**26)
                with temporary_sample(original, digest, seed=42, parent=rt.TMP) as (copy, receipt):
                    cases = [rescore(copy, ref, pred) for _, ref, pred in items]
                # The temporary copy has been closed, rehashed and discarded.
                data = {
                    "protocol": protocol,
                    "commit": rt.git(),
                    "db_id": db,
                    "database": receipt,
                    "rows": cases,
                }
                save(file, data)
                save(file.with_suffix(".sha256"), {"digest": rt.sha(file)})
            info = read(file)
            if (
                info["protocol"] != protocol
                or info["db_id"] != db
                or info["database"]["original"] != digest
                or rt.sha(file) != read(file.with_suffix(".sha256"))["digest"]
                or [key(row) for row in info["rows"]] != [key(q) for _, q, _ in items]
            ):
                raise ValueError("stale or damaged audit")
            records.extend(info["rows"])
            evidence_files.append(evidence(file))
            changes = info["database"]["tables"].values()
            totals[db] = {k: sum(t[k] for t in changes) for k in ("before", "removed", "after")}
    finally:
        close_pool()
    result = counterfactual(records, ARMS)
    result.update(protocol=protocol, inputs=evidence_files, tables=totals)
    return result
