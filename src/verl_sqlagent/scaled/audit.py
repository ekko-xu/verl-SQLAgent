"""Replay the original 200 cases on byte-identical perturbed SQLite copies."""

import os

from verl_sqlagent.env.sqlite_sandbox import close_pool
from verl_sqlagent.eval.blocks import verified_file
from verl_sqlagent.eval.final_inputs import ARMS
from verl_sqlagent.eval.final_metrics import counterfactual
from verl_sqlagent.eval.pairing import evidence, key
from verl_sqlagent.eval.perturbation import rescore, temporary_sample
from verl_sqlagent.eval.row_audit import audit_inputs
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import PROCESSED
from verl_sqlagent.m1.gates import read
from verl_sqlagent.scaled.plan import ROOT, once


def combine(original, added):
    if any(
        original[k] != added[k]
        for k in (
            "db_id",
            "question_id",
            "difficulty",
            "original_available",
            "gold_status",
            "original_hash",
            "perturbed_hash",
            "changed",
        )
    ):
        raise ValueError("cannot combine scores for different questions or gold results")
    if set(original["arms"]) != set(ARMS) or set(added["arms"]) != {"v2"}:
        raise ValueError("missing main or Scaled-v2 prediction")
    return {**original, "arms": {**original["arms"], **added["arms"]}}


def evaluate(main, old, new, source):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    groups, databases, protocol = audit_inputs(old, main["inputs"])
    previous = main["audit"]
    if previous["protocol"] != protocol or previous["n"] != 200:
        raise ValueError("M4 audit protocol changed")
    folder = ROOT / "audit"
    folder.mkdir(exist_ok=True)
    records, files = [], []
    try:
        for i, ((db, items), receipt) in enumerate(
            zip(sorted(groups.items()), previous["inputs"], strict=True), 1
        ):
            original = read(verified_file(receipt))
            database = items[0][0]
            digest = databases[db]["sha256"]
            if not (
                database == PROCESSED / databases[db]["path"]
                and rt.sha(database) == digest
                and original["db_id"] == db
                and original["protocol"] == protocol
                and [key(r) for r in original["rows"]] == [key(q) for _, q, _ in items]
            ):
                raise ValueError("M4 database binding changed")
            path = folder / f"database-{i:02d}.json"
            if not path.exists():
                rt.check_space(2 * database.stat().st_size + 2**26)
                with temporary_sample(database, digest, seed=42, parent=rt.TMP) as (copy, proof):
                    if proof != original["database"]:
                        raise ValueError("perturbation SHA or row counts disagree with M4")
                    rows = []
                    for _, ref, _ in items:
                        [row] = new[key(ref)]
                        if row["draw"] != 0:
                            raise ValueError("frozen greedy required")
                        rows.append(rescore(copy, ref, {"v2": row}))
                once(
                    path, {"main": receipt, "predictions": source, "database": proof, "rows": rows}
                )
                once(path.with_suffix(".sha256"), {"digest": rt.sha(path)})
            block = read(path)
            if (
                block["main"] != receipt
                or block["database"] != original["database"]
                or block["predictions"] != source
                or rt.sha(path) != read(path.with_suffix(".sha256"))["digest"]
            ):
                raise ValueError("different saved audit evidence")
            files.append(evidence(path))
            records.extend(
                combine(x, y) for x, y in zip(original["rows"], block["rows"], strict=True)
            )
            print("SCALED AUDIT", i, len(groups), len(records), flush=True)
    finally:
        close_pool()
    results = counterfactual(records, (*ARMS, "v2"))
    if results["n"] != 200 or any(results["counts"][k] != previous["counts"][k] for k in ARMS):
        raise ValueError("M4 transition counts changed")
    return {
        **results,
        "protocol": protocol,
        "inputs": files,
        "tables": previous["tables"],
        "original_inputs": previous["inputs"],
    }
