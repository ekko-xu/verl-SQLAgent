"""Rebind the verified train and val files without changing upstream parquet or split membership."""

import json
import os
from random import Random

import pyarrow.parquet as pq

from verl_sqlagent.data.export_verl_parquet import write_records
from verl_sqlagent.data.frozen_copy import EXPORTS, inventory, verify_parquet
from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST, PROCESSED
from verl_sqlagent.m1.gates import approved, read

COMMON = rt.ROOT / "artifacts/m2/common"
LOCAL = rt.TMP / "bound-inputs"
PIN = COMMON / "protocol.json"


def key_of(info):
    return json.dumps(
        [str(info["split"]), str(info["db_id"]), str(info["question_id"]), int(info["index"])],
        separators=(",", ":"),
    )


def ordered(rows, seed):
    keys = {key_of(r["extra_info"]) for r in rows}
    if not rows or len(keys) != len(rows) or any(r["extra_info"]["split"] != "train" for r in rows):
        raise ValueError("unique training rows only")
    out = rows.copy()
    Random(seed).shuffle(out)
    return out


def verify_inputs():
    config = read(PIN)
    if (
        config["manifest"] != MANIFEST
        or config["exports"] != EXPORTS
        or config["design"] != approved()["design"]
        or config["gates"] != rt.sha(rt.OUT / "gates.json")
        or rt.sha(rt.ROOT / "artifacts/m2/recheck.json") != config["data_receipt"]
    ):
        raise RuntimeError("unexpected training protocol")
    for name, n in (("train", 5834), ("val-200", 200)):
        item = config["files"][name]
        if not (
            item["rows"] == n
            and rt.sha(LOCAL / f"{name}.parquet") == item["bound_sha256"]
            and rt.sha(PROCESSED / f"{name}.parquet") == item["original_sha256"]
        ):
            raise ValueError("input files changed")
    return config


def prepare():
    if not rt.SINGLE or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only binding on SINGLE")
    rt.check_space(150_000_000)
    gates = approved()
    meta, exp = inventory(PROCESSED, rt.ROOT / "configs/tools_sqlite.yaml")
    plan = gates["design"]
    contract = {
        "manifest": MANIFEST,
        "exports": EXPORTS,
        "design": plan,
        "gates": rt.sha(rt.OUT / "gates.json"),
        "data_receipt": rt.sha(rt.ROOT / "artifacts/m2/recheck.json"),
        "files": {},
        "base_inventory": gates["model_inventory"],
    }
    COMMON.mkdir(exist_ok=True, parents=True)
    LOCAL.mkdir(exist_ok=True, parents=True)
    for name in ("train", "val-200"):
        ref = exp["files"][name]
        rows = verify_parquet(PROCESSED, meta, name, ref, rebind_to=PROCESSED)
        if name == "train":
            rows = ordered(rows, plan["seed"])
            n = plan["updates"] * plan["prompts_per_step"]
        else:
            n = len(rows)
        path = LOCAL / f"{name}.parquet"
        if path.exists():
            if path.is_symlink():
                raise ValueError("untrusted training input")
        else:
            tmp = LOCAL / f"pending-{name}.parquet"
            write_records(rows, tmp)
            tmp.chmod(0o400)
            tmp.replace(path)
        if pq.read_table(path).to_pylist() != rows:
            raise ValueError("bound data differ from verified rows")
        contract["files"][name] = {
            "original_sha256": ref["sha256"],
            "bound_sha256": rt.sha(path),
            "rows": len(rows),
            "order": [key_of(r["extra_info"]) for r in rows[:n]],
        }
        print(name, len(rows), "checked", n, "scheduled", rt.sha(path), flush=True)
    if PIN.exists() and read(PIN) != contract:
        raise ValueError("a different input schedule was already locked")
    save(PIN, contract)
    verify_inputs()
    print("LOCKED", rt.sha(PIN), flush=True)


if __name__ == "__main__":
    prepare()
