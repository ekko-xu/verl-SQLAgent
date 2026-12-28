"""Prepare input-only test prompts with the same deterministic schema budget as M1."""

import json
import os
from collections import Counter

import yaml

from verl_sqlagent.data.frozen_copy import EXPECTED, inventory
from verl_sqlagent.data.prepare_datasets import _read_jsonl, stratified_sample
from verl_sqlagent.data.prompt_budget import MAX_PROMPT, bounded_prompt, chat_ids, single_turn
from verl_sqlagent.env.schema_builder import build_schema
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST, PROCESSED
from verl_sqlagent.m1.gates import approved, read

PANELS = ("test_bird", "test_spider", "test_spider_real")
BASE = rt.ROOT / "artifacts/m2/panels"
TOOLS = rt.ROOT / "configs/tools_sqlite.yaml"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def build():
    if not rt.SINGLE or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("only the hidden-device CPU stage")
    rt.check_space(200_000_000)
    approved()
    from transformers import AutoTokenizer

    meta, exports = inventory(PROCESSED, TOOLS)
    tokenizer = AutoTokenizer.from_pretrained(rt.MODEL, local_files_only=True)
    tools = [yaml.safe_load(TOOLS.read_text())["tools"][0]["tool_schema"]]

    def count(prompt):
        return len(chat_ids(tokenizer, prompt, tools))

    BASE.mkdir(parents=True, exist_ok=True)
    info = {"manifest": MANIFEST, "tools": exports["tools_sha256"], "commit": rt.git(), "files": {}}
    schemas = {}
    for key in PANELS:
        ref = meta["splits"][key]
        rows = _read_jsonl(PROCESSED, ref["source"])
        target = BASE / f"{key}.jsonl"
        temp = target.with_suffix(".tmp")
        variants = Counter()
        with temp.open("w") as f:
            for i, q in enumerate(rows):
                db = q["db_id"]
                if db not in ref["db_ids"]:
                    raise ValueError("unexpected test database")
                if db not in schemas:
                    schemas[db] = build_schema(PROCESSED / meta["databases"][db]["path"])
                prompt, n, mode = bounded_prompt(
                    schemas[db], q["question"], q.get("evidence"), count
                )
                nt = n if mode == "full" else count(prompt)
                if nt > MAX_PROMPT or len(chat_ids(tokenizer, single_turn(prompt))) > MAX_PROMPT:
                    raise ValueError("over token budget")
                entry = {
                    "index": i,
                    "split": key,
                    "db_id": db,
                    "question_id": q["question_id"],
                    "difficulty": q["difficulty"],
                    "content": prompt,
                    "schema_mode": mode,
                    "tokens": nt,
                }
                print(json.dumps(entry, ensure_ascii=False), file=f)
                variants[mode] += 1
                if i % 500 == 499:
                    print(key, i + 1, flush=True)
        temp.replace(target)
        info["files"][key] = {
            "rows": len(rows),
            "schema_modes": dict(variants),
            "sha256": rt.sha(target),
        }
        if key == "test_bird":
            for size in (300, 200):
                info[f"bird_{size}"] = [q["question_id"] for q in stratified_sample(rows, size)]
        print(key, info["files"][key], flush=True)
    save(BASE / "index.json", info)


def load(key):
    if key not in PANELS:
        raise ValueError("frozen test splits only")
    meta, exports = inventory(PROCESSED, TOOLS)
    index = read(BASE / "index.json")
    ref = meta["splits"][key]
    path = BASE / f"{key}.jsonl"
    if not (
        index["manifest"] == MANIFEST
        and index["tools"] == exports["tools_sha256"]
        and rt.sha(path) == index["files"][key]["sha256"]
    ):
        raise ValueError("frozen prompt digest changed")
    gold = _read_jsonl(PROCESSED, ref["gold"])
    rows = [json.loads(s) for s in path.open()]
    if len(rows) != EXPECTED[key][1]:
        raise ValueError("wrong denominator")
    public = []
    for i, (r, q) in enumerate(zip(rows, gold, strict=True)):
        db = r["db_id"]
        db_path = PROCESSED / meta["databases"][db]["path"]
        if not (
            r["split"] == q["split"] == key
            and r["index"] == i
            and db == q["db_id"]
            and r["question_id"] == q["question_id"]
            and db in ref["db_ids"]
            and db_path.resolve(strict=True) == db_path
            and r["content"].endswith(f"Evidence: {q['evidence'] or ''}\nQuestion: {q['question']}")
        ):
            raise ValueError("incorrect frozen question binding")
        public.append({**r, "db_path": str(db_path)})
    return public, gold


if __name__ == "__main__":
    build()
