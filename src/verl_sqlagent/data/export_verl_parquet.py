"""Build offline veRL records for the ToolAgentLoop contract in VERL_COMPAT.md."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from verl_sqlagent.data.prepare_datasets import DEVELOPMENT, development_rows
from verl_sqlagent.env.schema_builder import build_prompt


def verl_record(sample, path, index, prompt):
    split = sample["split"]
    if split not in DEVELOPMENT or not sample.get("executable", True):
        raise ValueError("only executable development rows are exportable")
    gold = {key: sample[key] for key in ("gold_rows", "gold_hash")}
    return {
        "agent_name": "tool_agent",
        "data_source": "bird_sql",
        "prompt": [{"role": "user", "content": prompt}],
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(gold, allow_nan=False),
        },
        "extra_info": {
            "index": index,
            "split": split,
            "db_id": sample["db_id"],
            "question_id": sample["question_id"],
            "db_path": str(path),
            "tools_kwargs": {"execute_sql": {"create_kwargs": {"db_path": str(path)}}},
        },
    }


def write_records(rows, output_path):
    if not rows:
        raise ValueError("no executable samples to export")
    output = Path(output_path)
    if output.suffix != ".parquet" or output.is_symlink():
        raise ValueError("expected a .parquet file")
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output)
    return len(rows)


def export_parquet(manifest_path, split, output_path) -> int:
    rows = []
    for sample, path in development_rows(manifest_path, split):
        prompt = build_prompt(path, sample["question"], sample.get("evidence", ""))
        rows.append(verl_record(sample, path, len(rows), prompt))
    return write_records(rows, output_path)
