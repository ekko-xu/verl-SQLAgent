import json

import pytest

from verl_sqlagent.data.export_verl_parquet import verl_record, write_records
from verl_sqlagent.data.frozen_copy import ORIGINAL, sha, verify_parquet


def test_freeze_validates_and_rebinds_both_paths_without_touching_source(tmp_path):
    folder = tmp_path / "train_databases"
    folder.mkdir()
    path = folder / "a.sqlite"
    path.touch()
    rel = path.relative_to(tmp_path)
    q = {
        "split": "train",
        "db_id": "a",
        "question_id": 3,
        "gold_hash": "abc",
        "gold_rows": [],
        "executable": True,
    }
    gold = tmp_path / "train.gold.jsonl"
    gold.write_text(json.dumps(q) + "\n")
    meta = {
        "splits": {"train": {"db_ids": ["a"], "gold": {"path": gold.name, "sha256": sha(gold)}}},
        "databases": {"a": {"path": str(rel)}},
    }
    file = tmp_path / "train.parquet"
    row = verl_record(q, ORIGINAL / rel, 0, "question")
    write_records([row], file)
    ref = {"sha256": sha(file), "rows": 1}
    bound = verify_parquet(tmp_path, meta, "train", ref, rebind_to=tmp_path)[0]["extra_info"]
    assert bound["db_path"] == str(path)
    assert bound["tools_kwargs"]["execute_sql"]["create_kwargs"]["db_path"] == str(path)
    assert sha(file) == ref["sha256"]
    row["extra_info"]["tools_kwargs"]["execute_sql"]["create_kwargs"]["db_path"] = "other"
    write_records([row], file)
    with pytest.raises(ValueError, match="bad parquet"):
        verify_parquet(tmp_path, meta, "train", ref)
    with pytest.raises(ValueError, match="invalid row"):
        verify_parquet(tmp_path, meta, "train", dict(ref, sha256=sha(file)))
    with pytest.raises(ValueError, match="test dbs"):
        verify_parquet(tmp_path, meta, "test_spider", ref)
