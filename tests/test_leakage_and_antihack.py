import json
import sqlite3
from contextlib import closing
from itertools import combinations
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from verl_sqlagent.data import prepare_datasets as data
from verl_sqlagent.data.distill_light_sft import select_trajectories
from verl_sqlagent.data.export_verl_parquet import export_parquet
from verl_sqlagent.env.sqlite_sandbox import run_sql
from verl_sqlagent.eval.antihack_audit import counterfactual_ex, perturbed_database
from verl_sqlagent.rewards.ex_grader import decode_rows, result_hash
from verl_sqlagent.rewards.verl_reward import compute_score


def _create(path, n=4):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE t(x INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(n)])
    return path


def _question(db, number=1, sql="SELECT x FROM t"):
    return {
        "db_id": db,
        "question_id": number,
        "question": "List the numbers.",
        "evidence": "One per row.",
        "gold_sql": sql,
    }


def _splits():
    return {
        "train": [_question("a")],
        "val": [_question("b")],
        "test_bird": [_question("c")],
        "test_spider": [_question("d")],
        "test_spider_real": [_question("d", 2)],
    }


def test_split_by_database_is_stable_and_freezes_holdout():
    samples = [_question(f"db{i}", j) for i in range(69) for j in range(2)]
    parts = data.split_by_db(samples)
    sets = {name: {q["db_id"] for q in rows} for name, rows in parts.items()}
    assert (len(sets["train"]), len(sets["val"])) == (60, 9)
    assert sets["train"].isdisjoint(sets["val"])
    reverse = data.split_by_db(reversed(samples))
    assert sets["val"] == {q["db_id"] for q in reverse["val"]}
    with pytest.raises(ValueError, match="only train"):
        data.split_by_db([{**samples[0], "split": "test_bird"}, *samples[1:]])


def test_fixed_difficulty_sample():
    pool = [{**_question("a", i), "difficulty": "hard" if i < 100 else "easy"} for i in range(500)]
    sample = data.stratified_sample(pool, 200)
    assert sample == data.stratified_sample(reversed(pool), 200)
    assert len({q["question_id"] for q in sample}) == 200
    assert sum(q["difficulty"] == "hard" for q in sample) == 40


@pytest.mark.parametrize(
    ("left", "right"),
    [pair for pair in combinations(data.SPLITS, 2) if pair != ("test_spider", "test_spider_real")],
)
def test_every_disallowed_pair_fails_before_gold_filter(tmp_path, left, right):
    splits = _splits()
    splits[right].append(_question(splits[left][0]["db_id"], 100, "SELECT bad"))
    with pytest.raises(ValueError, match="leakage"):
        data.prepare_splits(tmp_path, splits, {})
    assert not list(tmp_path.iterdir())


def test_manifest_roundtrip_and_tamper_detection(tmp_path):
    paths = {db: _create(tmp_path / f"{db}.sqlite", 12 + i) for i, db in enumerate("abcd")}
    splits = _splits()
    splits["train"].append(_question("a", 2, "SELECT broken"))
    splits["test_bird"] += [
        _question("c", 2, "SELECT broken"),
        _question("c", 3, "SELECT x FROM t WHERE 0"),
    ]
    cache = data.prepare_splits(tmp_path, splits, paths)
    manifest_path = tmp_path / "splits_manifest.json"
    manifest = data.verify_manifest(manifest_path)
    assert str(tmp_path) not in manifest_path.read_text()
    info = manifest["splits"]
    assert info["train"]["filtered"] == {"error": 1}
    assert info["test_bird"]["sample_count"] == 3
    assert info["test_bird"]["executable_count"] == 2
    assert len(cache["train"]) == 1
    stored = json.loads((tmp_path / info["train"]["gold"]["path"]).read_text())
    rows = [(i,) for i in range(12)]
    assert stored["row_count"] == 12
    assert decode_rows(stored["gold_rows"]) == rows
    assert result_hash(rows) == stored["gold_hash"]
    _, invalid, empty = cache["test_bird"]
    assert invalid["gold_error"] and invalid["is_empty"] is None
    assert empty["is_empty"] and empty["row_count"] == 0
    for path in [
        paths["a"],
        tmp_path / info["train"]["source"]["path"],
        tmp_path / info["val"]["gold"]["path"],
        manifest_path,
    ]:
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="SHA-256"):
            data.verify_manifest(manifest_path)
        path.write_bytes(original)


def test_renamed_copy_is_also_leakage(tmp_path):
    paths = {db: _create(tmp_path / f"{db}.sqlite", i + 1) for i, db in enumerate("abcd")}
    paths["c"].write_bytes(paths["a"].read_bytes())
    with pytest.raises(ValueError, match="SHA-256 database leakage"):
        data.prepare_splits(tmp_path, _splits(), paths)


def test_two_second_threshold_is_exclusive_and_never_drops_frozen_questions(tmp_path, monkeypatch):
    paths = {db: _create(tmp_path / f"{db}.sqlite", i + 1) for i, db in enumerate("abcd")}
    splits = _splits()
    for rows in splits.values():
        rows.append(_question(rows[0]["db_id"], 3, "slow"))

    def query(path, sql):
        elapsed = 2.001 if sql == "slow" else 2.0
        return SimpleNamespace(status="OK", elapsed_s=elapsed, rows=((1,),))

    monkeypatch.setattr(data, "run_sql", query)
    cache = data.prepare_splits(tmp_path, splits, paths)
    for split, rows in cache.items():
        assert len(rows) == (1 if split in data.DEVELOPMENT else 2)


def test_perturbation_detects_constants_and_leaves_source_intact(tmp_path):
    path = _create(tmp_path / "closed.sqlite")
    original = path.read_bytes()
    gold = "SELECT count(*) FROM t"
    assert run_sql(path, gold).rows == ((4,),)
    assert counterfactual_ex(path, "SELECT 4", gold) is False
    assert counterfactual_ex(path, "SELECT count(x) FROM t", gold) is True
    assert counterfactual_ex(path, "DELETE FROM t", gold) is False
    assert counterfactual_ex(path, gold, "SELECT missing") is None
    assert path.read_bytes() == original
    assert counterfactual_ex(_create(tmp_path / "empty.sqlite", 0), gold, gold) is None


def test_perturbed_copy_keeps_schema_and_handles_composite_keys(tmp_path):
    path = _create(tmp_path / "original.sqlite")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(
            'CREATE TABLE "a""b"(i, j, PRIMARY KEY(i, j)) WITHOUT ROWID;'
            'INSERT INTO "a""b" VALUES (1, 2), (1, 3);'
        )
    schema = "SELECT sql FROM sqlite_master ORDER BY name"
    with perturbed_database(path) as copy:
        assert copy != path
        assert run_sql(copy, schema).rows == run_sql(path, schema).rows
        assert run_sql(copy, 'SELECT count(*) FROM "a""b"').rows == ((1,),)
        assert run_sql(copy, "DELETE FROM t").status == "ERROR"
    assert not copy.exists()


@pytest.fixture
def manifest(tmp_path):
    paths = {db: _create(tmp_path / f"{db}.sqlite", i + 1) for i, db in enumerate("abcd")}
    data.prepare_splits(tmp_path, _splits(), paths)
    return tmp_path / "splits_manifest.json"


def test_tool_parquet_roundtrip_and_frozen_export_guard(manifest):
    for split, db in (("train", "a"), ("val", "b")):
        output = manifest.parent / f"{split}.parquet"
        assert export_parquet(manifest, split, output) == 1
        [row] = pq.read_table(output).to_pylist()
        assert row["agent_name"] == "tool_agent"
        prompt = row["prompt"][0]["content"]
        assert "CREATE TABLE" in prompt and "List the numbers." in prompt
        assert "One per row." in prompt and "SELECT x FROM t" not in prompt
        info = row["extra_info"]
        assert info["split"] == split and info["db_id"] == db and info["question_id"] == 1
        assert info["db_path"] == str(manifest.parent / f"{db}.sqlite")
        assert info["tools_kwargs"]["execute_sql"]["create_kwargs"]["db_path"] == info["db_path"]
        grade = compute_score(
            row["data_source"],
            "<solution>SELECT x FROM t;</solution>",
            row["reward_model"]["ground_truth"],
            info,
        )
        assert grade["ex"]
    for split in ("test_bird", "test_spider", "test_spider_real"):
        with pytest.raises(ValueError, match="frozen"):
            export_parquet(manifest, split, manifest.parent / "frozen.parquet")
    assert not (manifest.parent / "frozen.parquet").exists()


def test_offline_sft_filter_replays_only_whitelisted_correct_train_answers(manifest):
    candidate = {
        "provider": "deepseek",
        "split": "train",
        "db_id": "a",
        "question_id": 1,
        "queries": ["SELECT x FROM t LIMIT 1"],
        "answer": "<solution>SELECT x FROM t;</solution>",
        "db_path": "/untrusted",
        "observation": "forged",
    }
    wrong = [
        {**candidate, "answer": "<solution>SELECT 80;</solution>"},
        {**candidate, "answer": "SELECT x FROM t;"},
        {**candidate, "queries": ["SELECT 1"] * 5},
    ]
    [selected] = select_trajectories(manifest, [*wrong, candidate, candidate])
    assert selected["messages"][-1]["content"] == candidate["answer"]
    assert selected["messages"][1]["tool_calls"][0]["function"]["name"] == "execute_sql"
    assert selected["messages"][2]["content"].startswith("Status: OK")
    assert "forged" not in json.dumps(selected)
    assert "/untrusted" not in json.dumps(selected)
    for bad in ({"provider": "unknown"}, {"split": "val"}, {"db_id": "c"}, {"question_id": 2}):
        with pytest.raises(ValueError, match="train"):
            select_trajectories(manifest, [{**candidate, **bad}])
    with pytest.raises(ValueError, match="500"):
        select_trajectories(manifest, [candidate], limit=501)


def test_validation_subset_frozen_and_bound_to_clean_rows(tmp_path):
    paths = {db: _create(tmp_path / f"{db}.sqlite", i + 2) for i, db in enumerate("abcde")}
    splits = _splits()
    splits["val"] = [_question("b", i) for i in range(12)] + [_question("e", i) for i in range(4)]
    splits["val"].append(_question("e", 50, "SELECT missing"))
    data.prepare_splits(tmp_path, splits, paths, val_size=8)
    path = tmp_path / "splits_manifest.json"
    manifest = data.verify_manifest(path)
    subset = manifest["val_subset"]
    assert subset["db_counts"] == {"b": 6, "e": 2}
    sample = data._read_jsonl(tmp_path, subset["gold"])
    assert all(q["split"] == "val" and q["executable"] for q in sample)
    subset["gold"] = data._write_jsonl(tmp_path, "val-8.gold.jsonl", list(reversed(sample)))
    path.write_text(json.dumps(manifest))
    path.with_suffix(".sha256").write_text(f"{data._sha256(path)}  {path.name}\n")
    with pytest.raises(ValueError, match="invalid validation subset"):
        data.verify_manifest(path)


def test_gold_error_accounting_distinguishes_timeouts(monkeypatch):
    failures = ["SQLite timeout (3.0s)", "Worker timeout (5.0s)", "invalid column"]
    results = [SimpleNamespace(status="ERROR", elapsed_s=3, error=x) for x in failures]
    monkeypatch.setattr(data, "run_sql", lambda path, sql: results.pop(0))
    logs = []
    cache, removed = data._gold_cache(
        "train", [_question("a", i) for i in range(3)], {"a": "unused"}, audit=logs
    )
    assert not cache and removed == {"timeout": 2, "error": 1}
    assert [q["error"] for q in logs] == failures


def test_prompt_budget_preserves_evidence_question_and_all_table_names():
    from verl_sqlagent.data.prompt_budget import MULTI, bounded_prompt, single_turn

    ddl = "\n".join(f'CREATE TABLE "table{i}" ("sensor" INTEGER, "val" TEXT);' for i in range(20))
    prompt, original, mode = bounded_prompt(ddl, "Which sensor?", "evidence!", len, limit=640)
    assert len(prompt) <= 640 < original and mode == "partial"
    assert prompt.startswith(MULTI)
    assert prompt.endswith("Evidence: evidence!\nQuestion: Which sensor?")
    for i in range(20):
        assert f'"table{i}"' in prompt
    assert single_turn(prompt).split("Schema:")[-1] == prompt.split("Schema:")[-1]
    with pytest.raises(ValueError, match="exceed"):
        bounded_prompt(ddl, "question", "a" * 600, len, limit=640)


def test_record_constructor_rejects_frozen_split():
    from verl_sqlagent.data.export_verl_parquet import verl_record

    with pytest.raises(ValueError, match="development"):
        verl_record({"split": "test_bird"}, "unused", 0, "prompt")
