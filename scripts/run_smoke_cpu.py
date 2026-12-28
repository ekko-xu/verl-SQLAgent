"""Offline M0 end-to-end smoke. All SQL and all trajectories are synthetic."""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pyarrow.parquet as pq
import torch
import yaml

from verl_sqlagent.algo.mt_sql_credit import (
    assistant_spans,
    mt_sql_credit,
    turns_from_trace,
    zero_var_group_ratio,
)
from verl_sqlagent.data.export_verl_parquet import export_parquet
from verl_sqlagent.data.prepare_datasets import prepare_splits, split_by_db, verify_manifest
from verl_sqlagent.env.sql_normalize import extract_solution
from verl_sqlagent.eval.antihack_audit import counterfactual_ex
from verl_sqlagent.eval.report_builder import LABEL, build_smoke_report
from verl_sqlagent.rewards.verl_reward import compute_score
from verl_sqlagent.tools.sqlite_tool import SQLiteTool

ROOT = Path(__file__).resolve().parents[1]


def fixtures(out, seed):
    # Distinct contents and filenames. The two simulated Spider splits share a DB.
    paths = {}
    for i in range(7):
        db = f"mock_{i}"
        paths[db] = out / f"{db}.sqlite"
        with closing(sqlite3.connect(paths[db])) as con, con:
            con.execute("CREATE TABLE stock(id INTEGER PRIMARY KEY, qty INT)")
            con.executemany("INSERT INTO stock(qty) VALUES (?)", [(j + 1,) for j in range(3 + i)])

    def question(db, key="count"):
        prompts = {
            "count": ("How many items are there?", "SELECT COUNT(*) FROM stock"),
            "sum": ("What is the total quantity?", "SELECT SUM(qty) FROM stock"),
            "empty": ("Which ids have negative quantity?", "SELECT id FROM stock WHERE qty < 0"),
        }
        prompt, sql = prompts[key]
        return {
            "db_id": db,
            "question_id": key,
            "question": prompt,
            "gold_sql": sql,
            "difficulty": "simple",
            "evidence": "qty means quantity.",
        }

    splits = split_by_db([question(db) for db in list(paths)[:5]], val_dbs=3, seed=seed)
    splits["val"] = [
        question(q["db_id"], key)
        for q, key in zip(splits["val"], ("count", "sum", "empty"), strict=True)
    ]
    splits.update(
        test_bird=[question("mock_5")],
        test_spider=[question("mock_6")],
        test_spider_real=[question("mock_6", "sum")],
    )
    return prepare_splits(out, splits, paths)


def scripted_answers(key, size):
    """Fixed mock policy, including one constant answer for the row perturbation audit."""
    probe = "SELECT qty FROM stock LIMIT 2"
    error = "SELECT quantity FROM stock"
    empty = "SELECT * FROM stock WHERE qty < 0"
    count, total = "SELECT count(id) FROM stock", "SELECT sum(qty) FROM stock"
    candidate = {"count": count, "sum": total, "empty": "SELECT id FROM stock WHERE 0"}[key]
    wrong = {"count": total, "sum": count, "empty": probe}[key]
    return [
        ([error, probe], wrong if key == "sum" else candidate),
        ([empty, probe], candidate),
        ([probe, probe.lower() + ";"], wrong),
        ([error], "SELECT missing FROM stock"),
        ([], f"SELECT {size}"),
        ([empty], None),
        (["PRAGMA table_info(stock)", error, empty, probe], candidate),
        ([], candidate),
    ]


def answer(sql):
    return f"<solution>{sql};</solution>" if sql else "unfinished <solution>"


async def rollout(tool, extra, queries, final):
    # Mirror the native per-call create/execute/release lifecycle. Token proxies
    # are UTF-8 bytes, never a downloaded tokenizer or a production chat template.
    agent = SimpleNamespace(extra_fields={"sql_trace": []})
    mask, observations, messages = [], [], []
    for sql in queries:
        call = json.dumps({"name": "execute_sql", "arguments": {"sql": sql}})
        mask.extend([1] * len(call.encode()))
        kwargs = extra["tools_kwargs"]["execute_sql"]
        instance, _ = await tool.create(**kwargs)
        try:
            response, score, _ = await tool.execute(instance, {"sql": sql}, agent_data=agent)
            if score or len(response.text.encode()) > 250:
                raise ValueError("unexpected tool reward or observation length")
        finally:
            await tool.release(instance)
        obs = f"<observation>{response.text}</observation>"
        messages.extend([call, obs])
        observations.append((len(mask), len(mask) + len(obs.encode())))
        mask.extend([0] * len(obs.encode()))
    mask.extend([1] * len(final.encode()))
    return agent.extra_fields["sql_trace"], mask, observations, "".join(messages) + final


async def collect(samples, parquet, config):
    tool = SQLiteTool.from_config(ROOT / "configs/tools_sqlite.yaml")
    records = []
    for q, row in zip(samples, parquet, strict=True):
        info = row["extra_info"]
        key = q["question_id"]
        if (info["db_id"], info["question_id"], row["agent_name"]) != (
            q["db_id"],
            key,
            "tool_agent",
        ):
            raise ValueError("parquet and input question mismatch")
        db = info["db_path"]
        cache = row["reward_model"]["ground_truth"]

        def grade(text, trace, info=info, cache=cache, source=row["data_source"]):
            return compute_score(
                source, text, cache, {**info, "sql_trace": trace, "assistant_turns": len(trace) + 1}
            )

        baseline = answer("SELECT sum(qty) FROM stock")
        baseline_ex = grade(baseline, [])["ex"]
        # Only the synthetic policy uses the known fixture size.
        plans = scripted_answers(key, 3 + int(q["db_id"].split("_")[-1]))
        if len(plans) != config["group_size"]:
            raise ValueError("expected eight scripted mock candidates")
        for position, (queries, sql) in enumerate(plans):
            final = answer(sql)
            trace, mask, observations, decoded = await rollout(tool, info, queries, final)
            if len(trace) + 1 > config["max_assistant_turns"] or len(mask) > 3072:
                raise ValueError("mock rollout exceeded the response budget")
            if len(mask) != len(decoded.encode()) or extract_solution(decoded) != extract_solution(
                final
            ):
                raise ValueError("tool messages changed the answer or token alignment")
            result = grade(decoded, trace)
            pred = extract_solution(final)
            perturbed = (
                counterfactual_ex(db, pred, q["gold_sql"], seed=config["seed"]) if pred else None
            )
            records.append(
                {
                    "db_id": q["db_id"],
                    "question_id": key,
                    "sample": position,
                    "baseline_answer": baseline,
                    "baseline_ex": baseline_ex,
                    "final_text": final,
                    "decoded_response": decoded,
                    "statuses": [r["status"] for r in trace],
                    "trace": trace,
                    "repeats": sum(r["repeated"] for r in trace),
                    "turns": len(trace) + 1,
                    "counterfactual_ex": perturbed,
                    "observation_spans": observations,
                    "response_mask": mask,
                    **result,
                }
            )
    return records


def check_credit(records, config):
    masks = [torch.tensor(r["response_mask"]) for r in records]
    mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
    group_ids = [(r["db_id"], r["question_id"]) for r in records]
    turns = [turns_from_trace(r["trace"], r["final_text"]) for r in records]
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    observed = torch.zeros_like(mask, dtype=torch.bool)
    for i, r in enumerate(records):
        rewards[i, len(masks[i]) - 1] = r["score"]
        for start, stop in r["observation_spans"]:
            observed[i, start:stop] = True
    advantages, _ = mt_sql_credit(rewards, mask, group_ids, config, turn_records=turns)
    # Probe the gradient wrt each generated-token log probability, without an optimizer.
    logp = torch.zeros_like(advantages, requires_grad=True)
    loss = -(logp.exp() * advantages).sum() / mask.sum()
    loss.backward()
    if not observed.any() or mask[observed].any() or advantages[mask == 0].any():
        raise ValueError("tool or observation tokens received policy credit")
    if logp.grad[mask == 0].any() or not logp.grad[mask == 1].any():
        raise ValueError("invalid mock policy gradient")
    for i, r in enumerate(records):
        r["turn_advantages"] = [
            advantages[i, start].item() for start, _ in assistant_spans(mask[i])
        ]
        r["step_signals"] = [t.step for t in turns[i]]
    return {
        "mock_zero_var_group_ratio": zero_var_group_ratio(rewards.sum(-1), group_ids),
        "observation_bytes": int(observed.sum()),
        "observation_mask_nonzero": int(mask[observed].count_nonzero()),
        "observation_gradient_max_abs": logp.grad[observed].abs().max().item(),
        "gradient_device": str(logp.device),
        "token_proxy": "UTF-8 bytes",
        "config": config,
    }


def run(out):
    torch.set_num_threads(1)
    config = yaml.safe_load((ROOT / "configs/smoke_cpu.yaml").read_text(encoding="utf-8"))
    print(LABEL, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    # Stage a fresh set of synthetic files on every invocation. Repeated runs
    # neither append rows to old fixtures nor delete unrelated files.
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        prepared = fixtures(stage, config["seed"])
        manifest = stage / "splits_manifest.json"
        verify_manifest(manifest)
        parquet = stage / "val.parquet"
        count = export_parquet(manifest, "val", parquet)
        rows = pq.read_table(parquet).to_pylist()
        parquet.unlink()  # embeds temporary absolute paths, the verified JSONL is portable
        print(
            f"split verification OK | 5 synthetic splits | {count} validation questions", flush=True
        )
        records = asyncio.run(collect(prepared["val"], rows, config))
        diagnostics = check_credit(records, config)
        print(
            f"CPU mock | {len(records)} trajectories | {sum(len(r['trace']) for r in records)} tool calls"
            f" | observation mask nonzero={diagnostics['observation_mask_nonzero']}"
            f" | max abs gradient={diagnostics['observation_gradient_max_abs']}",
            flush=True,
        )
        stats = build_smoke_report(
            stage,
            records,
            seed=config["seed"],
            n_boot=config["bootstrap_draws"],
            manifest_path=manifest,
            diagnostics=diagnostics,
        )
        if not stats["audit"]["counterfactual_n"] or not stats["recovery"]["with_tool"]:
            raise ValueError("missing audit coverage")
        if len(list(stage.glob("*.svg"))) != 4 or len(list(stage.glob("*.png"))) != 4:
            raise ValueError("expected four chart pairs")
        for path in stage.iterdir():
            path.replace(out / path.name)
    verify_manifest(out / "splits_manifest.json")
    print(
        f"EX + recovery + row perturbation OK | bootstrap={config['bootstrap_draws']} | 4 SVG + 4 PNG"
    )
    print(f"PASS | {out / 'report.md'} | {out / 'statistics.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/cpu_smoke"))
    run(parser.parse_args().out)
