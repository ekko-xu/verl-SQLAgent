"""Common single-card, read-only execution protocol for every frozen arm."""

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verl_sqlagent.data.prompt_budget import single_turn
from verl_sqlagent.env.sql_normalize import extract_solution
from verl_sqlagent.eval.panels import BASE, load, save
from verl_sqlagent.eval.schedule import batches
from verl_sqlagent.m1 import frozen
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.native_loop import make_loops

CONCURRENCY = 64


def arguments(adapter):
    out = frozen.args()
    out.max_num_seqs = CONCURRENCY
    out.gpu_memory_utilization = 0.76
    out.max_num_batched_tokens = 12288
    if adapter:
        out.enable_lora = True
        out.max_loras = 1
        out.max_lora_rank = 32
        out.lora_dtype = "bfloat16"
    if out.tensor_parallel_size != 1 or not out.enforce_eager:
        raise RuntimeError("single eager engine required")
    return out


class Engine:
    def __init__(self, engine, lora_request=None):
        self.engine = engine
        self.request = lora_request

    def generate(self, prompt, params, request_id):
        return self.engine.generate(prompt, params, request_id, lora_request=self.request)


def clean_input(q, multi):
    """Only public text and a trusted SQLite binding are sent to the loop."""
    content = q["content"] if multi else single_turn(q["content"])
    tool = {"execute_sql": {"create_kwargs": {"db_path": q["db_path"]}}} if multi else {}
    return [{"role": "user", "content": content}], tool


def profile(index, draw):
    return {
        "temperature": 0.8 if draw else 0.0,
        "top_p": 0.95 if draw else 1.0,
        "seed": 42 + index * 9 + draw,
    }


def evaluate_output(question, reference, result, events, tokenizer, arm, draw):
    index = question["index"]
    if (question["db_id"], question["question_id"]) != (
        reference["db_id"],
        reference["question_id"],
    ):
        raise ValueError("invalid reference pairing")
    row = {
        "data_source": question["split"],
        "extra_info": {k: question[k] for k in ("db_path", "db_id", "question_id", "index")}
        | {"evaluation_only": True},
        "reward_model": {
            "ground_truth": {k: reference[k] for k in ("gold_rows", "gold_hash", "executable")}
        },
    }
    record = frozen.grade(
        row,
        result,
        events,
        tokenizer,
        int(arm != "0a"),
    )
    answer = tokenizer.decode(result.response_ids, skip_special_tokens=True)
    sql = extract_solution(answer) if record["format_ok"] else None
    if record["format_ok"] and not sql:
        raise ValueError("solution mismatch")
    if reference["executable"] and record["ex"] != (
        record["result_hash"] == reference["gold_hash"]
    ):
        raise ValueError("inconsistent EX")
    if (not reference["executable"] and record["ex"]) or sum(record["mask"]) != sum(
        e["new_tokens"] for e in events
    ):
        raise ValueError("invalid grade or generation mask")
    record.update(
        arm=arm,
        split=question["split"],
        sampling=profile(index, draw),
        draw=draw,
        difficulty=question["difficulty"],
        executable=reference["executable"],
        sql=sql,
    )
    return record


async def sample(loops, client, tokenizer, public, reference, arm, draw):
    multi = arm != "0a"
    messages, tool = clean_input(public, multi)
    sampling = profile(public["index"], draw)
    result = await loops[int(multi)].run(
        sampling_params=sampling, raw_prompt=messages, tools_kwargs=tool
    )
    events = client.events.pop(sampling["seed"])
    return await asyncio.to_thread(
        evaluate_output, public, reference, result, events, tokenizer, arm, draw
    )


def jobs(rows, draws):
    if draws:
        chosen = set(read(BASE / "index.json")["bird_300"])
        rows = [q for q in rows if q["question_id"] in chosen]
        if len(rows) != 300 or any(q["split"] != "test_bird" for q in rows):
            raise ValueError("wrong stratified panel")
    return [(q["index"], draw) for q in rows for draw in (range(1, 9) if draws else (0,))]


def resume(source, rows, arm, todo):
    out = {}
    if source and source.is_file():
        with source.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                r = json.loads(line)
                i, d = r["index"], r["draw"]
                q = rows[i]
                if (
                    (i, d) not in todo
                    or (i, d) in out
                    or r["arm"] != arm
                    or r["sampling"] != profile(i, d)
                    or any(q[k] != r[k] for k in ("split", "question_id", "db_id"))
                ):
                    raise ValueError("incorrect partial panel")
                out[i, d] = r
    return out


async def batch(loops, client, tokenizer, rows, gold, arm, draws, directory, prior):
    start = time.monotonic()
    key = rows[0]["split"]
    name = f"{arm}-{key}-{'k8' if draws else 'greedy'}.jsonl"
    todo = jobs(rows, draws)
    prev = resume(prior / name if prior else None, rows, arm, set(todo))
    queue = asyncio.Queue()
    for pair in todo:
        if pair not in prev:
            queue.put_nowait(pair)
    count = len(prev)
    tokens = 0
    path = directory / name
    with path.open("x") as target:
        for r in prev.values():
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=target)
        target.flush()

        async def worker():
            nonlocal count, tokens
            while not queue.empty():
                i, d = queue.get_nowait()
                record = await sample(loops, client, tokenizer, rows[i], gold[i], arm, d)
                count += 1
                tokens += sum(record["mask"])
                print(
                    json.dumps(record, ensure_ascii=False, allow_nan=False), file=target, flush=True
                )
                if count % 50 == 0 or count == len(todo):
                    elapsed = time.monotonic() - start
                    print(
                        f"{name} {count}/{len(todo)} {elapsed:.1f}s {tokens / max(0.001, elapsed):.1f} generated tokens/s",
                        flush=True,
                    )

        await frozen.run_workers(worker, CONCURRENCY + 16)
        os.fsync(target.fileno())
    if count != len(todo) or client.events:
        raise ValueError("missing frozen results")
    return {
        "file": name,
        "rows": count,
        "reused": len(prev),
        "sha256": rt.sha(path),
        "wall_s": time.monotonic() - start,
    }


async def run(out, arms, panels, plan, adapter, prior):
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.async_llm import AsyncLLM

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=8))
    tokenizer = AutoTokenizer.from_pretrained(rt.MODEL, local_files_only=True)
    engine = AsyncLLM.from_engine_args(arguments(adapter))
    receipts = []
    try:
        request = None
        if adapter:
            request = LoRARequest(f"arm{arms[0]}", int(arms[0]), str(adapter))
            if (
                not await engine.add_lora(request)
                or request.lora_int_id not in await engine.list_loras()
            ):
                raise RuntimeError("adapter load was not confirmed")
            print("loaded frozen LoRA", request.lora_int_id, flush=True)
        client = frozen.Client(Engine(engine, request))
        loops = make_loops(frozen.config(), tokenizer, client)
        for arm, key, draws in plan:
            rows, gold = panels[key]
            receipt = await batch(loops, client, tokenizer, rows, gold, arm, draws, out, prior)
            receipts.append(receipt)
            save(out / "progress.json", receipts)
    finally:
        engine.shutdown()
    return receipts


def launch(arms, keys, draws=False, adapter=None, prior=None, *, plus_k8=False, seal=None):
    plan = batches(arms, keys, draws, plus_k8)
    baseline = arms == ["0a", "0b"] and not draws and not adapter
    if bool(adapter) != (arms[0] in {"2", "3"}):
        raise ValueError("missing or unexpected weights")
    if adapter:
        adapter = adapter.resolve(strict=True)
        selection = read(adapter.parent.parent / "selected.json")
        if (
            selection["arm"] != arms[0]
            or selection["path"] != str(adapter)
            or selection["sha256"] != rt.sha(adapter / "adapter_model.safetensors")
            or selection["config_sha256"] != rt.sha(adapter / "adapter_config.json")
        ):
            raise ValueError("only the val-selected, immutable adapter may be scored")
    panels = {k: load(k) for k in dict.fromkeys(t[1] for t in plan)}
    protocol = {
        "arms": arms,
        "splits": keys,
        "k8": draws,
        "panels": rt.sha(BASE / "index.json"),
        "adapter": str(adapter) if adapter else None,
        "concurrency": CONCURRENCY,
        "sampling": "temp0.8/top_p0.95" if draws else "greedy",
        "weights": rt.sha(adapter / "adapter_model.safetensors") if adapter else None,
    }
    if plus_k8:
        protocol["plus_k8"] = True
    if seal:
        protocol["training_seal"] = seal
    if prior:
        prior = prior.resolve(strict=True)
        start = read(prior / "start.json")
        if (
            not prior.is_relative_to(rt.ROOT / "artifacts")
            or start["protocol"] != protocol
            or start["commit"] != rt.git()
        ):
            raise ValueError("resume requires matching frozen model, code, and prompts")
    stage = "baseline" if baseline else "frozen"
    with rt.project_devices(
        stage, extra={"protocol": protocol, "resume": str(prior) if prior else None}
    ) as out:
        results = asyncio.run(run(out, arms, panels, plan, adapter, prior))
    save(
        out / "complete.json",
        {
            "runs": results,
            "start": rt.sha(out / "start.json"),
            "hardware": rt.sha(out / "hardware.json"),
        },
    )
    print("FROZEN COMPLETE", out, flush=True)
    return out


async def check_cpu():
    from types import SimpleNamespace

    from verl_sqlagent.env.sql_normalize import normalize_sql
    from verl_sqlagent.m1.native_loop import prepare_hidden_fixture

    os.environ.update(rt.environment())
    prepare_hidden_fixture()
    import torch
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest

    class EngineFixture:
        async def generate(self, prompt, params, request_id, lora_request):
            assert lora_request is request
            text = "<solution>SELECT 1;</solution><|im_end|>"
            ids = tokenizer.encode(text, add_special_tokens=False)
            yield SimpleNamespace(
                finished=True, outputs=[SimpleNamespace(token_ids=ids, finish_reason="stop")]
            )

    assert not torch.cuda.device_count()
    tokenizer = AutoTokenizer.from_pretrained(rt.MODEL, local_files_only=True)
    from tempfile import TemporaryDirectory

    import pyarrow.parquet as pq

    from verl_sqlagent.m1.fixture import synthetic_data

    with TemporaryDirectory(dir=rt.TMP) as temp:
        row = pq.read_table(synthetic_data(Path(temp))).to_pylist()[0]
        public = {
            **row["extra_info"],
            "split": "test_bird",
            "content": row["prompt"][0]["content"],
            "difficulty": "test",
        }
        gold = {
            **json.loads(row["reward_model"]["ground_truth"]),
            "executable": True,
            "db_id": public["db_id"],
            "question_id": public["question_id"],
        }
        for arm in ("0a", "0b", "2", "3"):
            request = LoRARequest(f"fixture{arm}", int(arm), temp) if arm in ("2", "3") else None
            assert arguments(request).enable_lora == bool(request)
            client = frozen.Client(Engine(EngineFixture(), request))
            loops = make_loops(frozen.config(), tokenizer, client)
            for draw in (0, 1, 8):
                rec = await sample(loops, client, tokenizer, public, gold, arm, draw)
                assert rec["format_ok"] and normalize_sql(rec["sql"]) == "SELECT 1;"
                assert not client.events and rec["draw"] == draw
                assert rec["sampling"] == profile(public["index"], draw)
    print("MOCK PASS CPU ONLY, 4 arms, greedy and K8 boundary draws", flush=True)
