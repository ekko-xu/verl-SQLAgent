"""Native veRL inference loops, one local frozen vLLM engine, no optimizer or trainer."""

import asyncio
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from verl_sqlagent.data.prompt_budget import MAX_PROMPT, MAX_RESPONSE, single_turn
from verl_sqlagent.env.sql_normalize import extract_solution
from verl_sqlagent.m1.measure import segments, verify_observations
from verl_sqlagent.m1.native_loop import make_loops
from verl_sqlagent.m1.runtime import MODEL, ROOT, WORLD, check_space
from verl_sqlagent.rewards.verl_reward import compute_score

N = 200
DRAWS = 9


def config():
    from omegaconf import OmegaConf

    overlay = OmegaConf.load(ROOT / "configs/verl_grpo_2x4090.yaml")
    multi = overlay.actor_rollout_ref.rollout.multi_turn
    multi.max_tool_response_length = 900
    multi.tool_response_truncate_side = "middle"
    multi.max_user_turns = None
    multi.format = "hermes"
    return OmegaConf.create(
        {
            "data": {"apply_chat_template_kwargs": {}},
            "actor_rollout_ref": {
                "rollout": {
                    "max_model_len": 5120,
                    "prompt_length": MAX_PROMPT,
                    "response_length": MAX_RESPONSE,
                    "multi_turn": multi,
                    "full_determinism": False,
                }
            },
        }
    )


def args():
    from vllm.engine.arg_utils import AsyncEngineArgs

    return AsyncEngineArgs(
        model=str(MODEL),
        tokenizer=str(MODEL),
        dtype="bfloat16",
        tensor_parallel_size=WORLD,
        distributed_executor_backend="mp",
        enforce_eager=True,
        max_model_len=5120,
        seed=42,
        disable_custom_all_reduce=True,
        gpu_memory_utilization=0.70,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        disable_log_stats=True,
        enable_prefix_caching=True,
        enable_lora=False,
        trust_remote_code=False,
        generation_config="vllm",
    )


class Client:
    def __init__(self, engine):
        self.engine = engine
        self.events = defaultdict(list)

    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        from verl.workers.rollout.replica import TokenOutput
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        seed = sampling_params["seed"]
        events = self.events[seed]
        turn = len(events)
        initial = events[0]["length"] if events else len(prompt_ids)
        remaining = min(initial + MAX_RESPONSE, 5120) - len(prompt_ids)
        if initial > MAX_PROMPT or not 0 < remaining <= MAX_RESPONSE or turn >= 5:
            raise ValueError("invalid token or turn budget")
        params = SamplingParams(
            temperature=sampling_params["temperature"],
            top_p=sampling_params["top_p"],
            top_k=-1,
            seed=seed + turn * 100000,
            max_tokens=remaining,
            stop_token_ids=sorted({151645, 151643, *sampling_params.get("stop_token_ids", [])}),
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        final = None
        async for part in self.engine.generate(
            {"prompt_token_ids": prompt_ids}, params, f"{request_id}-{turn}"
        ):
            final = part
        if final is None or not final.finished or len(final.outputs) != 1:
            raise ValueError("incomplete generation")
        response = final.outputs[0]
        ids = list(response.token_ids)
        if not ids or len(ids) > remaining or response.finish_reason not in {"stop", "length"}:
            raise ValueError("unexpected sampling result")
        events.append(
            {"length": len(prompt_ids), "new_tokens": len(ids), "stop": response.finish_reason}
        )
        return TokenOutput(token_ids=ids, stop_reason="completed")


def valid_protocol(spans, trace, turns):
    """A direct solution is allowed. Every requested tool must have actually run."""
    assistants = [s["text"] for s in spans if s["mask"]]
    if (
        len(assistants) != turns
        or turns != len(trace) + 1
        or turns > 5
        or not verify_observations(spans, len(trace))
    ):
        return False
    for turn, call in zip(assistants[:-1], trace, strict=True):
        matches = re.findall(r"<tool_call>(.*?)</tool_call>", turn, re.S)
        if len(matches) != 1 or not call["valid_call"] or "<solution>" in turn:
            return False
        if turn.count("<tool_call>") != 1 or turn.count("</tool_call>") != 1:
            return False
        try:
            actual = json.loads(matches[0])
        except (ValueError, TypeError):
            return False
        if actual != {"name": "execute_sql", "arguments": {"sql": call["sql"]}}:
            return False
    return extract_solution(assistants[-1]) is not None and not re.search(
        r"<\s*/?\s*(?:observation|tool_response)\b", assistants[-1], re.I
    )


def grade(row, output, events, tokenizer, draw):
    meta = row["extra_info"]
    spans = segments(output.response_ids, output.response_mask, tokenizer.decode)
    text = tokenizer.decode(output.response_ids, skip_special_tokens=True)
    trace = output.extra_fields.get("sql_trace", [])
    turns = len(events)
    if (
        turns > 5
        or len(trace) > 4
        or len(output.prompt_ids) > MAX_PROMPT
        or len(output.response_ids) > MAX_RESPONSE
        or (not draw and (trace or turns != 1))
    ):
        raise ValueError("invalid trajectory budget")
    info = {**meta, "sql_trace": trace, "tool_call_count": len(trace), "assistant_turns": turns}
    start = time.perf_counter_ns()
    score = compute_score(row["data_source"], text, row["reward_model"]["ground_truth"], info)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    ok = score["format_ok"] and valid_protocol(spans, trace, turns)
    return {
        "index": meta["index"],
        "question_id": meta["question_id"],
        "db_id": meta["db_id"],
        "draw": draw,
        "compliant": ok,
        "grade_ms": elapsed,
        "trace": trace,
        "events": events,
        "ids": output.response_ids,
        "mask": output.response_mask,
        "spans": spans,
        **score,
    }


async def candidate(loops, client, row, draw, tokenizer):
    index = row["extra_info"]["index"]
    seed = 42 + index * DRAWS + draw
    profile = {"temperature": 0.8 if draw else 0.0, "top_p": 0.95 if draw else 1.0, "seed": seed}
    messages = (
        row["prompt"]
        if draw
        else [{"role": "user", "content": single_turn(row["prompt"][0]["content"])}]
    )
    loop = loops[1] if draw else loops[0]
    # Neither the questions' SQL nor cached rows are ever sent to the engine.
    out = await loop.run(
        sampling_params=profile,
        raw_prompt=messages,
        tools_kwargs=row["extra_info"]["tools_kwargs"] if draw else {},
    )
    events = client.events.pop(seed)
    result = await asyncio.to_thread(grade, row, out, events, tokenizer, draw)
    result["sampling"] = profile
    return result


def resume_records(previous, rows, protocol, commit):
    if previous is None:
        return {}
    previous = previous.resolve(strict=True)
    if previous.parent != ROOT / "artifacts/m1/day1":
        raise ValueError("invalid resume path")
    meta = json.loads((previous / "start.json").read_text())
    if meta["protocol"] != protocol or meta["commit"] != commit:
        raise ValueError("refuse to mix diagnostic runs with different inputs or code")
    completed = {}
    with (previous / "samples.jsonl").open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            r = json.loads(line)
            i, d = r["index"], r["draw"]
            item = rows[i]["extra_info"]
            if (
                not 0 <= i < N
                or not 0 <= d < DRAWS
                or (i, d) in completed
                or (item["db_id"], item["question_id"]) != (r["db_id"], r["question_id"])
            ):
                raise ValueError("incorrect candidate in resume input")
            completed[i, d] = r
    if len(completed) == N * DRAWS:
        raise ValueError("this diagnostic is already complete")
    return completed


async def run_workers(worker, count):
    """Python 3.10 equivalent of a fail-fast task group."""
    tasks = [asyncio.create_task(worker()) for _ in range(count)]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def evaluate(out, rows, previous):
    from transformers import AutoTokenizer
    from vllm.v1.engine.async_llm import AsyncLLM

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=4))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    engine = AsyncLLM.from_engine_args(args())
    try:
        client = Client(engine)
        loops = make_loops(config(), tokenizer, client)
        started = time.monotonic()
        count = len(previous)
        pending = asyncio.Queue()
        for mode in (range(1), range(1, DRAWS)):
            for i, row in enumerate(rows):
                for d in mode:
                    if (i, d) not in previous:
                        pending.put_nowait((row, d))
        with (out / "samples.jsonl").open("x") as f:
            for rec in previous.values():
                print(json.dumps(rec, ensure_ascii=False, allow_nan=False), file=f)
            f.flush()

            async def worker():
                nonlocal count
                while not pending.empty():
                    row, d = pending.get_nowait()
                    r = await candidate(loops, client, row, d, tokenizer)
                    count += 1
                    if count % 200 == 0:
                        check_space(300_000_000)
                    print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f, flush=True)
                    if count % 10 == 0:
                        print(
                            f"frozen val {count}/{N * DRAWS}, {time.monotonic() - started:.1f}s",
                            flush=True,
                        )

            await run_workers(worker, 32)
        if count != N * DRAWS or client.events:
            raise RuntimeError("incomplete diagnostic")
    finally:
        engine.shutdown()


async def check_cpu():
    """Real vLLM sampling objects with a fake generative engine on the synthetic mini DB."""
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from verl_sqlagent.m1.fixture import synthetic_data
    from verl_sqlagent.m1.runtime import TMP

    if torch.cuda.device_count() != 0:
        raise RuntimeError("CPU check requires hidden GPUs")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if args().tensor_parallel_size != WORLD:
        raise ValueError("wrong GPU count")

    class FixedEngine:
        async def generate(self, prompt, params, request_id):
            if params.temperature > 0 and request_id.endswith("-0"):
                text = '<tool_call>\n{"name":"execute_sql","arguments":{"sql":"SELECT DISTINCT flag FROM samples"}}\n</tool_call>'
            else:
                text = "<solution>SELECT 1;</solution>"
            ids = tokenizer.encode(text + "<|im_end|>", add_special_tokens=False)
            yield SimpleNamespace(
                finished=True, outputs=[SimpleNamespace(token_ids=ids, finish_reason="stop")]
            )

    with tempfile.TemporaryDirectory(dir=TMP) as d:
        row = pq.read_table(synthetic_data(Path(d))).to_pylist()[0]
        client = Client(FixedEngine())
        loops = make_loops(config(), tokenizer, client)
        records = await asyncio.gather(
            *(candidate(loops, client, row, k, tokenizer) for k in range(9))
        )
    if not all(r["compliant"] and r["tool_call_count"] == int(r["draw"] > 0) for r in records):
        raise ValueError("incompatible vLLM sampling or veRL tools")
    print(
        "CPU FIXTURE PASS: 1 single + 8 multi-turn native loops with synthetic tokens only",
        flush=True,
    )
