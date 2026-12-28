"""Use the installed single-turn and multi-turn agent loops for inference and CPU checks."""

from verl_sqlagent.m1.runtime import ROOT


def prepare_hidden_fixture():
    """Only for --check-cpu. The vendor's patched config queries DEVICE at import time."""
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    from verl_sqlagent.m1.runtime import SINGLE

    if not SINGLE:
        return
    import torch

    if (
        os.environ.get("HIP_VISIBLE_DEVICES") != ""
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("VLLM_PLUGINS") != ""
        or torch.cuda.is_available()
        or torch.cuda.device_count()
    ):
        raise RuntimeError("CPU fixtures require hidden hardware and VLLM_PLUGINS=''")
    print("CPU MOCK ONLY: static SITE_ARCH metadata for vllm.config import", flush=True)
    metadata = SimpleNamespace(gcnArchName="SITE_ARCH")
    with patch.object(torch.cuda, "get_device_properties", return_value=metadata):
        import vllm.config  # noqa: F401
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("expected no device initialization in the CPU fixture")


def make_loops(config, tokenizer, client):
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
    from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
    from verl.utils.dataset.rl_dataset import RLHFDataset

    from verl_sqlagent.tools.sqlite_tool import SQLiteTool

    tool = SQLiteTool.from_config(ROOT / "configs/tools_sqlite.yaml")
    kwargs = {
        "trainer_config": DictConfigWrap(config=config),
        "data_config": DictConfigWrap(config.data),
        "server_manager": client,
        "tokenizer": tokenizer,
        "processor": None,
        "dataset_cls": RLHFDataset,
        "hf_model_type": "qwen3",
    }
    return SingleTurnAgentLoop(**kwargs), ToolAgentLoop(**kwargs, tools=ToolListWrap([tool]))


async def cpu_fixture(config, file):
    import json
    import os
    from pathlib import Path

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer
    from verl import DataProto
    from verl.trainer.ppo.reward import load_reward_manager
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.rollout.replica import TokenOutput

    from verl_sqlagent.data.prompt_budget import single_turn
    from verl_sqlagent.m1 import loss_probe, rollout_probe, trainer_probe
    from verl_sqlagent.m1.measure import segments, verify_observations
    from verl_sqlagent.m1.runtime import MODEL

    if torch.cuda.device_count() != 0:
        raise RuntimeError("CPU check expects GPUs hidden")
    if (
        not hasattr(rollout_probe.ObservedWorker, "sqlagent_measure_adapter")
        or not trainer_probe.ObservedTaskRunner
    ):
        raise ValueError("missing measurement hooks")
    Omega = config.actor_rollout_ref
    actor = omega_conf_to_dataclass(Omega.actor)
    for cfg in (Omega.rollout, Omega.model):
        print("validated", type(omega_conf_to_dataclass(cfg)).__name__, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    row = pq.read_table(file).to_pylist()[0]

    class FixedClient:
        def __init__(self):
            self.replies = []

        async def generate(self, **kwargs):
            text = self.replies.pop(0) + "<|im_end|>"
            return TokenOutput(
                token_ids=tokenizer.encode(text, add_special_tokens=False),
                stop_reason="completed",
                extra_fields={"min_global_steps": 0, "max_global_steps": 0},
            )

    client = FixedClient()
    single, multi = make_loops(config, tokenizer, client)
    call = '<tool_call>\n{"name":"execute_sql","arguments":{"sql":"SELECT DISTINCT flag FROM samples"}}\n</tool_call>'
    answer = "<solution>SELECT 1;</solution>"
    client.replies = [answer, call, answer]
    solo = await single.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": single_turn(row["prompt"][0]["content"])}],
    )
    result = await multi.run(
        sampling_params={}, raw_prompt=row["prompt"], tools_kwargs=row["extra_info"]["tools_kwargs"]
    )
    spans = segments(result.response_ids, result.response_mask, tokenizer.decode)
    print("CPU synthetic spans", spans, flush=True)
    if (
        not all(solo.response_mask)
        or not verify_observations(spans, 1)
        or result.extra_fields.get("tool_call_count") != 1
        or result.extra_fields["sql_trace"][0]["status"] != "OK"
    ):
        raise ValueError("native tool protocol or mask failed")
    manager = load_reward_manager(config, tokenizer)
    response = torch.tensor([result.response_ids])
    non_tensors = {
        k: np.array([row[k]], dtype=object) for k in ("data_source", "reward_model", "extra_info")
    }
    non_tensors["tool_extra_fields"] = np.array([result.extra_fields], dtype=object)
    data = DataProto.from_dict(
        tensors={"responses": response, "attention_mask": torch.ones_like(response)},
        non_tensors=non_tensors,
    )
    scored = (await manager.run_single(data))["reward_extra_info"]
    if not scored["format_ok"] or scored["tool_call_count"] != 1:
        raise ValueError("reward integration failed")
    out = Path(os.environ["SQLAGENT_AUDIT_DIR"])
    (out / "step.txt").write_text("0")
    mask = torch.tensor([result.response_mask]).bool()
    logp = torch.zeros_like(mask, dtype=torch.float, requires_grad=True)
    actor.global_batch_info.update(
        dp_size=1, batch_num_tokens=mask.sum(), global_batch_size=1, loss_scale_factor=None
    )
    loss, _ = loss_probe.observed_policy_loss(
        old_log_prob=logp.detach(),
        log_prob=logp,
        advantages=torch.ones_like(logp),
        response_mask=mask,
        config=actor,
    )
    loss.backward()
    grad = json.loads((out / "actor-0.jsonl").read_text())["d_loss_d_logp"]
    if any(grad[i] for i, m in enumerate(result.response_mask) if not m) or not any(grad):
        raise ValueError("synthetic gradient observer failed")
    print(
        "CPU FIXTURE PASS: native loops + SQLiteTool + reward + backward observer. No generation.",
        flush=True,
    )
