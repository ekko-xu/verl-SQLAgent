"""CPU-only end-to-end verification of V1 streaming, including actual Ray and TransferQueue."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.m1 import runtime  # noqa: E402
from verl_sqlagent.m1.day0_config import compose_config  # noqa: E402
from verl_sqlagent.m1.fixture import synthetic_data  # noqa: E402


class ScriptedClient:
    def __init__(self, tokenizer):
        turns = [
            '<tool_call>\n{"name":"execute_sql","arguments":{"sql":"SELECT DISTINCT flag FROM samples"}}\n</tool_call>',
            '<tool_call>\n{"name":"execute_sql","arguments":{"sql":"SELECT 1"}}\n</tool_call>',
            "<solution>SELECT 1;</solution>",
        ]
        self.ids = [
            tokenizer.encode(turn + "<|im_end|>", add_special_tokens=False) for turn in turns
        ]
        self.turn = 0

    async def generate(self, **kwargs):
        from verl.workers.rollout.replica import TokenOutput

        response = self.ids[self.turn % len(self.ids)]
        self.turn += 1
        return TokenOutput(
            token_ids=response,
            stop_reason="completed",
            extra_fields={"min_global_steps": 0, "max_global_steps": 0},
        )


def run(out):
    import pyarrow.parquet as pq
    import ray
    import torch
    import transfer_queue as tq
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.trainer.ppo.core_algos import register_adv_est
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    from verl_sqlagent.algo.mt_sql_credit import assistant_spans

    if torch.cuda.device_count():
        raise ValueError("expected CPU only")
    file = synthetic_data(out)
    cfg = compose_config(out, file)
    cfg.reward.num_workers = 1
    cfg.reward.reward_manager.source = "importlib"
    cfg.reward.reward_manager.name = "MarkerManager"
    cfg.reward.reward_manager.module.path = str(runtime.ROOT / "scripts/m1_probe_plugin.py")
    cfg.algorithm.adv_estimator = "m1_probe_only"
    cfg.algorithm.rollout_correction = None
    plugin = out / "synthetic.yaml"
    plugin.write_text("- name: wired_probe\n  _target_: m1_probe_plugin.WrappedOutputOnly\n")
    cfg.actor_rollout_ref.rollout.agent.agent_loop_config_path = str(plugin)
    cfg.actor_rollout_ref.rollout.n = 1
    cfg.actor_rollout_ref.rollout.calculate_log_probs = False
    cfg.ray_kwargs.ray_init.num_gpus = 0
    OmegaConf.resolve(cfg)
    row = pq.read_table(file).to_pylist()[0]
    tokenizer = AutoTokenizer.from_pretrained(runtime.MODEL, local_files_only=True)
    received = []

    @register_adv_est("m1_probe_only")
    def audit(token_level_rewards, response_mask, **kwargs):
        received.append(token_level_rewards.detach().clone())
        return token_level_rewards * response_mask, token_level_rewards

    tq.init(cfg.transfer_queue)
    try:
        manager = RewardLoopManager(cfg)
        worker = AgentLoopWorkerTQ.options(num_gpus=0).remote(
            config=cfg,
            llm_client=ScriptedClient(tokenizer),
            reward_loop_worker_handles=manager.reward_loop_worker_handles,
        )
        keys = []
        for label in ["tool_agent", "wired_probe"]:
            kwargs = dict(
                agent_name=label,
                uid=label,
                session_id=0,
                global_steps=0,
                raw_prompt=row["prompt"],
                reward_model=row["reward_model"],
                data_source=row["data_source"],
                extra_info=row["extra_info"],
                tools_kwargs=row["extra_info"]["tools_kwargs"],
            )
            trajectory = {"step": 0, "sample_index": 0, "rollout_n": 1, "validate": False}
            ray.get(
                worker._run_agent_loop.remote({}, trajectory, trace=False, **kwargs), timeout=240
            )
            keys.append(f"{label}_0_0")
            print("Stored in TransferQueue", label, flush=True)
        batch = tq.KVBatchMeta(keys=keys, partition_id="train", tags=[{}, {}])
        PPOTrainerSync._compute_advantage(SimpleNamespace(config=cfg), batch, {})
        fields = tq.kv_batch_get(
            keys=keys,
            partition_id="train",
            select_fields=["rm_scores", "advantages", "response_mask", "extra_fields", "uid"],
        )
        expected = received[0]
        masks = fields["response_mask"].unbind()
        serialized = []
        for i, (mask, rm, adv) in enumerate(
            zip(masks, fields["rm_scores"].unbind(), fields["advantages"].unbind(), strict=True)
        ):
            spans = assistant_spans(mask)
            if not (
                torch.equal(rm, expected[i, : len(mask)])
                and torch.equal(rm, adv)
                and not rm[mask == 0].any()
                and len(spans) == 3
            ):
                raise ValueError("reward field was lost or a tool token was rewarded")
            probe = [float(adv[end - 1]) for _, end in spans]
            target = [0.0, 0.0, 1.0] if i == 0 else [0.03, -0.01, 1.0]
            if not torch.allclose(
                torch.tensor(probe), torch.tensor(target), atol=1e-7
            ) or rm.count_nonzero() != (1 if not i else 3):
                raise ValueError("unexpected token rewards")
            serialized.append(
                {
                    "loop": keys[i],
                    "uid": str(fields["uid"][i]),
                    "assistant_spans": spans,
                    "rewards_at_ends": probe,
                    "marker_worker": fields["extra_fields"][i]["reward_extra_info"]["pid"],
                    "masked_token_count": int((mask == 0).sum()),
                    "masked_reward_abs_max": float(rm[mask == 0].abs().max()),
                }
            )
        result = {
            "git": runtime.git(),
            "cuda": torch.cuda.device_count(),
            "control_and_adapter": serialized,
            "scope": "scripted CPU replies -> ToolAgentLoop -> Ray RewardLoopWorker -> TransferQueue -> PPOTrainer._compute_advantage -> test estimator",
        }
        runtime.check_space()
        (runtime.OUT / "queue_contract.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        tq.kv_clear(keys=keys, partition_id="train")
    finally:
        tq.close()


if __name__ == "__main__":
    os.environ.update(runtime.environment())
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TRANSFER_QUEUE_ENABLE"] = "1"
    runtime.check_space(250_000_000)
    import ray

    with tempfile.TemporaryDirectory(dir=runtime.TMP) as tmp:
        env = {
            **runtime.environment(),
            "PYTHONPATH": f"{runtime.ROOT}/src:{runtime.ROOT}/scripts",
            "CUDA_VISIBLE_DEVICES": "",
            "TRANSFER_QUEUE_ENABLE": "1",
            "SQLAGENT_AUDIT_DIR": tmp,
        }
        ray.init(
            address="local",
            num_cpus=8,
            num_gpus=0,
            include_dashboard=False,
            _node_ip_address="127.0.0.1",
            _temp_dir=str(runtime.TMP / "r"),
            object_store_memory=256 * 1024**2,
            runtime_env={"env_vars": env, "py_executable": sys.executable},
        )
        try:
            run(Path(tmp))
        finally:
            ray.shutdown()
