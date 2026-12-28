"""M1 CPU probe only, using an artificial span and scalar. Does not train a policy."""

import asyncio
import json
import os
import sys
from pathlib import Path

import ray
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase


class ProbeManager(RewardManagerBase):
    async def run_single(self, data):
        return {"reward_score": 1.0, "reward_extra_info": {"markers": [0.03]}}

    @classmethod
    def assemble_rm_scores(cls, data, scores):
        values = super().assemble_rm_scores(data, scores)
        values[0, 1] = 0.03
        return values


def check_worker(root):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from tensordict import TensorDict
    from verl import DataProto
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
    from verl.tools.tool_registry import initialize_tools_from_config
    from verl.trainer.ppo.core_algos import get_adv_estimator_fn, register_adv_est
    from verl.trainer.ppo.ray_trainer import compute_advantage
    from verl.trainer.ppo.reward import load_reward_manager

    import verl_sqlagent.algo.mt_sql_credit as credit

    assert torch.cuda.device_count() == 0
    assert get_adv_estimator_fn("mt_sql_credit").__module__ == credit.__name__
    (tool,) = initialize_tools_from_config(str(root / "configs/tools_sqlite.yaml"))
    assert tool.name == "execute_sql"
    cfg = OmegaConf.create(
        {
            "reward": {
                "reward_manager": {
                    "source": "importlib",
                    "name": "ProbeManager",
                    "module": {"path": str(root / "scripts/check_verl_contract.py")},
                },
                "custom_reward_function": {
                    "path": "pkg://verl_sqlagent.rewards.verl_reward",
                    "name": "compute_score",
                },
            }
        }
    )
    mask = torch.tensor([[1, 1, 0, 0, 1, 1]])
    data = DataProto(
        batch=TensorDict(
            {
                "prompts": torch.ones(1, 2, dtype=torch.long),
                "responses": torch.arange(6)[None, :],
                "attention_mask": torch.ones(1, 8, dtype=torch.long),
                "response_mask": mask,
            },
            batch_size=1,
        ),
        non_tensor_batch={"uid": np.array(["probe"])},
    )

    async def run():
        manager = load_reward_manager(cfg, None)
        return manager, await manager.run_single(data)

    manager, result = asyncio.run(run())
    batch = manager.assemble_rm_scores(data, [result["reward_score"]])
    args = {
        "prompt_ids": [1, 2],
        "response_ids": list(range(6)),
        "response_mask": mask[0].tolist(),
        "metrics": AgentLoopMetrics(),
        "reward_score": result["reward_score"],
        "extra_fields": {"reward_extra_info": result["reward_extra_info"]},
    }
    default = AgentLoopOutput(**args).as_dict()["rm_scores"]
    assert default.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    # Probe an external output type, NOT the default veRL streaming path.
    class OutputProbe(AgentLoopOutput):
        def as_dict(self):
            fields = super().as_dict()
            spans = credit.assistant_spans(fields["response_mask"])
            markers = fields["extra_fields"]["reward_extra_info"]["markers"]
            for (_, stop), val in zip(spans[:-1], markers, strict=True):
                fields["rm_scores"][stop - 1] = val
            return fields

    encoded = OutputProbe(**args).as_dict()["rm_scores"]
    assert torch.equal(encoded, batch[0])

    @register_adv_est("m1_probe_only")
    def passthrough(token_level_rewards, response_mask, **kwargs):
        return token_level_rewards * response_mask, token_level_rewards

    data.batch["token_level_rewards"] = encoded[None, :]
    received = compute_advantage(data, "m1_probe_only", config={}).batch["advantages"][0]
    assert torch.equal(received, encoded) and not received[mask[0] == 0].any()
    return {
        "worker_pid": os.getpid(),
        "python": sys.executable,
        "source": credit.__file__,
        "cuda_devices": torch.cuda.device_count(),
        "native_stream": default.tolist(),
        "batch_assembly": batch[0].tolist(),
        "external_output_fixture": received.tolist(),
        "scope": "CPU contract only, no live rollout or TransferQueue",
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        _node_ip_address="127.0.0.1",
        _temp_dir=str(root / ".runtime/r"),
        object_store_memory=128 * 1024**2,
        runtime_env={
            "env_vars": {
                "PYTHONPATH": str(root / "src"),
                "CUDA_VISIBLE_DEVICES": "",
                "SQLAGENT_TOKENIZER_PATH": os.environ["SQLAGENT_TOKENIZER_PATH"],
            },
            "py_executable": sys.executable,
        },
    )
    try:
        check = ray.remote(num_gpus=0)(check_worker)
        record = ray.get(check.remote(root), timeout=150)
        assert record["worker_pid"] != os.getpid()
        print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        ray.shutdown()
