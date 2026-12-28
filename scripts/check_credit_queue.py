"""Exercise the installed streaming veRL queue with synthetic replies and hidden devices."""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day0_config import compose_config
from verl_sqlagent.m1.fixture import synthetic_data
from verl_sqlagent.m1.native_loop import prepare_hidden_fixture
from verl_sqlagent.rewards.ex_grader import encode_rows, result_hash
from verl_sqlagent.rl.credit_config import LOOP, with_transport


def tool(sql):
    return (
        "<tool_call>\n"
        + json.dumps({"name": "execute_sql", "arguments": {"sql": sql}})
        + "\n</tool_call>"
    )


GOOD = "<solution>SELECT 1;</solution>"
BAD = "<solution>SELECT 2;</solution>"
SCENARIOS = [
    ([tool("SELECT 1"), tool("SELECT 1"), GOOD], [0.03, -0.05, 1.0]),
    ([tool("SELECT 1 WHERE 0"), tool("SELECT 2"), BAD], [0.0, 0.05, 0.0]),
    ([tool("SELECT missing_column"), tool("SELECT 2"), GOOD], [0.0, 0.05, 1.0]),
    ([tool("SELECT missing_column"), BAD], [-0.05, 0.0]),
    ([tool(""), GOOD], [-0.01, 1.0]),
    (["I cannot answer."], [-0.2]),
    ([GOOD], [1.0]),
    ([tool(f"SELECT {i}") for i in range(5)], [0.03, 0.03, 0.03, 0.03, -0.2]),
    ([tool("SELECT 1"), tool("SELECT 1"), GOOD], [0.0, 0.0, 1.0]),
]


class FixedClient:
    def __init__(self, tokenizer):
        self.rows = [
            [tokenizer.encode(t + "<|im_end|>", add_special_tokens=False) for t in replies]
            for replies, _ in SCENARIOS
        ]
        self.offset = Counter()

    async def generate(self, sampling_params, **kwargs):
        from verl.workers.rollout.replica import TokenOutput

        seed = sampling_params["seed"]
        token_ids = self.rows[seed][self.offset[seed]]
        self.offset[seed] += 1
        return TokenOutput(
            token_ids=token_ids,
            stop_reason="completed",
            extra_fields={"min_global_steps": 0, "max_global_steps": 0},
        )


def probe(out):
    import pyarrow.parquet as pq
    import ray
    import torch
    import transfer_queue as tq
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    from verl_sqlagent.algo.mt_sql_credit import assistant_spans

    if (
        torch.cuda.device_count()
        or torch.cuda.is_initialized()
        or ray.cluster_resources().get("GPU", 0)
    ):
        raise RuntimeError("no device allowed in an offline check")
    file = synthetic_data(out)
    cfg = compose_config(out, file)
    cfg = with_transport(
        OmegaConf.merge(cfg, OmegaConf.load(rt.ROOT / "configs/arm3_mt_grpo_credit.yaml"))
    )
    cfg.reward.custom_reward_function.path = str(rt.ROOT / "src/verl_sqlagent/rl/outcome.py")
    cfg.reward.num_workers = 1
    cfg.algorithm.rollout_correction = None
    cfg.actor_rollout_ref.rollout.calculate_log_probs = False
    cfg.ray_kwargs.ray_init.num_gpus = 0
    cfg.transfer_queue.enable = True
    OmegaConf.resolve(cfg)
    row = pq.read_table(file).to_pylist()[0]
    row["reward_model"]["ground_truth"] = json.dumps(
        {"gold_rows": encode_rows([(1,)]), "gold_hash": result_hash([(1,)])}
    )
    tk = AutoTokenizer.from_pretrained(rt.MODEL, local_files_only=True)
    tq.init(cfg.transfer_queue)
    try:
        manager = RewardLoopManager(cfg)
        worker = AgentLoopWorkerTQ.options(num_gpus=0).remote(
            config=cfg,
            llm_client=FixedClient(tk),
            reward_loop_worker_handles=manager.reward_loop_worker_handles,
        )
        keys = []
        for i in range(len(SCENARIOS)):
            valid = i == 8
            split = "val" if valid else "train"
            kwargs = dict(
                agent_name=row["agent_name"],
                uid="mini",
                session_id=i,
                global_steps=0,
                raw_prompt=row["prompt"],
                reward_model=row["reward_model"],
                data_source=row["data_source"],
                extra_info={**row["extra_info"], "split": split},
                tools_kwargs=row["extra_info"]["tools_kwargs"],
            )
            meta = {"step": 0, "sample_index": 0, "rollout_n": i, "validate": valid}
            ray.get(
                worker._run_agent_loop.remote({"seed": i}, meta, trace=False, **kwargs), timeout=240
            )
            keys.append(f"mini_{i}_0")
            print("STORED", split, keys[-1], flush=True)
        batch = tq.KVBatchMeta(keys=keys[:-1], partition_id="train", tags=[{} for _ in keys[:-1]])
        PPOTrainerSync._compute_advantage(SimpleNamespace(config=cfg), batch, {})
        result = []
        for split, ids in (("train", keys[:-1]), ("val", keys[-1:])):
            fields = ["rm_scores", "response_mask", "extra_fields"] + (
                ["advantages"] if split == "train" else []
            )
            data = tq.kv_batch_get(keys=ids, partition_id=split, select_fields=fields)
            for i, _key in enumerate(ids):
                reward = data["rm_scores"].unbind()[i]
                mask = data["response_mask"].unbind()[i]
                info = data["extra_fields"][i]["reward_extra_info"]
                spans = assistant_spans(mask)
                expected = SCENARIOS[len(result)][1]
                observed = reward[[b - 1 for a, b in spans]]
                torch.testing.assert_close(observed, torch.tensor(expected), atol=1e-7, rtol=0)
                assert not reward[mask == 0].count_nonzero() and info["score"] == expected[-1]
                assert info["ex"] == (expected[-1] == 1.0) and (split == "train") == (
                    "exploration_codes" in info
                )
                item = {
                    "case": len(result),
                    "split": split,
                    "rewards": observed.tolist(),
                    "ex": info["ex"],
                    "masked_tokens": int((mask == 0).sum()),
                }
                if split == "train":
                    adv = data["advantages"].unbind()[i]
                    assert torch.isfinite(adv).all() and not adv[mask == 0].count_nonzero()
                    if i == 4:
                        assert not adv[: spans[0][1]].count_nonzero() and adv[-1] > 0
                    item["advantages"] = adv[[a for a, b in spans]].tolist()
                result.append(item)
        if len(result) != 9 or torch.cuda.is_initialized():
            raise RuntimeError("incomplete CPU proof")
        return {
            "commit": rt.git(),
            "loop_config": rt.sha(LOOP),
            "kind": "synthetic_cpu",
            "gpu": int(ray.cluster_resources().get("GPU", 0)),
            "cases": result,
        }
    finally:
        tq.close()


def run():
    rt.check_space(300_000_000)
    os.environ.update(rt.environment())
    prepare_hidden_fixture()
    import ray

    with tempfile.TemporaryDirectory(dir=rt.TMP) as tmp:
        env = {
            **rt.environment(),
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "VLLM_PLUGINS": "",
            "TRANSFER_QUEUE_ENABLE": "1",
            "SQLAGENT_AUDIT_DIR": tmp,
        }
        ray.init(
            address="local",
            num_cpus=6,
            num_gpus=0,
            include_dashboard=False,
            _node_ip_address="127.0.0.1",
            _temp_dir=str(Path(sys.prefix).parent / ".runtime/r"),
            object_store_memory=256 * 1024**2,
            runtime_env={
                "env_vars": env,
                "py_executable": sys.executable,
                "worker_process_setup_hook": prepare_hidden_fixture,
            },
        )
        try:
            return probe(Path(tmp))
        finally:
            ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    receipt = run()
    if args.out:
        save(args.out, receipt)
    print("CPU QUEUE PASS", json.dumps(receipt, allow_nan=False), flush=True)
