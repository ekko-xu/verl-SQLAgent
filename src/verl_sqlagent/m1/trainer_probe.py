"""Observe native sync trainer boundaries via the public custom task runner argument."""

import json
import os
import time
from pathlib import Path

import ray
import transfer_queue as tq
from omegaconf import OmegaConf
from verl.trainer.ppo.v1 import AgentLoopManagerTQ
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.logging_utils import configure_verl_logging

from verl_sqlagent.m1.measure import segments, trace_key

OUT = Path(os.environ["SQLAGENT_AUDIT_DIR"])


class ObservedSync(PPOTrainerSync):
    def measure_rollout(self):
        handles = self.llm_server_manager.server_handles
        ray.get(
            [
                server.collective_rpc.remote(
                    "sqlagent_measure_adapter", timeout=60, args=(int(self.global_steps),)
                )
                for server in handles
            ],
            timeout=90,
        )

    def on_init_end(self):
        super().on_init_end()
        self.measure_rollout()

    def on_step_begin(self):
        self.wall_start = time.monotonic()
        (OUT / "step.txt").write_text(str(self.global_steps))
        return super().on_step_begin()

    def on_step_end(self):
        super().on_step_end()
        self.wall_after_sync = time.monotonic()
        self.measure_rollout()

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        fields = [
            "responses",
            "response_mask",
            "rollout_log_probs",
            "old_log_probs",
            "rm_scores",
            "extra_fields",
            "uid",
        ]
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
        )
        extra = list(data["extra_fields"])
        uid = list(data["uid"])
        rows = {k: list(data[k].unbind()) for k in fields[:5]}
        out = OUT / f"traces-{global_steps}.jsonl"
        with out.open("x") as f:
            for i, tag in enumerate(batch.tags):
                if tag.get("is_padding", False):
                    continue
                mask = rows["response_mask"][i].int().tolist()
                tokens = rows["responses"][i].long().tolist()
                old = rows["old_log_probs"][i].float().tolist()
                rollout = rows["rollout_log_probs"][i].float().tolist()
                if len(mask) != len(old) or len(old) != len(rollout):
                    raise ValueError("unaligned response/logprob arrays")
                spans = segments(
                    tokens, mask, lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False)
                )
                row = {
                    "step": global_steps,
                    "uid": str(uid[i]),
                    "key": trace_key(old, mask),
                    "ids": tokens,
                    "response_mask": mask,
                    "spans": spans,
                    "old_log_probs": old,
                    "rollout_log_probs": rollout,
                    "score": float(rows["rm_scores"][i].sum()),
                    "min_global_steps": int(tag["min_global_steps"]),
                    "max_global_steps": int(tag["max_global_steps"]),
                    "sql_trace": extra[i].get("sql_trace", []),
                }
                print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=f, flush=True)
        stats = {
            "step": global_steps,
            "wall_s": self.wall_after_sync - self.wall_start,
            "timing": {k: float(v) for k, v in timing_raw.items() if isinstance(v, (int, float))},
            "metrics": {
                k: float(v)
                for k, v in metrics.items()
                if any(
                    x in k
                    for x in (
                        "memory",
                        "grad_norm",
                        "lr",
                        "kl_loss",
                        "entropy",
                        "reward/mean",
                        "score/mean",
                    )
                )
                and isinstance(v, (int, float))
            },
        }
        (OUT / f"step-{global_steps}.json").write_text(json.dumps(stats, indent=2) + "\n")
        print("M1 STEP", json.dumps(stats), flush=True)


@ray.remote
class ObservedTaskRunner:
    def run(self, config):
        configure_verl_logging()
        config.transfer_queue.enable = True
        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        trainer = None
        ok = False
        try:
            trainer = ObservedSync(config=config)
            trainer.init()
            manager = AgentLoopManagerTQ.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            trainer.fit(manager)
            ok = True
        finally:
            try:
                logger = getattr(trainer, "logger", None)
                if logger is not None:
                    logger.finish(exit_code=0 if ok else 1)
            finally:
                tq.close()
