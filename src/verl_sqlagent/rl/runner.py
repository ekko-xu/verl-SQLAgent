"""Observe native sync trainer boundaries via run_ppo(task_runner_class=...)."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ray
import transfer_queue as tq
from omegaconf import OmegaConf
from verl.trainer.ppo.v1 import AgentLoopManagerTQ
from verl.utils.logging_utils import configure_verl_logging

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import MODEL, single
from verl_sqlagent.m1.trainer_probe import OUT, ObservedSync
from verl_sqlagent.persist import snapshot
from verl_sqlagent.rl.adapters import export
from verl_sqlagent.rl.inputs import PIN
from verl_sqlagent.rl.metrics import summarize_step, update_selection


class TrackingSync(ObservedSync):
    def on_init_end(self):
        self.arm = os.environ["SQLAGENT_ARM"]
        self.contract = read(PIN)
        self.publisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="publish")
        self.pending = []
        super().on_init_end()
        initial = read(OUT / "rollout-0-0.json")
        paired = read(OUT / "start.json").get("paired_arm")
        if paired:
            reference = read(Path(paired) / "rollout-0-0.json")
            for field in ("a_sha256", "b_sha256", "lora_rank", "b_bytes", "a_bytes"):
                if reference[field] != initial[field]:
                    raise RuntimeError(f"paired arms differ at initialization in {field}")
        print("POLICY INIT", json.dumps(initial), flush=True)

    def publish(self, suffix):
        label = f"arm{self.arm}_step{self.global_steps:03d}_{suffix}"
        self.pending.append(self.publisher.submit(snapshot, label))

    def finish_backups(self):
        if hasattr(self, "publisher"):
            self.publisher.shutdown(wait=True)
            for job in self.pending:
                job.result()

    def on_step_begin(self):
        if time.time() >= single.TRAIN_END - 300:
            raise TimeoutError("reached training cutoff")
        for job in self.pending:
            if job.done():
                job.result()
        path = OUT / "actor-0.jsonl"
        self.grad_offset = path.stat().st_size if path.exists() else 0
        print(f"BEGIN arm{self.arm} step={self.global_steps}", flush=True)
        return super().on_step_begin()

    def on_step_end(self):
        super().on_step_end()
        if self.global_steps % 20 == 0:
            step = self.global_steps
            path = Path(self.config.trainer.default_local_dir) / f"global_step_{step}" / "actor"
            record = export(path, OUT / "adapters" / f"step_{step:03d}", base=MODEL)
            print("LIGHT ADAPTER", json.dumps(record), flush=True)
            self.publish("adapter")

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["extra_fields", "rm_scores", "advantages"],
        )
        extra = list(data["extra_fields"])
        scores = list(data["rm_scores"].unbind())
        advantages = list(data["advantages"].unbind())
        fields = [
            {
                "result": extra[i]["reward_extra_info"],
                "rewards": scores[i].float().tolist(),
                "advantages": advantages[i].float().tolist(),
            }
            for i, t in enumerate(batch.tags)
            if not t.get("is_padding", False)
        ]
        current = summarize_step(
            OUT, global_steps, self.contract, fields, self.grad_offset, self.arm
        )
        if global_steps % 20 == 0:
            for f in self._dump_futures:
                f.result(timeout=120)
            actual = metrics["val-aux/bird_sql/ex/mean@1"]
            current["validation"] = update_selection(
                OUT, self.arm, global_steps, self.contract, actual
            )
        current["completed_at"] = time.time()
        save(OUT / f"audit-{global_steps}.json", current)
        with (OUT / "training.jsonl").open("a") as stream:
            print(json.dumps(current, allow_nan=False), file=stream, flush=True)
            os.fsync(stream.fileno())
        print("TRAIN AUDIT", json.dumps(current), flush=True)
        if global_steps % 20 == 0:
            self.publish("validated")


@ray.remote
class TrainingRunner:
    def run(self, config):
        configure_verl_logging()
        if config.algorithm.adv_estimator == "mt_sql_credit":
            from verl_sqlagent.rl.credit_config import register_estimator

            register_estimator()
            print("Registered mt_sql_credit in the Ray training process", flush=True)
        config.transfer_queue.enable = True
        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        trainer = None
        ok = False
        try:
            trainer = TrackingSync(config=config)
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
                if trainer is not None:
                    trainer.finish_backups()
                logger = getattr(trainer, "logger", None)
                if logger is not None:
                    logger.finish(exit_code=0 if ok else 1)
            finally:
                tq.close()
