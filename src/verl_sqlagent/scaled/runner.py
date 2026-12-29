"""Keep the full native veRL path and stop only at a completed update boundary."""

import json
import time

import ray
import transfer_queue as tq
from omegaconf import OmegaConf
from verl.trainer.ppo.v1 import AgentLoopManagerTQ
from verl.utils.logging_utils import configure_verl_logging

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import sha
from verl_sqlagent.m1.trainer_probe import OUT
from verl_sqlagent.persist import snapshot
from verl_sqlagent.rl.runner import TrackingSync
from verl_sqlagent.scaled.plan import TRAIN_END, another_step, contract_path


class ScaledSync(TrackingSync):
    def on_init_end(self):
        super().on_init_end()
        bs = self.config.data.train_batch_size
        path = contract_path(bs)
        self.contract = read(path)
        if (
            self.contract["arm"] != self.arm
            or sha(path) != read(OUT / "start.json")["protocol_sha256"]
        ):
            raise ValueError("unexpected schedule inside Ray")
        self.times = []

    def publish(self, suffix):
        label = f"scaled_v2_step{self.global_steps:03d}_{suffix}"
        self.pending.append(self.publisher.submit(snapshot, label))

    def on_step_begin(self):
        if time.time() >= TRAIN_END - 60:
            raise TimeoutError("Scaled-v2 training window closed")
        return super().on_step_begin()

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        item = read(OUT / f"audit-{global_steps}.json")
        self.times.append(item)
        if item["delta"] >= 0.05:
            print("REVIEW: logprob discrepancy", item["delta"], flush=True)
        estimate = another_step(self.times, time.time())
        save(OUT / f"budget-{global_steps}.json", estimate)
        print("SCALED BUDGET", json.dumps(estimate), flush=True)
        if not estimate["continue"] and global_steps < self.total_training_steps:
            # The native fit loop checks this limit after clearing TQ and logging.
            # The last accepted adapter is always on the original 20-step grid.
            self.total_training_steps = global_steps
            print("Graceful stop after completed update", global_steps, flush=True)


@ray.remote
class ScaledRunner:
    def run(self, config):
        configure_verl_logging()
        if config.algorithm.adv_estimator == "mt_sql_credit":
            from verl_sqlagent.rl.credit_config import register_estimator

            register_estimator()
        config.transfer_queue.enable = True
        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        trainer = None
        ok = False
        try:
            trainer = ScaledSync(config=config)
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
