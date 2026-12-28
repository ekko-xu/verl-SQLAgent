"""Identical single-DEVICE training budgets. Vanilla GRPO stays registered upstream."""

import sys

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day0_config import PROBE_LOSS, compose_config, validate
from verl_sqlagent.rl.inputs import LOCAL

WORKER = "verl_sqlagent.rl.worker.AuditedAdapterWorker"


def build(out, contract, arm, *, fixture=None):
    from omegaconf import OmegaConf

    if arm not in {"2", "3"}:
        raise ValueError("unknown matched arm")
    d = contract["design"]
    n = d["prompts_per_step"]
    train = fixture if fixture else LOCAL / "train.parquet"
    val = fixture if fixture else LOCAL / "val-200.parquet"
    cfg = compose_config(out, train)
    filename = "arm2_grpo_zerosft.yaml" if arm == "2" else "arm3_mt_grpo_credit.yaml"
    staged = OmegaConf.load(rt.ROOT / "configs" / filename)
    overlay = {
        "data": {
            "val_files": [str(val)],
            "train_batch_size": n,
            "val_batch_size": 200,
            "shuffle": False,
            "validation_shuffle": False,
            "seed": d["seed"],
        },
        "actor_rollout_ref": {
            "actor": {
                "ppo_mini_batch_size": n,
                "ppo_micro_batch_size_per_gpu": 1,
                "data_loader_seed": d["seed"],
                "fsdp_config": {"seed": d["seed"], "full_determinism": True},
                "checkpoint": {
                    "save_contents": ["model"],
                    "load_contents": ["model"],
                    "save_lora_only": True,
                    "async_save": False,
                },
            },
            "rollout": {
                "max_num_seqs": 16,
                "max_num_batched_tokens": 5120,
                "seed": d["seed"],
                "val_kwargs": {
                    "n": 1,
                    "do_sample": False,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": -1,
                },
                "engine_kwargs": {"vllm": {"worker_extension_cls": WORKER}},
            },
        },
        "reward": {
            "custom_reward_function": {
                "path": str(rt.ROOT / "src/verl_sqlagent/rl/outcome.py"),
                "name": "compute_score",
            },
        },
        "trainer": {
            "total_training_steps": d["updates"],
            "total_epochs": 1,
            "save_freq": d["val_and_save_every"],
            "test_freq": d["val_and_save_every"],
            "val_before_train": False,
            "experiment_name": f"arm{arm}_{out.name}",
            "max_actor_ckpt_to_keep": 1,
            "default_local_dir": str(rt.TMP / "checkpoints" / f"arm{arm}-{out.name}"),
            "validation_data_dir": str(out / "validation"),
        },
        "ray_kwargs": {
            "ray_init": {
                "runtime_env": {
                    "env_vars": {
                        "PYTHONHASHSEED": "42",
                        "SQLAGENT_ARM": arm,
                        "VERL_DISABLE_FLASH_ATTN_CE": "1",
                    }
                }
            }
        },
    }
    cfg = OmegaConf.merge(cfg, staged, overlay)
    if arm == "3":
        from verl_sqlagent.rl.credit_config import with_transport

        cfg = with_transport(cfg)
    verify(cfg, contract, arm)
    validate(cfg)
    return cfg


def verify(cfg, contract, arm):
    d = contract["design"]
    ar = cfg.actor_rollout_ref
    alg = cfg.algorithm
    actor, model, roll = ar.actor, ar.model, ar.rollout
    checkpoint = actor.checkpoint
    manager = cfg.reward.reward_manager
    if arm == "3":
        from verl_sqlagent.rl.credit_config import LOOP, PLUGIN

        if not (
            (alg.gamma, alg.lam) == (0.9, 0.2)
            and manager.source == "importlib"
            and manager.name == "CreditManager"
            and manager.module.path == PLUGIN
            and roll.agent.agent_loop_config_path == str(LOOP)
        ):
            raise ValueError("credit plugins or coefficients changed")
    elif (
        manager.name != "naive"
        or manager.source != "register"
        or roll.agent.agent_loop_config_path is not None
    ):
        raise ValueError("Arm 2 must use upstream terminal-only GRPO")
    if not (
        rt.WORLD
        == cfg.trainer.n_gpus_per_node
        == cfg.trainer.nnodes
        == roll.tensor_model_parallel_size
        == 1
        and cfg.trainer.use_v1
        and cfg.trainer.v1.trainer_mode == "sync"
        and cfg.trainer.total_training_steps == d["updates"]
        and cfg.trainer.save_freq == cfg.trainer.test_freq == d["val_and_save_every"] == 20
        and cfg.trainer.resume_mode == "disable"
        and cfg.data.train_batch_size == actor.ppo_mini_batch_size == d["prompts_per_step"]
        and not cfg.data.shuffle
        and not cfg.data.validation_shuffle
        and cfg.data.seed == actor.data_loader_seed == actor.fsdp_config.seed == roll.seed == 42
        and actor.fsdp_config.full_determinism
        and model.path == str(rt.MODEL)
        and not model.use_remove_padding
        and model.override_config.attn_implementation == "sdpa"
        and model.target_modules == "all-linear"
        and (model.lora_rank, model.lora_alpha) == (32, 64)
        and list(checkpoint.save_contents) == ["model"]
        and checkpoint.save_lora_only
        and not checkpoint.async_save
        and roll.n == d["G"] == 8
        and (roll.temperature, roll.top_p) == (0.8, 0.95)
        and roll.val_kwargs.n == 1
        and not roll.val_kwargs.do_sample
        and roll.val_kwargs.temperature == 0
        and roll.calculate_log_probs
        and roll.logprobs_mode == "processed_logprobs"
        and roll.multi_turn.enable
        and roll.multi_turn.max_assistant_turns == 5
        and roll.multi_turn.max_parallel_calls == 1
        and not roll.enable_sleep_mode
        and not roll.free_cache_engine
        and roll.engine_kwargs.vllm.worker_extension_cls == WORKER
        and alg.adv_estimator == {"2": "grpo", "3": "mt_sql_credit"}[arm]
        and not alg.norm_adv_by_std_in_grpo
        and not alg.use_kl_in_reward
        and not alg.filter_groups.enable
        and not alg.rollout_correction.bypass_mode
        and actor.policy_loss.loss_mode == PROBE_LOSS
        and (actor.clip_ratio_low, actor.clip_ratio_high) == (0.2, 0.28)
        and actor.use_kl_loss
        and actor.kl_loss_coef == 0.005
        and actor.kl_loss_type == "low_var_kl"
        and actor.optim.lr == 2e-5
        and cfg.ray_kwargs.ray_init.runtime_env.py_executable == sys.executable
    ):
        raise ValueError("unsafe or unmatched training parameters")
