"""Resolve the clean veRL configuration. Fix the run to two synthetic steps."""

import importlib.util
import sys
from pathlib import Path

from verl_sqlagent.m1.runtime import SINGLE, MODEL, ROOT, TMP, WORLD, environment

PROBE_LOSS = "m1_observe_vanilla"
EXTENSION = "verl_sqlagent.m1.rollout_probe.ObservedWorker"


def compose_config(run, file):
    import hydra
    from omegaconf import OmegaConf

    directory = Path(importlib.util.find_spec("verl").origin).parent / "trainer/config"
    with hydra.initialize_config_dir(config_dir=str(directory), version_base=None):
        config = hydra.compose("ppo_trainer")
    OmegaConf.set_struct(config, False)
    config = OmegaConf.merge(config, OmegaConf.load(ROOT / "configs/verl_grpo_2x4090.yaml"))
    env = {
        **environment(),
        "SQLAGENT_AUDIT_DIR": str(run),
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
    }
    cfg = {
        "data": {
            "train_files": [str(file)],
            "val_files": [str(file)],
            "train_batch_size": 4,
            "dataloader_num_workers": 0,
            "filter_overlong_prompts": False,
            "shuffle": False,
            "need_tools_kwargs": True,
            "truncation": "error",
        },
        "actor_rollout_ref": {
            "model": {
                "path": str(MODEL),
                "external_lib": "verl_sqlagent.m1.loss_probe",
                "use_remove_padding": False,
                "enable_gradient_checkpointing": True,
            },
            "actor": {
                "ppo_mini_batch_size": 4,
                "ppo_micro_batch_size_per_gpu": 1,
                "use_torch_compile": False,
                "policy_loss": {"loss_mode": PROBE_LOSS},
                "fsdp_config": {
                    "optimizer_offload": True,
                    "param_offload": True,
                    "use_torch_compile": False,
                    "model_dtype": "bf16",
                },
            },
            "ref": {
                "fsdp_config": {
                    "param_offload": True,
                    "use_torch_compile": False,
                    "model_dtype": "bf16",
                }
            },
            "rollout": {
                "tensor_model_parallel_size": WORLD,
                "enforce_eager": True,
                "gpu_memory_utilization": 0.40,
                "max_num_seqs": 16,
                "max_num_batched_tokens": 5120,
                "max_model_len": 5120,
                "calculate_log_probs": True,
                "logprobs_mode": "processed_logprobs",
                "engine_kwargs": {"vllm": {"worker_extension_cls": EXTENSION}},
                "agent": {"num_workers": 2},
                "multi_turn": {
                    "tool_config_path": str(ROOT / "configs/tools_sqlite.yaml"),
                    "max_tool_response_length": 900,
                    "format": "hermes",
                },
            },
        },
        "reward": {
            "num_workers": 2,
            "custom_reward_function": {
                "path": str(ROOT / "src/verl_sqlagent/rewards/verl_reward.py"),
                "name": "compute_score",
            },
        },
        "trainer": {
            "use_v1": True,
            "v1": {"trainer_mode": "sync"},
            "total_epochs": 1,
            "total_training_steps": 2,
            "save_freq": -1,
            "test_freq": -1,
            "val_before_train": False,
            "resume_mode": "disable",
            "logger": ["console"],
            "nnodes": 1,
            "n_gpus_per_node": WORLD,
            "project_name": "verl-SQLAgent",
            "experiment_name": "synthetic_day0",
            "default_local_dir": str(run / "checkpoints"),
            "default_hdfs_dir": None,
            "device": "cuda",
        },
        "transfer_queue": {
            "enable": True,
            "backend": {"SimpleStorage": {"total_storage_size": 2048, "num_data_storage_units": 2}},
        },
        "ray_kwargs": {
            "ray_init": {
                "address": "local",
                "num_cpus": 6 if SINGLE else 16,
                "num_gpus": WORLD,
                "include_dashboard": False,
                "object_store_memory": 1_073_741_824,
                "_temp_dir": str(TMP / "r"),
                "runtime_env": {"py_executable": sys.executable, "env_vars": env},
            }
        },
    }
    if SINGLE:
        # The torch build chooses flash automatically unless explicitly disabled.
        # The same loss observer is imported on every model process.
        cfg["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["worker_extension_cls"] = (
            "verl_sqlagent.m1.rollout_probe.DenseObservedWorker"
        )
        # vLLM 0.21 sleep mode imports the unavailable NVIDIA CuMem allocator on DEVICE.
        cfg["actor_rollout_ref"]["rollout"].update(
            enable_sleep_mode=False, free_cache_engine=False, gpu_memory_utilization=0.30
        )
        cfg["actor_rollout_ref"]["rollout"]["max_num_seqs"] = 8
        cfg["actor_rollout_ref"]["rollout"]["agent"]["num_workers"] = 1
        cfg["reward"]["num_workers"] = 1
    config = OmegaConf.merge(config, cfg)
    if config.algorithm.rollout_correction and config.algorithm.rollout_correction.get(
        "bypass_mode"
    ):
        raise ValueError("independent train log probabilities required")
    return config


def validate(config):
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )
