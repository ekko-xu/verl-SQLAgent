"""Construct the two authorized configurations and check both on hidden devices."""

import copy
import os

import pyarrow.parquet as pq

from verl_sqlagent.data.export_verl_parquet import write_records
from verl_sqlagent.data.frozen_copy import inventory, verify_parquet
from verl_sqlagent.eval.final_inputs import fingerprint
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day0_config import validate
from verl_sqlagent.m1.day1_data import PROCESSED
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.config import build
from verl_sqlagent.rl.inputs import LOCAL, PIN, key_of, ordered, verify_inputs
from verl_sqlagent.scaled.plan import (
    BOUND,
    KL,
    MAIN,
    PROOF,
    ROOT,
    SEED,
    STEPS,
    TRAIN_END,
    choose,
    contract_path,
    host_check,
    once,
    seal,
)


def schedule(base, train, digest, bs, arm):
    if bs not in STEPS or arm not in ("2", "3") or len(train) != 5834:
        raise ValueError("not a frozen training schedule")
    d = copy.deepcopy(base)
    d["design"].update(seed=SEED, prompts_per_step=bs, updates=STEPS[bs], kl_loss_coef=KL)
    d["files"]["train"].update(
        bound_sha256=digest,
        order=[key_of(r["extra_info"]) for r in train[: bs * STEPS[bs]]],
    )
    if len({key_of(r["extra_info"]) for r in train}) != 5834 or any(
        r["extra_info"]["split"] != "train" for r in train
    ):
        raise ValueError("duplicate ID or non-training split")
    d.update(arm=arm, campaign="scaled_v2", main_protocol=rt.sha(PIN), cutoff=TRAIN_END)
    return d


def inputs(base, arm):
    """Rebind the frozen export once. Never shuffle a previous shuffled training file."""
    manifest, exports = inventory(PROCESSED, rt.ROOT / "configs/tools_sqlite.yaml")
    original = verify_parquet(
        PROCESSED, manifest, "train", exports["files"]["train"], rebind_to=PROCESSED
    )
    train = ordered(original, SEED)
    if len(train) != 5834 or len({r["extra_info"]["db_id"] for r in train}) != 60:
        raise ValueError("bad training partition")
    val = verify_parquet(
        PROCESSED, manifest, "val-200", exports["files"]["val-200"], rebind_to=PROCESSED
    )
    if (
        len(val) != 200
        or pq.read_table(LOCAL / "val-200.parquet").to_pylist() != val
        or {r["extra_info"]["db_id"] for r in val} & {r["extra_info"]["db_id"] for r in train}
    ):
        raise ValueError("validation schedule or database boundaries changed")
    BOUND.mkdir(exist_ok=True)
    file = BOUND / "train.parquet"
    if file.resolve() != file:
        raise ValueError("unexpected path")
    if not file.exists():
        tmp = file.with_name("pending-train.parquet")
        write_records(train, tmp)
        tmp.chmod(0o400)
        tmp.replace(file)
    if pq.read_table(file).to_pylist() != train:
        raise ValueError("train rows do not match the seeded permutation")
    for bs in STEPS:
        once(contract_path(bs), schedule(base, train, rt.sha(file), bs, arm))


def load(bs):
    base = verify_inputs()
    contract = read(contract_path(bs))
    file = BOUND / "train.parquet"
    if file.is_symlink() or rt.sha(file) != contract["files"]["train"]["bound_sha256"]:
        raise ValueError("training input changed")
    data = pq.read_table(file).to_pylist()
    if schedule(base, data, rt.sha(file), bs, contract["arm"]) != contract:
        raise ValueError("changed schedule")
    return base, contract


def config(out, base, contract):
    """Start from the already verified M2/M3 config. Only change the named fields."""
    from omegaconf import OmegaConf

    arm = contract["arm"]
    size = contract["design"]["prompts_per_step"]
    if contract["design"]["updates"] != STEPS[size] or contract["design"]["seed"] != SEED:
        raise ValueError("unexpected design")
    cfg = build(out, base, arm)
    cfg.data.train_files = [str(BOUND / "train.parquet")]
    cfg.data.train_batch_size = size
    cfg.data.seed = SEED
    ar = cfg.actor_rollout_ref
    a = ar.actor
    a.ppo_mini_batch_size = size
    a.kl_loss_coef = KL
    a.fsdp_config.seed = a.data_loader_seed = ar.ref.fsdp_config.seed = ar.rollout.seed = SEED
    cfg.ray_kwargs.ray_init.runtime_env.env_vars.PYTHONHASHSEED = str(SEED)
    cfg.trainer.total_training_steps = STEPS[size]
    cfg.trainer.experiment_name = f"scaled_v2_bs{size}_{out.name}"
    cfg.trainer.default_local_dir = str(rt.TMP / "checkpoints" / f"scaled-v2-{out.name}")
    OmegaConf.resolve(cfg)
    validate(cfg)
    return cfg


def certify(cfg, bs, arm):
    """Review the resolved config on CPU and require the same digest at launch."""
    from omegaconf import OmegaConf
    from verl.utils.config import omega_conf_to_dataclass

    ar = cfg.actor_rollout_ref
    r, m, a = ar.rollout, ar.model, ar.actor
    trainer = cfg.trainer
    env = cfg.ray_kwargs.ray_init.runtime_env.env_vars
    ckpt = omega_conf_to_dataclass(a).checkpoint
    if not (
        trainer.n_gpus_per_node == trainer.nnodes == r.tensor_model_parallel_size == 1
        and trainer.use_v1
        and trainer.v1.trainer_mode == "sync"
        and trainer.resume_mode == "disable"
        and not trainer.val_before_train
        and trainer.total_training_steps == STEPS[bs]
        and trainer.test_freq == trainer.save_freq == 20
        and cfg.data.train_batch_size == a.ppo_mini_batch_size == bs
        and r.n == 8
        and list(cfg.data.train_files) == [str(BOUND / "train.parquet")]
        and list(cfg.data.val_files) == [str(LOCAL / "val-200.parquet")]
        and cfg.data.val_batch_size == 200
        and not cfg.data.shuffle
        and not cfg.data.validation_shuffle
        and not r.val_kwargs.do_sample
        and r.val_kwargs.n == 1
        and r.val_kwargs.temperature == 0
        and cfg.data.seed
        == r.seed
        == a.data_loader_seed
        == a.fsdp_config.seed
        == ar.ref.fsdp_config.seed
        == SEED
        and env.PYTHONHASHSEED == str(SEED)
        and env.SQLAGENT_ARM == arm
        and (r.gpu_memory_utilization, r.max_num_seqs, r.max_num_batched_tokens) == (0.30, 16, 5120)
        and (
            a.ppo_micro_batch_size_per_gpu,
            r.log_prob_micro_batch_size_per_gpu,
            ar.ref.log_prob_micro_batch_size_per_gpu,
        )
        == (1, 1, 1)
        and (m.lora_rank, m.lora_alpha) == (32, 64)
        and ckpt.save_lora_only
        and list(ckpt.save_contents) == ["model"]
        and not ckpt.async_save
        and m.path == str(rt.MODEL)
        and m.lora_adapter_path is None
        and m.lora.adapter_path is None
        and not m.use_remove_padding
        and m.override_config.attn_implementation == "sdpa"
        and not a.use_torch_compile
        and not r.enable_sleep_mode
        and a.use_kl_loss
        and a.kl_loss_type == "low_var_kl"
        and a.kl_loss_coef == KL
        and a.optim.lr == 2e-5
        and (a.clip_ratio_low, a.clip_ratio_high) == (0.20, 0.28)
        and cfg.algorithm.adv_estimator == {"2": "grpo", "3": "mt_sql_credit"}[arm]
        and not cfg.algorithm.norm_adv_by_std_in_grpo
    ):
        raise ValueError("scaled actor / sampler / budget mismatch")
    data = OmegaConf.to_container(cfg, resolve=True)
    # Hydra also copies the output label into the inactive trace logger.
    trace = data["actor_rollout_ref"]["rollout"]["trace"]
    if trace.pop("experiment_name") != data["trainer"]["experiment_name"]:
        raise ValueError("unexpected rollout logging destination")
    for key in ("experiment_name", "default_local_dir", "validation_data_dir"):
        del data["trainer"][key]
    del data["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["SQLAGENT_AUDIT_DIR"]
    return {
        "invariant_sha256": fingerprint(data),
        "algorithm": cfg.algorithm.adv_estimator,
        "batch": bs,
        "n": r.n,
        "trajectories_per_step": bs * r.n,
        "steps": STEPS[bs],
        "lr": a.optim.lr,
        "kl": a.kl_loss_coef,
        "gpu_memory_utilization": r.gpu_memory_utilization,
        "max_num_seqs": r.max_num_seqs,
        "max_num_batched_tokens": r.max_num_batched_tokens,
        "seed": r.seed,
        "protocol": rt.sha(contract_path(bs)),
    }


def compare_active_fields(before, after):
    """Pin the optimizer, sampler, tool, reward and model settings to the chosen arm."""
    from verl_sqlagent.rl.pair_checks import OUTPUTS, flattened

    old, new = dict(flattened(before)), dict(flattened(after))
    allowed = {
        "data.train_batch_size",
        "data.seed",
        "data.train_files",
        "actor_rollout_ref.actor.ppo_mini_batch_size",
        "actor_rollout_ref.actor.kl_loss_coef",
        "actor_rollout_ref.actor.data_loader_seed",
        "actor_rollout_ref.actor.fsdp_config.seed",
        "actor_rollout_ref.ref.fsdp_config.seed",
        "actor_rollout_ref.rollout.seed",
        "critic.ppo_mini_batch_size",
        "trainer.total_training_steps",
        "ray_kwargs.ray_init.runtime_env.env_vars.PYTHONHASHSEED",
    }
    if old.keys() != new.keys():
        raise ValueError("resolved configuration fields changed")
    differences = {k for k in old if old[k] != new[k] or type(old[k]) is not type(new[k])}
    unexpected = differences - OUTPUTS - allowed
    if unexpected:
        raise ValueError("unexpected setting changes: " + ", ".join(sorted(unexpected)))
    return {
        "different": sorted(differences - OUTPUTS),
        "unchanged_fields": len(old.keys() - OUTPUTS - differences),
    }


def preflight():
    from verl_sqlagent.eval.final_report import confirm
    from verl_sqlagent.m1.native_loop import prepare_hidden_fixture

    host_check()
    rt.check_space(400_000_000)
    source = seal()
    if confirm(MAIN) != source["files"]["artifacts/final/statistics.json"]:
        raise RuntimeError("M5 numbers changed")
    main = read(MAIN / "statistics.json")
    decision = choose(main)
    print("ALGORITHM FROM SEALED M4", decision, flush=True)
    arm = decision["algorithm_arm"]
    ROOT.mkdir(exist_ok=True)
    inputs(verify_inputs(), arm)
    os.environ.update(rt.environment())
    os.environ.update(SQLAGENT_ARM=arm, SQLAGENT_AUDIT_DIR=str(ROOT))
    prepare_hidden_fixture()
    import torch
    import yaml
    from omegaconf import OmegaConf

    from verl_sqlagent.eval.blocks import verified_file
    from verl_sqlagent.rl.worker import AuditedAdapterWorker
    from verl_sqlagent.scaled.runner import ScaledRunner

    if arm == "3":
        from verl_sqlagent.rl.credit_config import register_estimator

        register_estimator()
    if not (ScaledRunner and AuditedAdapterWorker):
        raise RuntimeError("missing training classes")
    ref = main["m3"]["arms"][arm]
    raw = next(item for item in ref["evidence"] if item["file"] == ref["root"] + "/config.yaml")
    previous = yaml.safe_load(verified_file(raw).read_text())
    receipt = {
        "source_settings": raw,
        "comparison": {},
        "m5": source,
        "decision": decision,
        "commit": rt.git(),
        "cpu_only": True,
        "config": {},
    }
    for bs in STEPS:
        base, c = load(bs)
        cfg = config(ROOT / f"check-bs{bs}", base, c)
        receipt["comparison"][str(bs)] = compare_active_fields(
            previous, yaml.safe_load(OmegaConf.to_yaml(cfg, resolve=True))
        )
        record = certify(cfg, bs, arm)
        receipt["config"][str(bs)] = record
        print("VERIFIED CPU", record, flush=True)
    if torch.cuda.is_initialized() or torch.cuda.device_count():
        raise RuntimeError("expected no accelerator")
    once(PROOF, receipt)
    print("READY", rt.sha(PROOF), flush=True)
