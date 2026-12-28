"""Run one guarded RL arm on the assigned single accelerator. Native sync veRL, no test scoring."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.fixture import synthetic_data
from verl_sqlagent.m1.native_loop import cpu_fixture, prepare_hidden_fixture
from verl_sqlagent.rl.config import build
from verl_sqlagent.rl.inputs import PIN, verify_inputs
from verl_sqlagent.rl.verify import baseline_receipt, summarize


def check_configuration(reference, cfg):
    import yaml
    from omegaconf import OmegaConf

    from verl_sqlagent.rl.pair_checks import compare_configs

    before = yaml.safe_load((reference / "config.yaml").read_text())
    after = yaml.safe_load(OmegaConf.to_yaml(cfg, resolve=True))
    proof = compare_configs(before, after)
    print("SHARED SETTINGS", json.dumps(proof), flush=True)
    return proof


def cpu(arm, paired=None):
    contract = verify_inputs()
    os.environ.update(rt.environment())
    prepare_hidden_fixture()
    from omegaconf import OmegaConf
    from verl.utils.config import omega_conf_to_dataclass

    with tempfile.TemporaryDirectory(dir=rt.TMP) as tmp:
        out = Path(tmp)
        os.environ.update(SQLAGENT_AUDIT_DIR=tmp, SQLAGENT_ARM=arm)
        from verl_sqlagent.rl.runner import TrainingRunner
        from verl_sqlagent.rl.worker import AuditedAdapterWorker

        assert TrainingRunner and AuditedAdapterWorker
        file = synthetic_data(out)
        cfg = build(out, contract, arm, fixture=file)
        OmegaConf.resolve(cfg)
        actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
        if not actor.checkpoint.save_lora_only or list(actor.checkpoint.save_contents) != ["model"]:
            raise RuntimeError("optimizer state must not be saved")
        if arm == "3":
            from transformers import AutoTokenizer
            from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
            from verl.trainer.ppo.reward import load_reward_manager

            from verl_sqlagent.m1.gates import read
            from verl_sqlagent.rl.credit_config import register_estimator
            from verl_sqlagent.rl.credit_plugin import CreditLoop, CreditManager

            register_estimator()
            tk = AutoTokenizer.from_pretrained(rt.MODEL, local_files_only=True)
            manager = load_reward_manager(cfg, tk)
            assert isinstance(manager, CreditManager) and issubclass(CreditLoop, ToolAgentLoop)
            receipt = read(rt.ROOT / "artifacts/m2/queue_cpu.json")
            if receipt["gpu"] or len(receipt["cases"]) != 9:
                raise ValueError("incomplete CPU queue check")
            real = build(out, contract, arm)
            check_configuration(paired, real)
            print("CPU PASS: streaming credit queue and matched settings", flush=True)
            return
        asyncio.run(cpu_fixture(cfg, file))
    print("CPU PASS: training configuration and native synthetic loop", arm, flush=True)


def run(arm, baseline, paired=None):
    base = baseline_receipt(baseline)
    contract = verify_inputs()
    extra = {"arm": arm, "baseline": base, "protocol_sha256": rt.sha(PIN)}
    if arm == "3":
        from verl_sqlagent.rl.pair_checks import inputs

        extra.update(inputs(paired, base))
    os.environ["SQLAGENT_ARM"] = arm
    with rt.project_devices(f"arm{arm}", extra=extra) as out:
        import ray
        import torch
        from omegaconf import OmegaConf
        from verl.trainer.main_ppo import run_ppo

        from verl_sqlagent.rl.runner import TrainingRunner

        if torch.cuda.device_count() != 1 or not torch.version.hip:
            raise RuntimeError("one DEVICE required")
        cfg = build(out, contract, arm)
        if arm == "3":
            from verl_sqlagent.eval.panels import save
            from verl_sqlagent.rl.credit_config import register_estimator

            register_estimator()
            save(out / "paired_settings.json", check_configuration(paired, cfg))
        OmegaConf.save(cfg, out / "config.yaml", resolve=True)
        try:
            run_ppo(cfg, task_runner_class=TrainingRunner)
        finally:
            ray.shutdown()
    print("TRAIN COMPLETE", out, json.dumps(summarize(out)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["2", "3"], default="2")
    p.add_argument("--paired-arm", type=lambda s: Path(s).resolve(strict=True))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-cpu", action="store_true")
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--summarize", type=Path)
    args = p.parse_args()
    rt.check_space()
    if not args.summarize and (args.arm == "3") != (args.paired_arm is not None):
        p.error("Arm 3 requires --paired-arm with the completed Arm 2 directory")
    if args.check_cpu:
        cpu(args.arm, args.paired_arm)
    elif args.summarize:
        print(json.dumps(summarize(args.summarize)))
    else:
        run(args.arm, args.baseline, args.paired_arm)
