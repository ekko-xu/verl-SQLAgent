"""Scaled-v2, initialized from the frozen base after the independent M5 seal."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.scaled.config import certify, config, load, preflight
from verl_sqlagent.scaled.plan import (
    PROOF,
    ROOT,
    SEED,
    TRAIN,
    TRAIN_END,
    contract_path,
    device,
    once,
    oom_at_first_step,
)

FAIL = ROOT / "first_step_oom.json"


def validate_attempt(bs):
    previous = sorted(TRAIN.glob("*/start.json"))
    if bs == 8:
        if previous:
            raise RuntimeError("existing Scaled-v2 training attempt")
        return
    if bs != 4 or len(previous) != 1:
        raise RuntimeError("only one fallback allowed")
    failure = read(FAIL)
    root = previous[0].parent
    if (
        not oom_at_first_step(
            (root / "exception.txt").read_text(),
            int((root / "step.txt").read_text()),
            (root / "audit-1.json").exists(),
        )
        or failure["exception"] != rt.sha(root / "exception.txt")
        or read(root / "hardware.json")["completed"]
        or read(previous[0])["batch_size"] != 8
    ):
        raise RuntimeError("no first-step OOM receipt for fallback")


def attempt(bs):
    validate_attempt(bs)
    proof = read(PROOF)
    arm = proof["decision"]["algorithm_arm"]
    base, c = load(bs)
    if not (
        c["arm"] == arm
        and proof["cpu_only"]
        and rt.git() == proof["commit"]
        and proof["config"][str(bs)]["protocol"] == rt.sha(contract_path(bs))
        and os.environ.get("PYTHONHASHSEED") == str(SEED)
    ):
        raise RuntimeError("CPU check missing or design changed")
    details = {
        "arm": arm,
        "protocol_sha256": rt.sha(contract_path(bs)),
        "batch_size": bs,
        "seed": SEED,
        "cutoff": TRAIN_END,
        "fallback": rt.sha(FAIL) if bs == 4 else None,
    }
    os.environ["SQLAGENT_ARM"] = arm
    output = None
    try:
        with device("arm" + arm, details) as output:
            import ray
            import torch
            from omegaconf import OmegaConf
            from verl.trainer.main_ppo import run_ppo

            from verl_sqlagent.scaled.runner import ScaledRunner

            if torch.cuda.device_count() != 1 or not torch.version.hip:
                raise RuntimeError("expected the assigned SINGLE")
            if arm == "3":
                from verl_sqlagent.rl.credit_config import register_estimator

                register_estimator()
            cfg = config(output, base, c)
            actual = certify(cfg, bs, arm)
            if actual != proof["config"][str(bs)]:
                raise RuntimeError(f"CPU and launch config mismatch: {actual}")
            OmegaConf.save(cfg, output / "config.yaml", resolve=True)
            try:
                run_ppo(cfg, task_runner_class=ScaledRunner)
            finally:
                ray.shutdown()
    except Exception:
        if output is None:
            raise
        error = traceback.format_exc()
        path = output / "exception.txt"
        path.write_text(error)
        progress = output / "step.txt"
        if (
            bs == 8
            and progress.exists()
            and oom_at_first_step(
                error, int(progress.read_text()), (output / "audit-1.json").exists()
            )
        ):
            once(FAIL, {"batch": 8, "step": 1, "run": output.name, "exception": rt.sha(path)})
            print("First-step memory error. Retrying bs=4 from the unchanged base.", flush=True)
            return 73
        raise
    print("SCALED TRAINING FINISHED", output, flush=True)
    return 0


def run():
    env = {**os.environ, "PYTHONHASHSEED": str(SEED)}
    for bs in (8, 4):
        if time.time() >= TRAIN_END - 300:
            raise TimeoutError("training window closed")
        rc = subprocess.run(
            [sys.executable, "-u", __file__, "--attempt", str(bs)], env=env
        ).returncode
        if rc == 73 and bs == 8 and FAIL.exists():
            time.sleep(12)
            continue
        if rc != 0:
            raise SystemExit(rc)
        return
    raise RuntimeError("training did not finish")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-cpu", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--attempt", type=int, choices=(8, 4), help=argparse.SUPPRESS)
    mode.add_argument("--summarize", type=lambda s: Path(s).resolve(strict=True))
    args = p.parse_args()
    if args.check_cpu:
        preflight()
    elif args.run:
        run()
    elif args.attempt:
        raise SystemExit(attempt(args.attempt))
    else:
        from verl_sqlagent.scaled.results import summarize

        print(json.dumps(summarize(args.summarize)), flush=True)


if __name__ == "__main__":
    main()
