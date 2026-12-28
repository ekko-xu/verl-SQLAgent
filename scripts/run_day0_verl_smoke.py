"""Day-0 only. Check the native CPU contract or run exactly two synthetic steps."""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.m1 import native_loop, runtime  # noqa: E402
from verl_sqlagent.m1.day0_config import compose_config, validate  # noqa: E402
from verl_sqlagent.m1.fixture import synthetic_data  # noqa: E402


def setup(out):
    from omegaconf import OmegaConf

    file = synthetic_data(out)
    config = compose_config(out, file)
    validate(config)
    OmegaConf.save(config, out / "config.yaml", resolve=True)
    return config, file


def check_cpu():
    os.environ.update(runtime.environment())
    native_loop.prepare_hidden_fixture()
    with tempfile.TemporaryDirectory(dir=runtime.TMP) as tmp:
        from omegaconf import OmegaConf

        from verl_sqlagent.m1.native_loop import cpu_fixture

        out = Path(tmp)
        os.environ["SQLAGENT_AUDIT_DIR"] = str(out)
        config, file = setup(out)
        OmegaConf.resolve(config)
        asyncio.run(cpu_fixture(config, file))


def run():
    manifest = runtime.ROOT / "data/processed/splits_manifest.json"
    exports = json.loads((manifest.parent / "exports.json").read_text())
    if runtime.sha(manifest) != exports["manifest"]:
        raise RuntimeError("run after the data freeze and export")
    with runtime.m1_devices("day0", extra={"manifest": exports["manifest"]}) as out:
        import ray
        import torch
        from verl.trainer.main_ppo import run_ppo

        from verl_sqlagent.m1.trainer_probe import ObservedTaskRunner

        if torch.cuda.device_count() != runtime.WORLD:
            raise RuntimeError("visible device count disagrees with M1 profile")
        config, _ = setup(out)
        try:
            run_ppo(config, task_runner_class=ObservedTaskRunner)
        finally:
            ray.shutdown()
    from verl_sqlagent.m1.day0_report import summarize

    summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-cpu", action="store_true")
    mode.add_argument("--run-two-steps", action="store_true")
    mode.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    runtime.check_space()
    if args.check_cpu:
        check_cpu()
    elif args.run_two_steps:
        run()
    else:
        from verl_sqlagent.m1.day0_report import summarize

        summarize(args.summarize)
