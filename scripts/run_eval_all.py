"""Headless frozen evaluation. Keep test results out of the trainer."""

import argparse
import asyncio
from pathlib import Path

from verl_sqlagent.eval.frozen_run import check_cpu, launch
from verl_sqlagent.eval.panels import PANELS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-cpu", action="store_true")
    modes.add_argument("--baseline", action="store_true")
    modes.add_argument("--arm", choices=["0a", "0b", "2", "3"])
    modes.add_argument("--final-block", choices=["base", "2", "3"])
    modes.add_argument(
        "--finalize", nargs=3, type=Path, metavar=("BASE_K8", "ARM2_BLOCK", "ARM3_BLOCK")
    )
    p.add_argument("--adapter", type=Path)
    p.add_argument("--panels", nargs="+", choices=PANELS)
    p.add_argument("--k8", action="store_true")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if args.finalize:
        if args.resume or args.adapter or args.k8 or args.panels:
            p.error("finalization only accepts the three completed block paths")
        from verl_sqlagent.eval.final_report import publish

        publish(*args.finalize)
    elif args.final_block:
        if args.k8 or args.panels or args.adapter:
            p.error("final blocks always use the sealed panel plan and adapters")
        from verl_sqlagent.eval.blocks import block

        block(args.final_block, args.resume)
    elif args.check_cpu:
        asyncio.run(check_cpu())
    else:
        launch(
            ["0a", "0b"] if args.baseline else [args.arm],
            args.panels or list(PANELS),
            args.k8,
            args.adapter,
            args.resume,
        )
