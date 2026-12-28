"""Run the M1 val-200 diagnostic only after the Day-0 synthetic steps have completed."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.m1 import frozen, native_loop, runtime  # noqa: E402
from verl_sqlagent.m1.day1_data import validation_inputs  # noqa: E402
from verl_sqlagent.m1.day1_metrics import summarize  # noqa: E402


def run(day0, resume):
    day0 = day0.resolve(strict=True)
    if day0.parent != runtime.OUT / "day0":
        raise ValueError("expected a Day-0 output directory")
    summary = json.loads((day0 / "summary.json").read_text())
    if (
        not summary["pass"]
        or not all(summary["checks"].values())
        or not 0 <= summary["mean_abs_logp_delta"] < 0.015
        or len(summary["steps"]) != 2
        or summary["effective_steps"] != 2
    ):
        raise ValueError("need two verified synthetic updates passing every Day-0 check")
    for file, digest in summary["sha256"].items():
        if Path(file).name != file or runtime.sha(day0 / file) != digest:
            raise ValueError("Day-0 evidence changed")
    rows, protocol = validation_inputs()
    if summary["start"]["manifest"] != protocol["manifest"]:
        raise ValueError("Day-0 provenance has changed")
    completed = frozen.resume_records(resume, rows, protocol, runtime.git())
    extra = {
        "protocol": protocol,
        "day0_sha256": runtime.sha(day0 / "summary.json"),
        "day0_pass": summary["pass"],
        "resume": str(resume) if resume else None,
        "reused_records": len(completed),
    }
    with runtime.m1_devices("day1", extra=extra) as out:
        asyncio.run(frozen.evaluate(out, rows, completed))
    summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-cpu", action="store_true")
    mode.add_argument("--day0", type=Path)
    mode.add_argument("--summarize", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    runtime.check_space()
    if args.check_cpu:
        os.environ.update(runtime.environment())
        native_loop.prepare_hidden_fixture()
        asyncio.run(frozen.check_cpu())
    elif args.day0:
        run(args.day0, args.resume)
    else:
        summarize(args.summarize)
