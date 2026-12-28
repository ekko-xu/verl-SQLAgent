"""Print sample counts, device duty cycle and training status. Never read test outcomes."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from verl_sqlagent.data.frozen_copy import EXPECTED
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import ROOT
from verl_sqlagent.persist import PERSIST


def records(path):
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def summary(out):
    if not out.is_relative_to(ROOT / "artifacts"):
        raise ValueError("expected a project artifact")
    start = read(out / "start.json")
    hw = read(out / "hardware.json") if (out / "hardware.json").exists() else {}
    ts = hw.get("end_time", time.time())
    info = {
        "stage": start.get("stage", out.parent.name),
        "dir": str(out.relative_to(ROOT)),
        "elapsed_sec": round(ts - start["wall_time"]),
        "state": ("complete" if hw["completed"] else "interrupted") if hw else "open",
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017
    }
    peak = count = 0
    recent = []
    for sample in records(out / "gpu.jsonl"):
        peak = max(sample[1]["0"], peak)
        count += 1
        if len(sample) > 2 and ts - sample[0] < 120:
            recent.append(sample)
    if count:
        info.update(peak_mib=peak, samples=count)
    if recent:
        info.update(
            last_mib=recent[-1][1]["0"],
            busy=recent[-1][2],
            window_sec=round(recent[-1][0] - recent[0][0], 1),
            avg_busy_pct=round(fmean(r[2] for r in recent), 2),
            last_sample_age=round(ts - recent[-1][0], 1),
        )
    if "arm" in start:
        step = out / "step.txt"
        info["current_step"] = (
            int(step.read_text()) if step.exists() and step.stat().st_size else None
        )
        audit = list(records(out / "training.jsonl"))
        info["updates"] = sum(bool(s["effective"]) for s in audit)
        info["steps"] = len(audit)
        if audit:
            last = audit[-1]
            info["last"] = {
                k: last[k]
                for k in (
                    "step",
                    "wall_s",
                    "delta",
                    "effective",
                    "grad_norm",
                    "active_groups",
                    "gradient_obs_max",
                    "mean_turns",
                    "format",
                )
            }
            info["seconds_per_step"] = round(fmean(s["wall_s"] for s in audit), 2)
            info["recent_step_seconds"] = [round(s["wall_s"], 1) for s in audit[-5:]]
            info["token_delta"] = sum(s["valid_tokens"] * s["delta"] for s in audit) / sum(
                s["valid_tokens"] for s in audit
            )
            info["active_groups"] = sum(s["active_groups"] for s in audit)
            info["zero_var_group_ratio"] = fmean(s["zero_var_group_ratio"] for s in audit)
            info["val"] = {
                s["step"]: s["validation"]["correct"] for s in audit if "validation" in s
            }
        actor = out / "actor-0.jsonl"
        if actor.exists():
            with actor.open("rb") as f:
                info["gradients"] = sum(row.endswith(b"\n") for row in f)
    elif "protocol" in start and "splits" in start["protocol"]:
        p = start["protocol"]
        info["generated"] = {}
        count = 0
        for a in p["arms"]:
            for key in p["splits"]:
                path = out / f"{a}-{key}-{'k8' if p['k8'] else 'greedy'}.jsonl"
                n = 2400 if p["k8"] else EXPECTED[key][1]
                num = 0
                if path.exists():
                    with path.open("rb") as f:
                        num = sum(s.endswith(b"\n") for s in f)
                info["generated"][f"{a}-{key}"] = [num, n]
                count += num
        info["sum"] = count
    if (PERSIST / "latest/receipt.json").is_file():
        info["latest_snapshot"] = read(PERSIST / "latest/receipt.json")["snapshot"]
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=lambda s: Path(s).resolve(strict=True))
    print(json.dumps(summary(p.parse_args().run), ensure_ascii=False))
