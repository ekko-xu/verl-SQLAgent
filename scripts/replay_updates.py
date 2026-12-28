"""Replay gradient and rollout logs on CPU. Use --live to read a completed prefix only."""

import argparse
import json
from pathlib import Path

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.replay import replay


def main(out, live):
    protocol = out.parents[2] / "m2/common/protocol.json"
    if read(out / "start.json")["protocol_sha256"] != rt.sha(protocol):
        raise ValueError("inputs have changed")
    record = replay(out, read(protocol), require_complete=not live)
    if not live:
        rt.check_space()
        summary = read(out / "summary.json")
        for name in (
            "arm",
            "steps",
            "effective_steps",
            "groups",
            "active_groups",
            "observation_tokens",
            "protocol_sha256",
        ):
            if record[name] != summary[name]:
                raise ValueError(f"summary mismatch in {name}")
        if (
            abs(record["mean_abs_logp_delta"] - summary["mean_abs_logp_delta"]) >= 1e-10
            or record["max_gradient_on_observations"] != summary["max_masked_gradient"]
        ):
            raise ValueError("gradient or likelihood discrepancy")
        record["replay_commit"] = rt.git()
        save(out / "replay.json", record)
    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=lambda x: Path(x).resolve(strict=True))
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    main(args.run, args.live)
