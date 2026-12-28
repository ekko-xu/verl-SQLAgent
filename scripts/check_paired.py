"""One read of nvidia-smi and the paired disk. This script never opens CUDA."""

import argparse
import json
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.m1 import runtime  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if socket.gethostname() != runtime.HOST:
        raise RuntimeError("paired required")
    rows = runtime.inventory()
    record = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017 - Python 3.10
        "idle": sorted(runtime.free_devices(rows)),
        "used_mib": [r["used"] for r in rows],
        "compute": [r["compute"] for r in rows],
        "util": [r["util"] for r in rows],
    }
    print(json.dumps(record), flush=True)
    if args.record:
        record["disk"] = runtime.check_space(4096)
        with (runtime.OUT / "availability.jsonl").open("a") as f:
            print(json.dumps(record), file=f, flush=True)
