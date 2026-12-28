"""Read-only device and process audit after a run. Does not start Ray or torch."""

import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from verl_sqlagent.m1 import single, runtime


def process_inventory():
    procs = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            name = (entry / "comm").read_text().strip()
            state = (entry / "stat").read_text().rsplit(")", 1)[-1].split()[0]
            cwd = (entry / "cwd").resolve()
            cmd = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not name.lower().startswith(("ray", "gcs_server", "vllm", "python", "pt_", "torch")):
            continue
        project = cwd.is_relative_to(runtime.ROOT) or any(
            os.fsencode(runtime.ROOT) in arg for arg in cmd
        )
        procs.append({"pid": int(entry.name), "name": name, "state": state, "project": project})
    return sorted(procs, key=lambda p: p["pid"])


def main():
    if (
        not runtime.SINGLE
        or runtime.ROOT != single.SITE
        or hashlib.sha256(socket.gethostname().encode()).hexdigest() != single.HOST_HASH
    ):
        raise RuntimeError("expected assigned SINGLE instance")
    runtime.check_space()
    _, probes = single.choose()
    jobs = process_inventory()
    usage = subprocess.check_output(["df", "-h", runtime.ROOT, "/srv/example/datasets"], text=True)
    ok = not any(p["project"] and p["state"] != "Z" for p in jobs)
    receipt = {
        "commit": runtime.git(),
        "checked_at": time.time(),
        "devices": probes,
        "processes": jobs,
        "project_idle": ok,
        "disk": usage.splitlines(),
    }
    path = runtime.ROOT / "artifacts/release.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(path)
    print(json.dumps(receipt), flush=True)
    if not ok:
        raise RuntimeError("project processes still present")


if __name__ == "__main__":
    main()
