"""CPU-only Scaled-v2 report and a separate final project-idle receipt."""

import argparse
import os
import socket
import subprocess
import time
from hashlib import sha256
from pathlib import Path

from check_release import process_inventory

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1 import single
from verl_sqlagent.m1.gates import read
from verl_sqlagent.persist import PERSIST
from verl_sqlagent.scaled.plan import MAIN, PROOF, ROOT, host_check, once, seal


def originals(source):
    """Verify every pre-existing M5 artifact against the manifest, including all adapters."""
    root = PERSIST / "snapshots" / source["snapshot"]
    count = 0
    for record in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = record.split("  ", 1)
        if not name.startswith(("artifacts/", "data/processed/")):
            continue
        path = rt.ROOT / name
        if path.resolve() != path or not path.is_relative_to(rt.ROOT) or rt.sha(path) != expected:
            raise ValueError("M5 original changed: " + name)
        count += 1
    if not count:
        raise ValueError("empty M5 receipt")
    return count


def release():
    from verl_sqlagent.eval.final_report import confirm
    from verl_sqlagent.scaled.report import verify

    host_check()
    if (
        rt.ROOT != single.SITE
        or sha256(socket.gethostname().encode()).hexdigest() != single.HOST_HASH
        or os.environ["CUDA_VISIBLE_DEVICES"] != ""
    ):
        raise RuntimeError("wrong project, device visibility or host")
    proof = read(PROOF)
    source = seal(proof["m5"]["snapshot"])
    if source != proof["m5"]:
        raise ValueError("M5 seal changed")
    reports = {"main": confirm(MAIN), "scaled_v2": verify(ROOT)}
    count = originals(source)
    _, probes = single.choose()
    tasks = process_inventory()
    if any(p["project"] and p["state"] != "Z" for p in tasks):
        raise RuntimeError(f"active project tasks: {tasks}")
    receipt = {
        "commit": rt.git(),
        "checked_at": time.time(),
        "devices": probes,
        "processes": tasks,
        "project_idle": True,
        "reports": reports,
        "m5_files_unchanged": count,
        "disk": subprocess.check_output(["df", "-h", rt.ROOT, PERSIST], text=True).splitlines(),
    }
    once(ROOT / "release.json", receipt)
    print("IDLE", receipt, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)

    def full(s):
        return Path(s).resolve(strict=True)

    p.add_argument("--train", type=full)
    p.add_argument("--greedy", type=full)
    p.add_argument("--k8", type=full)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if args.release:
        release()
    elif not args.train or not args.greedy:
        p.error("--train and --greedy are required to build the report")
    elif args.audit_only:
        from verl_sqlagent.scaled.aggregate import summarize

        result = summarize(args.train, args.greedy, audit_only=True)
        print("ROW AUDIT", result and result["n"], flush=True)
    else:
        from verl_sqlagent.scaled.report import publish

        publish(args.train, args.greedy, args.k8)


if __name__ == "__main__":
    main()
