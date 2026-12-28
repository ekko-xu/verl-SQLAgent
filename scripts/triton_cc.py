#!/usr/bin/env python3
"""Allow only the two host C modules emitted by the assigned DEVICE Triton wheel."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JIT = ROOT / ".runtime"
HEADERS = ROOT / ".machine/headers/usr/include"


def allowed(args):
    if len(args) < 7 or args[1:6] != ["-O3", "-shared", "-fPIC", "-Wno-psabi", "-o"]:
        return False
    source, dest = Path(args[0]).resolve(), Path(args[6]).resolve()
    if not source.is_relative_to(JIT) or source.parent != dest.parent:
        return False
    if source.name not in {"hip_utils.c", "__triton_launcher.c"}:
        return False
    if dest.name != source.stem + ".cpython-310-x86_64-linux-gnu.so":
        return False
    if not all(arg.startswith("-I/") for arg in args[7:]):
        return False
    return f"PyInit_{source.stem}(" in source.read_text()


def main():
    args = sys.argv[1:]
    if os.getenv("SQLAGENT_M1_HOST") != "single" or not allowed(args):
        raise SystemExit("M1 disabled build outside Triton's host launcher pair")
    src = Path(args[0])
    event = {
        "time": time.time(),
        "module": src.stem,
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
    }
    with (JIT / "triton-host.jsonl").open("a") as f:
        print(json.dumps(event), file=f)
    includes = [HEADERS, HEADERS / "python3.10", HEADERS / "x86_64-linux-gnu/python3.10"]
    os.execv("/usr/bin/gcc", ["/usr/bin/gcc", *args, *(f"-I{x}" for x in includes)])


if __name__ == "__main__":
    main()
