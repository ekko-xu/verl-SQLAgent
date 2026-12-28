"""Single assigned single accelerator. Verify the identity, idle state and authorization window."""

import hashlib
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

HOST_HASH = "UNCONFIGURED_HOST"
SITE = Path("/srv/example/verl-SQLAgent")
DEVICE = Path("/sys/class/drm/cardN/device")
# No new training after 2026-12-29 10:30 CST. Allow time for teardown.
TRAIN_END = 1798511400
SEAL = 1798525800
DEADLINES = {
    "day0": TRAIN_END - 300,
    "day1": TRAIN_END,
    "baseline": TRAIN_END,
    "arm2": TRAIN_END,
    "arm3": TRAIN_END,
    "frozen": SEAL - 300,
}
TOTAL = 65520


def verify_host(stage, root):
    if stage not in DEADLINES or time.time() >= DEADLINES[stage]:
        raise RuntimeError("outside the authorized execution window")
    if hashlib.sha256(socket.gethostname().encode()).hexdigest() != HOST_HASH or root != SITE:
        raise RuntimeError("not the authorized site instance")
    if Path(sys.prefix) != SITE / ".venv-single" or sys.version_info[:2] != (3, 10):
        raise RuntimeError("expected the isolated Python 3.10 interpreter")
    if os.getenv("HIP_VISIBLE_DEVICES") != "" or os.getenv("ROCR_VISIBLE_DEVICES") is not None:
        raise RuntimeError("start hidden and do not override a scheduler allocation")
    devices = sorted(p.name for p in Path("/dev/dri").glob("renderD*"))
    if devices != ["renderDN"]:
        raise RuntimeError("single assigned render device required")


def parse_smi(text):
    rows = [line for line in text.splitlines() if re.search(r"DEVICE\[\d+\]", line)]
    if {re.search(r"DEVICE\[(\d+)\]", line)[1] for line in rows} != {"0"}:
        raise RuntimeError("unexpected DEVICE count")

    def value(name):
        found = [line.rsplit(":", 1)[-1].strip() for line in rows if name in line]
        if len(found) != 1:
            raise RuntimeError("missing or ambiguous DEVICE measurement")
        return found[0]

    return {
        "name": value("Card Series"),
        "used": int(value("Total Used Memory")),
        "total": int(value("Total Memory")),
        "util": float(value("DEVICE use")),
    }


def memory_mib():
    total = int((DEVICE / "mem_info_vram_total").read_text())
    if total != TOTAL * 2**20:
        raise RuntimeError("wrong physical memory counter")
    return (int((DEVICE / "mem_info_vram_used").read_text()) + 2**20 - 1) // 2**20


def idle(row):
    return (
        row["name"] == "SITE_DEVICE"
        and row["total"] == TOTAL
        and 0 <= row["used"] < 100
        and row["util"] == 0
    )


def choose():
    probes = []
    for i in range(3):
        if i:
            time.sleep(1)
        text = subprocess.check_output(
            ["site-smi", "--showproductname", "--showuse", "--showmeminfo", "vram"],
            text=True,
            timeout=10,
        )
        row = parse_smi(text)
        row["sysfs_used_mib"] = memory_mib()
        if not idle(row) or row["sysfs_used_mib"] >= 100:
            raise RuntimeError(f"expected one idle SITE_DEVICE: {row}")
        probes.append(row)
    return [0], probes


def select_math():
    import torch

    if not torch.version.hip:
        raise RuntimeError("DEVICE actor requires the vendor HIP build")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    print("M1 DEVICE actor: native math SDPA enabled", flush=True)
