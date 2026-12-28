"""M1 hardware guards and monitoring. Imported before loading accelerator libraries."""

import csv
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from verl_sqlagent.m1 import single

ROOT = Path(__file__).resolve().parents[3]
SINGLE = os.environ.get("SQLAGENT_M1_HOST") == "single"
WORLD = 1 if SINGLE else 2
MODEL = ROOT / ".machine/model" if SINGLE else Path("/srv/example/shared-model")
OUT = ROOT / "artifacts/m1"
GPU_ENV = ROOT / (".venv-single" if SINGLE else ".venv-gpu")
TMP = ROOT / ".runtime"
HOST = "offline-example-host"
UUIDS = {
    "REDACTED-DEVICE-9874d803",
    "REDACTED-DEVICE-926536f4",
    "REDACTED-DEVICE-d1a6c60f",
    "REDACTED-DEVICE-9ccb34de",
}


def sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
        return digest.hexdigest()


def check_space(needed=8_000_000):
    volume = ROOT if SINGLE else Path("/data")
    subprocess.run(["df", "-h", volume], check=True, stdout=sys.stderr)
    # JIT temporary files can disappear during du. Retry, never ignore a failed count.
    for attempt in range(3):
        count = subprocess.run(["du", "-sxB1", ROOT], capture_output=True)
        if count.returncode == 0:
            break
        if not SINGLE or attempt == 2:
            count.check_returncode()
    used = int(count.stdout.split()[0])
    available = shutil.disk_usage(volume).free
    if (not SINGLE and used + needed >= 30_000_000_000) or available < needed + 2_000_000_000:
        raise RuntimeError(f"disk budget exceeded: {used=} {available=} {needed=}")
    return {"project_bytes": used, "free": available}


def git():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def preflight(stage):
    if SINGLE:
        single.verify_host(stage, ROOT)
    elif socket.gethostname() != HOST or ROOT != Path("/srv/example/verl-SQLAgent"):
        raise RuntimeError("M1 is restricted to paired")
    if Path(sys.prefix) != GPU_ENV or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(
            "start CPU-only with the isolated interpreter and CUDA_VISIBLE_DEVICES=''"
        )
    if "torch" in sys.modules:
        raise RuntimeError("launch guard must run before torch import")
    if os.environ.get("RAY_ADDRESS") not in (None, "", "local"):
        raise RuntimeError("never connect to an existing Ray cluster")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not MODEL.is_dir():
        raise RuntimeError("offline model required")
    if (
        sha(OUT / "qwen.sha256")
        != "675e127751f00cc437261a665dc3966cef4f79153f557fb7aed02931aec362ec"
    ):
        raise ValueError("unexpected model inventory")
    for line in (OUT / "qwen.sha256").read_text().splitlines():
        ref, path = line.split("  ", 1)
        candidate = MODEL / Path(path).name
        if candidate.is_symlink() or sha(candidate) != ref:
            raise ValueError(f"model file mismatch: {candidate.name}")
    disk = check_space(2_000_000_000)
    return {
        "host": "single-device" if SINGLE else HOST,
        "world_size": WORLD,
        "memory_source": "DEVICE sysfs mem_info_vram_used" if SINGLE else "nvidia-smi",
        "model": str(MODEL),
        "model_inventory": sha(OUT / "qwen.sha256"),
        "commit": git(),
        "disk": disk,
        "wall_time": time.time(),
    }


def smi(query, fields):
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    return list(csv.reader(raw.splitlines(), skipinitialspace=True))


def inventory():
    devices = smi("gpu", "index,uuid,name,memory.used,memory.total,utilization.gpu,display_active")
    busy = {row[0] for row in smi("compute-apps", "gpu_uuid,pid")}
    if {row[1] for row in devices} != UUIDS:
        raise RuntimeError("unexpected hardware on paired")
    return [
        {
            "index": int(i),
            "uuid": u,
            "name": n,
            "used": int(m),
            "total": int(total),
            "util": int(util),
            "display": display,
            "compute": u in busy,
        }
        for i, u, n, m, total, util, display in devices
    ]


def free_devices(rows):
    return {
        r["index"]
        for r in rows
        if r["uuid"] in UUIDS
        and r["name"] == "NVIDIA GeForce RTX 4090"
        and r["display"] == "Disabled"
        and not r["compute"]
        and r["used"] < 100
        and r["util"] == 0
    }


def choose_pair():
    probes = []
    for i in range(3):
        if i:
            time.sleep(1)
        probes.append(inventory())
        available = set.intersection(*(free_devices(x) for x in probes))
        if len(available) < 2:
            print("NO_IDLE_PAIR", json.dumps(probes[-1]), flush=True)
            raise RuntimeError("two unused RTX 4090 required")
    return sorted(available)[:2], probes


def environment():
    paths = {
        "HOME": ROOT / ".cache/home",
        "PYTHONPATH": ROOT / "src",
        "TMPDIR": TMP,
        "HF_HOME": ROOT / ".cache/hf",
        "SQLAGENT_TOKENIZER_PATH": MODEL,
        "VLLM_CACHE_ROOT": TMP / "vllm",
        "TRITON_CACHE_DIR": TMP / "triton",
        "XDG_CACHE_HOME": TMP / "xdg",
        "TORCHINDUCTOR_CACHE_DIR": TMP / "inductor",
        "CUDA_CACHE_PATH": TMP / "cuda",
        "RAY_TMPDIR": TMP,
        "TORCH_HOME": TMP / "torch",
    }
    return {
        **{k: str(v) for k, v in paths.items()},
        "RAY_USAGE_STATS_ENABLED": "0",
        "WANDB_MODE": "disabled",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "VLLM_USE_V1": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        **(
            {
                "SQLAGENT_M1_HOST": "single",
                "CC": str(ROOT / "scripts/triton_cc.py"),
                "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1",
                "VERL_PLATFORM": "amd",
                "AITER_REBUILD": "0",
                "GPU_ARCHS": "SITE_ARCH",
                "ROCM_HOME": "/opt/site_sdk",
                "ROCM_PATH": str(ROOT / ".machine/site_sdk_llvm"),
                "TRITON_HIP_CLANG_PATH": str(ROOT / ".machine/site_sdk_llvm/llvm/bin/clang-18"),
                "TRITON_HIP_LLD_PATH": str(ROOT / ".machine/site_sdk_llvm/llvm/bin/ld.lld"),
                "TRITON_DEFAULT_FP_FUSION": "0",
                "AMDGCN_USE_BUFFER_OPS": "0",
                "CXX": "/bin/false",
                "HIPCC": "/bin/false",
                "PYTHONNOUSERSITE": "1",
                "VLLM_ROCM_USE_AITER": "0",
                "TORCH_COMPILE_DISABLE": "1",
            }
            if SINGLE
            else {}
        ),
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "" if SINGLE else "1",
        **({"PYTHONPYCACHEPREFIX": str(TMP / "pyc")} if SINGLE else {}),
        "NCCL_P2P_DISABLE": "1",
        "NCCL_IB_DISABLE": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    }


def monitor(ids, stop, path, stats):
    peaks = dict.fromkeys(ids, 0)
    count = 0
    try:
        with path.open("x") as f:
            while not stop.is_set():
                sample = (
                    {0: single.memory_mib()}
                    if SINGLE
                    else {
                        int(r[0]): int(r[1])
                        for r in smi("gpu", "index,memory.used")
                        if int(r[0]) in peaks
                    }
                )
                if sorted(sample) != ids:
                    raise RuntimeError("device missing from nvidia-smi")
                peaks = {k: max(v, sample[k]) for k, v in peaks.items()}
                count += 1
                entry = [time.time(), sample]
                if SINGLE:
                    entry.append(int((single.DEVICE / "gpu_busy_percent").read_text()))
                print(json.dumps(entry), file=f, flush=True)
                stop.wait(0.4)
    except Exception as e:
        stats["monitor_error"] = str(e)
    stats.update(peak_mib=peaks, samples=count)


@contextmanager
def m1_devices(stage, *, extra=None):
    if stage not in {"day0", "day1"}:
        raise ValueError("only the two M1 checks are authorized")
    with _guarded_run(stage, extra or {}, OUT / stage) as run:
        yield run


@contextmanager
def project_devices(stage, *, extra):
    """Only the assigned SINGLE may continue beyond M1. Validate both raw gates first."""
    from verl_sqlagent.m1.day1_data import MANIFEST
    from verl_sqlagent.m1.gates import approved, read

    allowed = {"baseline": "m2", "arm2": "m2", "arm3": "m3", "frozen": "evaluation"}
    if not SINGLE or stage not in allowed:
        raise RuntimeError("post-M1 execution is restricted to the assigned SINGLE")
    gates = approved()
    audit = read(ROOT / "artifacts/m2/recheck.json")
    if (
        audit["manifest_sha256"] != MANIFEST
        or audit["databases"] != 100
        or audit["files"] != 117
        or gates["decision"]["start"] != "frozen_base"
    ):
        raise RuntimeError("unexpected data or warmup condition")
    folder = ROOT / "artifacts" / allowed[stage] / stage
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise RuntimeError("commit the exact source first")
    with _guarded_run(stage, {**extra, "stage": stage, "gates": gates}, folder) as run:
        yield run


@contextmanager
def _guarded_run(stage, extra, folder):
    report = preflight(stage)
    if report.keys() & extra.keys():
        raise ValueError("protected hardware fields")
    report.update(extra)
    run = folder / time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    run.mkdir(parents=True, exist_ok=False)
    os.environ.update(environment())
    os.environ["SQLAGENT_AUDIT_DIR"] = str(run)
    os.environ.pop("HIP_VISIBLE_DEVICES", None)
    chosen, report["probes"] = single.choose() if SINGLE else choose_pair()
    report["devices"] = chosen
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, chosen))
    (run / "start.json").write_text(json.dumps(report, indent=2) + "\n")
    print("confirmed idle devices", chosen, "output", run, flush=True)
    stop = threading.Event()
    stats = {}
    watcher = threading.Thread(
        target=monitor, args=(chosen, stop, run / "gpu.jsonl", stats), daemon=True
    )
    watcher.start()
    try:
        yield run
        stats["completed"] = True
    except BaseException as exc:
        stats.update(completed=False, exception=f"{type(exc).__name__}: {str(exc)[-3000:]}")
        raise
    finally:
        stop.set()
        watcher.join(timeout=12)
        stats["end_time"] = time.time()
        stats["duration_s"] = stats["end_time"] - report["wall_time"]
        stats["disk"] = check_space()
        (run / "hardware.json").write_text(json.dumps(stats, indent=2) + "\n")
        print("hardware", json.dumps(stats), flush=True)
