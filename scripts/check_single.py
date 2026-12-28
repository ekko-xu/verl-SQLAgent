"""Check the authorized SINGLE installation without allocating another instance."""

import importlib.metadata as md
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.m1 import single, runtime  # noqa: E402


def main():
    if not runtime.SINGLE:
        raise ValueError("select SQLAGENT_M1_HOST=single explicitly")
    single.verify_host("day0", runtime.ROOT)
    disk = runtime.check_space(2_000_000_000)
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or os.getenv("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("start offline with the device hidden")
    names = [
        "torch",
        "vllm",
        "vllm-device",
        "triton",
        "ray",
        "peft",
        "tensordict",
        "verl",
        "transformers",
        "transferqueue",
        "torchdata",
    ]
    versions = {name: md.version(name) for name in names}
    for key, prefix in (
        ("torch", "2.10.0+site"),
        ("vllm", "0.21.0+site"),
        ("vllm-device", "0.21.0+site"),
    ):
        if not versions[key].startswith(prefix) or "site-sdk" not in versions[key]:
            raise ValueError(versions)
    source = runtime.ROOT / ".machine/verl/verl"
    installed = Path(md.distribution("verl").locate_file("verl"))
    checked = 0
    for file in installed.rglob("*"):
        if file.suffix in {".py", ".yaml"}:
            if file.read_bytes() != (source / file.relative_to(installed)).read_bytes():
                raise RuntimeError(f"unverified veRL source file {file}")
            checked += 1
    if checked < 400:
        raise RuntimeError("incomplete veRL installation")
    print("versions", versions, "verified veRL files", checked, flush=True)
    ids, probes = single.choose()
    os.environ.update(runtime.environment())
    os.environ.pop("HIP_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "SITE_DEVICE":
        raise RuntimeError("device mismatch")
    single.select_math()
    q = torch.randn(2, 8, 1024, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    output.float().mean().backward()
    if not torch.isfinite(output).all() or not torch.isfinite(q.grad).all():
        raise ValueError("non-finite BF16 SDPA")
    torch.cuda.synchronize()
    print("SDPA forward/backward finite", torch.version.hip, flush=True)
    from verl.plugin.platform import get_platform
    from vllm.platforms import current_platform

    print("veRL", get_platform().vendor_name, "vLLM", type(current_platform), flush=True)
    print("sleep", current_platform.is_sleep_mode_available(), flush=True)
    from verl.trainer.main_ppo import run_ppo
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMReplica

    os.environ["SQLAGENT_AUDIT_DIR"] = str(runtime.OUT)
    from verl_sqlagent.m1.rollout_probe import ObservedWorker
    from verl_sqlagent.m1.trainer_probe import ObservedTaskRunner

    print("entry points", run_ppo, vLLMReplica, ObservedWorker, ObservedTaskRunner, flush=True)
    report = {
        "commit": runtime.git(),
        "versions": versions,
        "disk": disk,
        "verified_verl_files": checked,
        "probes": probes,
        "devices": ids,
        "sdpa_finite": True,
        "hip": torch.version.hip,
        "platform": type(current_platform).__name__,
        "sleep_available": current_platform.is_sleep_mode_available(),
        "allocated": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
    }
    (runtime.OUT / "single_imports.json").write_text(json.dumps(report, indent=2) + "\n")
    print("SINGLE PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
