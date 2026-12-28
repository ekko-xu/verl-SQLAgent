"""Exercise the real vLLM Triton sampling kernel for the authorized SINGLE only."""

import json
import os
import subprocess

from verl_sqlagent.m1 import single, runtime


def main():
    if not runtime.SINGLE or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("start on the assigned SINGLE with devices hidden")
    single.verify_host("day0", runtime.ROOT)
    runtime.check_space()
    ids, probes = single.choose()
    os.environ.update(runtime.environment())
    clang = os.environ["TRITON_HIP_CLANG_PATH"]
    version = subprocess.check_output([clang, "--version"], text=True).splitlines()[0]
    if "version 18." not in version:
        raise ValueError(version)
    os.environ.pop("HIP_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ids[0])
    import torch
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "SITE_DEVICE":
        raise RuntimeError("device mismatch")
    single.select_math()
    torch.manual_seed(42)
    x = torch.randn(8, 151936, device="cuda", dtype=torch.float32)
    results = []
    for k in [torch.full((8,), 64, device="cuda", dtype=torch.int32), None]:
        y = apply_top_k_top_p_triton(x.clone(), k, torch.full((8,), 0.95, device="cuda"))
        torch.cuda.synchronize()
        ok = y.isfinite()
        mass = ((x if k is None else x.topk(64).values).logsumexp(-1) - y.logsumexp(-1)).neg().exp()
        if (
            y.isnan().any()
            or not torch.equal(x.argmax(-1), y.argmax(-1))
            or not (mass >= 0.9499).all()
            or not (mass <= 1.0001).all()
            or (k is not None and (ok.sum(-1) > 64).any())
            or not torch.equal(x[ok], y[ok])
        ):
            raise RuntimeError("incorrect Triton sampling mask")
        results.append({"kept": ok.sum(-1).tolist(), "mass": mass.tolist()})
    report = {
        "commit": runtime.git(),
        "probes": probes,
        "clang": version,
        "clang_sha256": runtime.sha(clang),
        "results": results,
    }
    (runtime.OUT / "single_triton.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DEVICE top-k / top-p kernel passed", results, flush=True)


if __name__ == "__main__":
    main()
