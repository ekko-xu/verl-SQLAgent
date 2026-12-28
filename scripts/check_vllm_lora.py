"""Read adapter-only weights with the installed vLLM loader, keeping the DEVICE hidden."""

import argparse
import json
import os
from pathlib import Path

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.native_loop import prepare_hidden_fixture
from verl_sqlagent.rl.adapters import TARGETS


def check(directory):
    import torch
    from safetensors.torch import load_file
    from vllm.config import LoRAConfig
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper

    weights = directory / "adapter_model.safetensors"
    exported = read(directory / "export.json")
    if (
        rt.sha(weights) != exported["sha256"]
        or rt.sha(directory / "adapter_config.json") != exported["config_sha256"]
    ):
        raise ValueError("changed adapter")
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("hidden CPU verification only")
    peft = PEFTHelper.from_local_dir(str(directory), 5120)
    cfg = LoRAConfig(max_lora_rank=32, lora_dtype=torch.bfloat16, max_loras=1)
    peft.validate_legal(cfg)
    # On this build pin_memory attempts to open HIP even for a CPU-only load.
    # Mock only the capability probe in this offline readback, never in generation.
    from unittest.mock import patch

    print("CPU fixture only: pinned memory disabled", flush=True)
    with patch("vllm.lora.lora_model.is_pin_memory_available", return_value=False):
        model = LoRAModel.from_local_checkpoint(
            str(directory), set(TARGETS), peft, lora_model_id=2, device="cpu", dtype=torch.bfloat16
        )
    original = load_file(str(weights), device="cpu")
    count = 0
    for name, layer in model.loras.items():
        for kind, tensor in (("A", layer.lora_a), ("B", layer.lora_b)):
            key = f"base_model.model.{name}.lora_{kind}.weight"
            if not torch.equal(tensor, original.pop(key).bfloat16()):
                raise ValueError(f"inconsistent vLLM matrix {key}")
            count += 1
    if (
        original
        or count != exported["keys"]
        or peft.r != 32
        or peft.lora_alpha != 64
        or torch.cuda.is_initialized()
    ):
        raise ValueError("incomplete adapter verification")
    info = {
        "matrices": count,
        "sha256": exported["sha256"],
        "rank": peft.r,
        "alpha": peft.lora_alpha,
    }
    print("CPU PASS native vLLM LoRA loader", json.dumps(info), flush=True)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=lambda d: Path(d).resolve(strict=True))
    args = p.parse_args()
    os.environ.update(rt.environment())
    prepare_hidden_fixture()
    check(args.directory)
