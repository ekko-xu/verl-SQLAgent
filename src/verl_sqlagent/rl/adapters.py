"""Export the native one-rank, LoRA-only FSDP model in PEFT format, without optimizer state."""

import os
import re
import tempfile

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.runtime import sha

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def expected_keys(layers):
    return {
        f"base_model.model.model.layers.{i}.{block}.{name}.lora_{matrix}.weight"
        for i in range(layers)
        for name in TARGETS
        for block in ("self_attn" if name in TARGETS[:4] else "mlp",)
        for matrix in "AB"
    }


def canonical(state, layers):
    import torch

    keys = expected_keys(layers)
    params = {}
    for name, v in state.items():
        k = re.sub(r"(lora_[AB])\.default\.weight$", r"\1.weight", name)
        if k not in keys or k in params or not isinstance(v, torch.Tensor):
            raise ValueError(f"unexpected adapter parameter {name}")
        if v.ndim != 2 or v.shape[0 if ".lora_A." in k else 1] != 32 or not torch.isfinite(v).all():
            raise ValueError(f"invalid LoRA shape or nonfinite value in {name}")
        params[k] = v.detach().cpu().contiguous()
    if set(params) != keys:
        raise ValueError(f"missing {len(keys - params.keys())} LoRA tensors")
    if not any(bool(p.count_nonzero()) for k, p in params.items() if ".lora_B." in k):
        raise ValueError("all LoRA deltas are zero")
    return params


def export(actor, destination, *, base, layers=36):
    import torch
    from peft import LoraConfig
    from safetensors.torch import load_file, save_file

    path = actor / "model_world_size_1_rank_0.pt"
    if list(actor.glob("optim*.pt")) or list(actor.glob("extra_state*.pt")):
        raise ValueError("no optimizer or extra state permitted")
    meta = read(actor / "lora_train_meta.json")
    if (
        meta != {"r": 32, "lora_alpha": 64, "task_type": "CAUSAL_LM"}
        or read(actor / "fsdp_config.json")["world_size"] != 1
    ):
        raise ValueError("unexpected adapter metadata")
    if path.stat().st_size > 480 * 2**20:
        raise ValueError("not an adapter-only checkpoint")
    params = canonical(torch.load(path, map_location="cpu", weights_only=True), layers)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        directory = destination.parent / os.path.basename(tmp) / "model"
        directory.mkdir()
        cfg = LoraConfig(
            **meta,
            base_model_name_or_path=str(base),
            target_modules=list(TARGETS),
            inference_mode=True,
            lora_dropout=0.0,
            bias="none",
        )
        cfg.save_pretrained(directory)
        file = directory / "adapter_model.safetensors"
        save_file(params, file, metadata={"format": "pt"})
        check = load_file(file, device="cpu")
        if set(check) != set(params) or not all(
            torch.equal(check[k], v) for k, v in params.items()
        ):
            raise ValueError("adapter readback changed")
        result = {
            "path": str(destination),
            "native_sha256": sha(path),
            "sha256": sha(file),
            "config_sha256": sha(directory / "adapter_config.json"),
            "bytes": file.stat().st_size,
            "parameters": sum(v.numel() for v in params.values()),
            "keys": len(params),
            "dtypes": sorted({str(v.dtype) for v in params.values()}),
        }
        save(directory / "export.json", result)
        os.replace(directory, destination)
    return result
