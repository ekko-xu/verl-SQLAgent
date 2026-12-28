"""Prove the veRL FSDP export path with a tiny synthetic CPU Qwen3 and an offline PEFT reload."""

import tempfile
from pathlib import Path

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.native_loop import prepare_hidden_fixture


def run(root):
    import torch
    from omegaconf import OmegaConf
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.distributed.fsdp import FullyShardedDataParallel
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

    if torch.cuda.device_count():
        raise RuntimeError("hide devices for this fixture")
    torch.manual_seed(42)
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        vocab_size=64,
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(cfg)
    prior = {k: v.clone() for k, v in model.state_dict().items()}
    model = get_peft_model(
        model,
        LoraConfig(
            r=32, lora_alpha=64, target_modules="all-linear", bias="none", task_type="CAUSAL_LM"
        ),
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.01)
    model.eval()
    x = torch.tensor([[3, 2, 9, 6]])
    y = model(input_ids=x).logits.detach().float()
    wrapped = FullyShardedDataParallel(model, device_id=torch.device("cpu"), use_orig_params=True)
    options = OmegaConf.create(
        {"save_contents": ["model"], "load_contents": ["model"], "save_lora_only": True}
    )
    mgr = FSDPCheckpointManager(wrapped, checkpoint_config=options)
    path = root / "actor"
    mgr.save_checkpoint(str(path), global_step=20)
    pt = path / "model_world_size_1_rank_0.pt"
    weights = torch.load(pt, weights_only=True, map_location="cpu")
    print(
        "native keys",
        len(weights),
        list(weights)[:2],
        "metadata",
        (path / "lora_train_meta.json").read_text(),
        flush=True,
    )
    assert (
        len(weights) == 28 and all("lora_" in k for k in weights) and not list(path.glob("optim*"))
    )
    from verl_sqlagent.rl.adapters import export

    out = root / "adapter"
    exported = export(path, out, base="offline-fixture", layers=2)
    from check_vllm_lora import check

    check(out)
    other = Qwen3ForCausalLM(cfg)
    other.load_state_dict(prior)
    reloaded = PeftModel.from_pretrained(other, str(out), local_files_only=True)
    reloaded.eval()
    actual = reloaded(input_ids=x).logits.detach().float()
    diff = (actual - y).abs().max().item()
    assert diff < 1e-6, diff
    print("CPU MOCK PASS FSDP/PEFT roundtrip", diff, exported["parameters"], flush=True)


def main():
    import os

    os.environ.update(rt.environment())
    prepare_hidden_fixture()
    import torch.distributed as dist

    with tempfile.TemporaryDirectory(dir=rt.TMP) as tmp:
        root = Path(tmp)
        dist.init_process_group("gloo", init_method=(root / "gloo").as_uri(), world_size=1, rank=0)
        try:
            run(root)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
