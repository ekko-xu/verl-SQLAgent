"""Day-0 vLLM extension with one read-only command for loaded LoRA weights."""

import hashlib
import json
import os
from pathlib import Path

import torch
from verl.workers.rollout.vllm_rollout.utils import VLLM_LORA_INT_ID, vLLMColocateWorkerExtension

from verl_sqlagent.m1.dense_scope import DenseAdapterScope


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    if isinstance(value, (tuple, list)):
        for v in value:
            yield from tensors(v)


class ObservedWorker(vLLMColocateWorkerExtension):
    def sqlagent_measure_adapter(self, step):
        ids = sorted(self.list_loras())
        report = {
            "step": step,
            "rank": int(self.rank),
            "ids": ids,
            "expected_id": VLLM_LORA_INT_ID,
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
        }
        if VLLM_LORA_INT_ID in ids:
            manager = self.model_runner.lora_manager._adapter_manager
            adapter = manager.get_adapter(VLLM_LORA_INT_ID)
            h = hashlib.sha256()
            total = 0
            for name, w in sorted(adapter.loras.items()):
                h.update(name.encode())
                for tensor in tensors(w.lora_b):
                    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
                    total += raw.nbytes
                    h.update(raw.tobytes())
            report.update(
                lora_rank=adapter.rank,
                layers=len(adapter.loras),
                b_bytes=total,
                b_sha256=h.hexdigest(),
            )
        path = Path(os.environ["SQLAGENT_AUDIT_DIR"]) / f"rollout-{step}-{self.rank}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        return True


class DenseObservedWorker(DenseAdapterScope, ObservedWorker):
    """SINGLE only. Keep the normal full-model iterator outside LoRA sync."""
