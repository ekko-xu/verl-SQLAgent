"""Read A as well as B after the official vLLM sync, including common initialization."""

import hashlib
import os
from pathlib import Path

import torch

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.rollout_probe import DenseObservedWorker, tensors


class AuditedAdapterWorker(DenseObservedWorker):
    def sqlagent_measure_adapter(self, step):
        super().sqlagent_measure_adapter(step)
        path = Path(os.environ["SQLAGENT_AUDIT_DIR"]) / f"rollout-{step}-{self.rank}.json"
        info = read(path)
        adapter = self.model_runner.lora_manager._adapter_manager.get_adapter(info["expected_id"])
        hasher = hashlib.sha256()
        size = 0
        for name, w in sorted(adapter.loras.items()):
            hasher.update(name.encode())
            for tensor in tensors(w.lora_a):
                raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
                hasher.update(raw.tobytes())
                size += raw.nbytes
        info.update(a_bytes=size, a_sha256=hasher.hexdigest())
        if not size or info["lora_rank"] != 32 or info["layers"] != 144:
            raise ValueError("missing LoRA projections in rollout")
        save(path, info)
        return True
