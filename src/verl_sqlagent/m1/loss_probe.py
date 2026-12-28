"""Day-0 observer only. Delegate the objective and its backward pass to native veRL."""

import json
import os
from pathlib import Path

import torch
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, register_policy_loss

from verl_sqlagent.m1.measure import trace_key

if os.getenv("SQLAGENT_M1_HOST") == "single":
    from verl_sqlagent.m1.single import select_math

    select_math()


@register_policy_loss("m1_observe_vanilla")
def observed_policy_loss(**kwargs):
    current = kwargs["log_prob"]
    mask = kwargs["response_mask"].detach().bool()
    old = kwargs["old_log_prob"].detach()
    path = Path(os.environ["SQLAGENT_AUDIT_DIR"])
    if not current.requires_grad:
        raise RuntimeError("actor is not differentiable")
    step = int((path / "step.txt").read_text())
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    def observe(grad):
        # The hook sees the aggregate derivative of policy and KL terms.
        # Never write to grad and return None to leave it untouched.
        for i in range(len(grad)):
            m = mask[i].cpu().numpy()
            g = grad[i].detach().float().cpu()
            row = {
                "rank": rank,
                "step": step,
                "key": trace_key(old[i].float().cpu().numpy(), m),
                "response_mask": m.astype(int).tolist(),
                "d_loss_d_logp": g.tolist(),
                "max_allocated": torch.cuda.max_memory_allocated() if grad.is_cuda else None,
                "max_reserved": torch.cuda.max_memory_reserved() if grad.is_cuda else None,
            }
            with (path / f"actor-{rank}.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f, flush=True)

    current.register_hook(observe)
    return compute_policy_loss_vanilla(**kwargs)
