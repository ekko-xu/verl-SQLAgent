"""Call the installed trainer's validation aggregation and JSONL dumper with a CPU queue fixture."""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from verl_sqlagent.m1 import runtime
from verl_sqlagent.m1.native_loop import prepare_hidden_fixture
from verl_sqlagent.rl.metrics import validation


def test_fixture(out):
    import torch
    import transfer_queue as tq
    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.utils import tensordict_utils as tu

    if torch.cuda.device_count():
        raise RuntimeError("CPU only")
    trainer = object.__new__(PPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "trainer": {"validation_data_dir": str(out / "validation"), "log_val_generations": 0},
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
        }
    )
    trainer.global_steps = 20
    trainer._init_dump_executor()
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=[object()])
    trainer.tokenizer = SimpleNamespace(
        pad_token_id=0, decode=lambda ids, **kwargs: "synthetic text"
    )
    order = [f"synthetic-{i}" for i in range(200)]
    trainer.val_dataloader = [dict(raw_prompt=["synthetic"] * 200, data_source=["bird_sql"] * 200)]
    entries = {}

    def generate(batch):
        for index, uid in enumerate(batch["uid"]):
            ok = index % 3 == 0
            compliant = ok or index % 4 > 0
            reward = float(ok) if compliant else -0.2
            entries[f"{uid}_0_0"] = {
                "prompts": torch.tensor([1, 2]),
                "responses": torch.tensor([3] * (2 + index % 2)),
                "uid": str(uid),
                "num_turns": 2,
                "data_source": "bird_sql",
                "rm_scores": torch.tensor([0.0] * (1 + index % 2) + [reward]),
                "reward_model": {"ground_truth": "synthetic"},
                "extra_fields": {
                    "reward_extra_info": {
                        "ex": ok,
                        "score": reward,
                        "format_ok": compliant,
                        "non_empty_ex": None if index % 9 == 0 else ok,
                        "status": "OK" if compliant else "INVALID",
                        "result_hash": "x" if compliant else None,
                        "sql_key": order[index],
                        "tool_call_count": 0,
                    }
                },
            }

    def get(keys, partition_id, select_fields):
        assert partition_id == "val"
        fields = {}
        for key in select_fields:
            col = [entries[k][key] for k in keys]
            fields[key] = (
                torch.nested.as_nested_tensor(col, layout=torch.jagged)
                if isinstance(col[0], torch.Tensor)
                else col
            )
        return tu.get_tensordict(fields)

    trainer.agent_loop_manager = SimpleNamespace(generate_sequences=generate)
    trainer.replay_buffer = SimpleNamespace(
        sample=lambda **kwargs: (SimpleNamespace(keys=list(entries), partition_id="val"), None)
    )
    try:
        with (
            patch.object(tq, "kv_batch_put"),
            patch.object(tq, "kv_batch_get", get),
            patch.object(tq, "kv_clear"),
        ):
            reported = trainer._validate()
    finally:
        trainer._shutdown_dump_executor()
    rec = validation(
        out, 20, {"files": {"val-200": {"order": order}}}, reported["val-aux/bird_sql/ex/mean@1"]
    )
    assert rec["correct"] == 67 and rec["n"] == 200
    print(
        "SYNTHETIC CPU PASS native validation, 200 unique keys, async dump, EX vs reward separated",
        flush=True,
    )


if __name__ == "__main__":
    runtime.check_space()
    os.environ.update(runtime.environment())
    prepare_hidden_fixture()
    with tempfile.TemporaryDirectory(dir=runtime.TMP) as tmp:
        test_fixture(Path(tmp))
