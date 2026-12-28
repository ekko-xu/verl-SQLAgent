"""Compare the complete resolved control settings for a paired credit ablation."""

import hashlib
import json
from pathlib import Path

import yaml

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.credit_config import LOOP, PLUGIN
from verl_sqlagent.rl.inputs import PIN
from verl_sqlagent.rl.metrics import rows, selected

TREATMENT = {
    "algorithm.adv_estimator": ("grpo", "mt_sql_credit"),
    "algorithm.gamma": (1.0, 0.9),
    "algorithm.lam": (1.0, 0.20),
    "reward.reward_manager.source": ("register", "importlib"),
    "reward.reward_manager.name": ("naive", "CreditManager"),
    "reward.reward_manager.module.path": (None, PLUGIN),
    "actor_rollout_ref.rollout.agent.agent_loop_config_path": (None, str(LOOP)),
}
OUTPUTS = {
    "trainer.experiment_name",
    "trainer.validation_data_dir",
    "trainer.default_local_dir",
    "actor_rollout_ref.rollout.trace.experiment_name",
    "ray_kwargs.ray_init.runtime_env.env_vars.SQLAGENT_AUDIT_DIR",
    "ray_kwargs.ray_init.runtime_env.env_vars.SQLAGENT_ARM",
}


def flattened(obj, key=""):
    if not isinstance(obj, dict) or not obj:
        yield key, obj
        return
    for k, value in sorted(obj.items()):
        yield from flattened(value, key + "." + k if key else k)


def compare_configs(a, b):
    first, second = dict(flattened(a)), dict(flattened(b))
    if set(first) != set(second):
        raise ValueError(
            "configuration keys have changed: " + str(sorted(first.keys() ^ second.keys()))
        )
    for k, values in TREATMENT.items():
        if k not in first or (first[k], second[k]) != values:
            raise ValueError("unexpected credit ablation in " + k)
    shared = {k: first[k] for k in first if k not in TREATMENT and k not in OUTPUTS}
    wrong = [k for k in shared if first[k] != second[k] or type(first[k]) is not type(second[k])]
    if wrong:
        raise ValueError("paired control changed: " + ", ".join(wrong))
    raw = json.dumps(shared, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return {
        "identical_fields": len(shared),
        "shared_sha256": hashlib.sha256(raw).hexdigest(),
        "treatment": TREATMENT,
        "excluded_output_paths": sorted(OUTPUTS),
    }


def inputs(reference, baseline):
    reference = reference.resolve(strict=True)
    m2 = rt.ROOT / "artifacts/m2"
    if reference.parent != m2 / "arm2":
        raise ValueError("specify the complete matched Arm 2 run")
    summary = read(reference / "summary.json")
    start = read(reference / "start.json")
    best = selected(summary["validation"])
    report = m2 / "statistics.json"
    receipt = read(report)
    replay = read(reference / "signal_replay.json")
    queue = read(m2 / "queue_cpu.json")
    if not (
        receipt["training_summary"]["sha256"] == rt.sha(reference / "summary.json")
        and receipt["training_summary"]["file"]
        == str((reference / "summary.json").relative_to(rt.ROOT))
        and set(receipt["panels"]) == {"test_bird", "test_spider"}
        and receipt["selection"]["sha256"] == rt.sha(reference / "selected.json")
        and receipt["baseline"] == start["baseline"] == baseline
        and summary["arm"] == "2"
        and summary["complete"]
        and summary["steps"] == summary["effective_steps"] == 80
        and summary["best_step"] == best["step"]
        and summary["protocol_sha256"] == start["protocol_sha256"] == rt.sha(PIN)
        and summary["history_sha256"] == rt.sha(reference / "training.jsonl") == replay["history"]
        and replay["counts"]["trajectories"] == 1280
        and replay["checks"]["dr_grpo_limit_max_error"] < 1e-6
        and replay["max_abs_gradient_observations"] == 0.0
        and queue["kind"] == "synthetic_cpu"
        and queue["gpu"] == 0
        and queue["loop_config"] == rt.sha(LOOP)
        and [r["split"] for r in queue["cases"]] == ["train"] * 8 + ["val"]
        and queue["cases"][-1]["rewards"] == [0.0, 0.0, 1.0]
    ):
        raise ValueError("missing or changed M2, CPU transport or paired-schedule evidence")
    return {
        "paired_arm": str(reference),
        "m2_receipt": rt.sha(report),
        "paired_config": rt.sha(reference / "config.yaml"),
        "cpu_queue": rt.sha(m2 / "queue_cpu.json"),
        "cpu_equivalence": rt.sha(reference / "signal_replay.json"),
    }


def compare_runs(reference, proposed):
    first, second = reference.resolve(strict=True), proposed.resolve(strict=True)
    s1, s2 = (read(d / "start.json") for d in (first, second))
    if (
        Path(s2["paired_arm"]) != first
        or s2["paired_config"] != rt.sha(first / "config.yaml")
        or any(
            s1[k] != s2[k] for k in ("model_inventory", "protocol_sha256", "devices", "baseline")
        )
    ):
        raise ValueError("unmatched paired runs")
    config = compare_configs(
        yaml.safe_load((first / "config.yaml").read_text()),
        yaml.safe_load((second / "config.yaml").read_text()),
    )
    init = [read(d / "rollout-0-0.json") for d in (first, second)]
    same = {k: init[0][k] for k in ("a_sha256", "b_sha256", "lora_rank", "a_bytes", "b_bytes")}
    if any(value != init[1][k] for k, value in same.items()):
        raise ValueError("unmatched initial weights")
    x, y = [rows(d / "training.jsonl") for d in (first, second)]
    if (
        len(x) != 80
        or len(y) != 80
        or any(
            (a["step"], a["order"], a["sequences"]) != (b["step"], b["order"], b["sequences"])
            or not (a["effective"] and b["effective"])
            for a, b in zip(x, y, strict=True)
        )
    ):
        raise ValueError("unmatched effective steps or data order")
    return {
        "controls": config,
        "initial": same,
        "training_steps": 80,
        "prompts": sum(len(s["order"]) for s in x),
        "order_sha256": hashlib.sha256(json.dumps([s["order"] for s in x]).encode()).hexdigest(),
        "protocol_sha256": s1["protocol_sha256"],
        "commits": {"2": s1["commit"], "3": s2["commit"]},
    }
