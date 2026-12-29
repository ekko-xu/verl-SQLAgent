"""Reuse the frozen M4 model interface, queries, scoring, sampler and retry logic."""

import asyncio
from pathlib import Path

from verl_sqlagent.eval.blocks import invariant_digest, verified_file
from verl_sqlagent.eval.frozen_run import CONCURRENCY, run
from verl_sqlagent.eval.pairing import evidence, fetch_panel
from verl_sqlagent.eval.panels import BASE, PANELS, load, save
from verl_sqlagent.eval.schedule import batches, name
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.metrics import selected
from verl_sqlagent.scaled.plan import EVAL, MAIN, TRAIN, device, evaluation_window


def adapter_selection(train):
    if train.resolve(strict=True).parent != TRAIN:
        raise ValueError("unknown Scaled-v2 training root")
    stats = read(train / "summary.json")
    for item in stats["evidence"]:
        verified_file(item)
    s = read(train / "selected.json")
    pick = selected(stats["validation"])
    adapter = Path(s["path"]).resolve(strict=True)
    if not (
        s["arm"] == stats["arm"]
        and stats["complete"]
        and s["step"] == stats["best_step"] == pick["step"]
        and stats["validation"] == sorted(s["validation"], key=lambda row: row["step"])
        and s["val_ex"] == stats["best_val_ex"] == pick["ex"]
        and adapter == train / "adapters" / f"step_{s['step']:03d}"
        and stats["adapter"] == s["sha256"] == rt.sha(adapter / "adapter_model.safetensors")
        and s["config_sha256"] == rt.sha(adapter / "adapter_config.json")
    ):
        raise ValueError("adapter or selection mismatch")
    return stats, adapter


def protocol(train, draws):
    stats, adapter = adapter_selection(train)
    keys = ["test_bird"] if draws else list(PANELS)
    return {
        "arms": [stats["arm"]],
        "splits": keys,
        "k8": draws,
        "panels": rt.sha(BASE / "index.json"),
        "adapter": str(adapter),
        "concurrency": CONCURRENCY,
        "sampling": "temp0.8/top_p0.95" if draws else "greedy",
        "weights": stats["adapter"],
        "training_seal": rt.sha(train / "summary.json"),
    }


def check_greedy(out, train):
    started = read(out / "start.json")
    receipt = read(out / "complete.json")
    hw = read(out / "hardware.json")
    p = protocol(train, False)
    plan = batches(p["arms"], p["splits"], False)
    if not (
        out.resolve(strict=True).parent == EVAL
        and started["project"] == "scaled_v2"
        and started["protocol"] == p
        and receipt["start"] == rt.sha(out / "start.json")
        and receipt["hardware"] == rt.sha(out / "hardware.json")
        and hw["completed"]
        and [r["file"] for r in receipt["runs"]] == list(map(name, plan))
        and [r["rows"] for r in receipt["runs"]] == [1534, 1034, 508]
        and all(r["sha256"] == rt.sha(out / r["file"]) for r in receipt["runs"])
    ):
        raise ValueError("three complete greedy panels required before extras")
    return evaluation_window(hw["end_time"])["extras_eligible"]


def launch(train, *, greedy=None, prior=None):
    draws = greedy is not None
    if draws and not check_greedy(greedy, train):
        raise TimeoutError("greedy evaluation missed optional K8 cutoff")
    p = protocol(train, draws)
    if invariant_digest(rt.git()) != read(MAIN / "statistics.json")["invariant_code"]:
        raise ValueError("M4 scoring implementation changed")
    if prior:
        previous = read(prior / "start.json")
        if not (
            prior.resolve(strict=True).parent == EVAL
            and previous["protocol"] == p
            and previous["commit"] == rt.git()
        ):
            raise ValueError("incompatible resume directory")
    panels = {k: load(k) for k in p["splits"]}
    plan = batches(p["arms"], p["splits"], draws)
    details = {
        "protocol": p,
        "resume": str(prior) if prior else None,
        "prerequisite": evidence(greedy / "complete.json") if greedy else None,
    }
    with device("frozen", details) as out:
        results = asyncio.run(run(out, p["arms"], panels, plan, Path(p["adapter"]), prior))
    save(
        out / "complete.json",
        {
            "runs": results,
            "start": rt.sha(out / "start.json"),
            "hardware": rt.sha(out / "hardware.json"),
        },
    )
    print("FROZEN COMPLETE", out, flush=True)


def collect(train, out, *, greedy=None):
    draws = greedy is not None
    if draws and not check_greedy(greedy, train):
        raise ValueError("invalid optional evaluation")
    p = protocol(train, draws)
    start = read(out / "start.json")
    base = read(MAIN / "statistics.json")
    if (
        out.resolve(strict=True).parent != EVAL
        or start["protocol"] != p
        or start["project"] != "scaled_v2"
        or start["devices"] != [0]
        or start["prerequisite"] != (evidence(greedy / "complete.json") if greedy else None)
        or start["wall_time"] <= read((greedy or train) / "hardware.json")["end_time"]
        or start["model_inventory"] != base["model_inventory"]
        or invariant_digest(start["commit"]) != base["invariant_code"]
    ):
        raise ValueError("Scaled-v2 frozen identity changed")
    panels, receipts = {}, []
    for key in p["splits"]:
        panels[key], source = fetch_panel(out, p["arms"][0], key, k8=draws, adapter=p["weights"])
        receipts.append(source)
    return panels, receipts
