"""Separate Scaled-v2 decisions. Importing this module must not initialize PyTorch."""

import os
import time
from contextlib import contextmanager
from statistics import median

from verl_sqlagent.eval.final_inputs import check_worktree
from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1 import single
from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.m1.gates import approved, read
from verl_sqlagent.persist import PERSIST

ROOT = rt.ROOT / "artifacts/scaled_v2"
TRAIN = ROOT / "train"
EVAL = ROOT / "eval"
MAIN = rt.ROOT / "artifacts/final"
BOUND = rt.TMP / "scaled-inputs"
PROOF = ROOT / "cpu.json"
SEED = 1042
KL = 0.0015
TRAIN_END = 1798510500  # 2026-12-29 10:15 CST
EXTRA_END = 1798517700  # 12:15 CST
SEAL_END = 1798522200  # Original 13:30 CST seal target
# The subsequent extension applies only to evaluation. Training stays closed.
FROZEN_END = 1798524900  # 14:15 CST
STEPS = {8: 80, 4: 100}


def evaluation_window(greedy_end):
    return {
        "greedy_completed_utc_epoch": greedy_end,
        "before_1215_cst": greedy_end < EXTRA_END,
        "original_extra_cutoff": EXTRA_END,
        "evaluation_cutoff": FROZEN_END,
        "extras_eligible": greedy_end < FROZEN_END,
    }


def choose(stats):
    """One authorized use of main test aggregates, outside the training process."""
    cell = stats["greedy"]["test_bird"]["rates"]["all"]
    if cell["n"] != 1534 or cell["databases"] != 11 or stats["manifest"] != MANIFEST:
        raise ValueError("incomplete M4 BIRD comparison")
    bird = {a: cell["correct"][a] for a in ("2", "3")}
    val = {}
    for arm in bird:
        s = stats["m3"]["arms"][arm]["summary"]
        if (
            not s["complete"]
            or s["effective_steps"] != 80
            or not 0 <= bird[arm] <= cell["n"]
            or not 0 <= s["best_val_ex"] <= 1
        ):
            raise ValueError("main arms incomplete")
        val[arm] = s["best_val_ex"]
    key = max(bird, key=lambda a: (bird[a], val[a], a == "2"))
    return {
        "algorithm_arm": key,
        "bird_correct": bird,
        "best_val": val,
        "criterion": "M4 BIRD-dev correct count, then val-200 EX, then Arm 2",
        "selection_exposed": ["test_bird"],
        "weights": "fresh Qwen3-4B-Instruct-2507 with no adapter",
    }


def seal(name=None):
    folder = (PERSIST / ("latest" if name is None else f"snapshots/{name}")).resolve(strict=True)
    if not folder.is_relative_to(PERSIST / "snapshots") or folder.parent != PERSIST / "snapshots":
        raise ValueError("M5 snapshot path")
    receipt = read(folder / "receipt.json")
    release = read(rt.ROOT / "artifacts/release.json")
    if not (
        receipt["label"] == "M5"
        and receipt["snapshot"] == folder.name
        and release["commit"] == receipt["commit"]
        and release["project_idle"]
        and len(release["devices"]) == 3
        and all(map(single.idle, release["devices"]))
    ):
        raise ValueError("require the original M5 idle release")
    files = [
        "artifacts/release.json",
        "artifacts/m3/statistics.json",
        "artifacts/final/SHA256SUMS",
        "artifacts/final/statistics.json",
        "artifacts/final/report.md",
        "data/processed/splits_manifest.json",
    ]
    digests = {}
    for name in files:
        here = rt.ROOT / name
        if here.is_symlink() or rt.sha(here) != rt.sha(folder / name):
            raise ValueError("M5 file changed " + name)
        digests[name] = rt.sha(here)
    return {**receipt, "sums": rt.sha(folder / "SHA256SUMS"), "files": digests}


def contract_path(bs):
    if bs not in STEPS:
        raise ValueError("unapproved batch size")
    return ROOT / f"protocol-bs{bs}.json"


def once(path, value):
    if path.is_symlink():
        raise ValueError("symlink in recorded output")
    if path.exists():
        if read(path) != value:
            raise ValueError(f"immutable result changed: {path}")
    else:
        save(path, value)


def oom_at_first_step(text, step, updated):
    lower = text.lower()
    return (
        step == 1
        and not updated
        and any(
            x in lower
            for x in (
                "torch.outofmemoryerror",
                "hip out of memory",
                "cuda out of memory",
                "hiperroroutofmemory",
                "device out of memory",
                "torch.cuda.outofmemoryerror",
            )
        )
    )


def another_step(history, now):
    """Use the measured cost of this run, plus time for an export and validation if due."""
    last = history[-1]["step"]
    times = [r["wall_s"] for r in history[-8:]]
    if min(times) <= 0:
        raise ValueError("invalid step timing")
    # Favor leaving enough time for the next complete checkpoint near the boundary.
    val = [r["timing"]["testing"] for r in history if "testing" in r["timing"]]
    # The two persistent-disk commits may still be pending when validation ends.
    extra = max(600.0, max(val, default=0) + 160) if (last + 1) % 20 == 0 else 0
    limit = max(1.20 * median(times), max(times)) + extra + 120
    return {
        "step": last,
        "utc_epoch": now,
        "remaining_s": TRAIN_END - now,
        "needed_s": limit,
        "continue": now + limit < TRAIN_END,
    }


def host_check():
    if not rt.SINGLE or rt.ROOT != single.SITE or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("expected assigned SINGLE with device still hidden")
    check_worktree()
    receipt = read(rt.ROOT / "artifacts/m2/recheck.json")
    gates = approved()
    if (
        receipt["manifest_sha256"] != MANIFEST
        or receipt["databases"] != 100
        or receipt["files"] != 117
        or gates["decision"]["start"] != "frozen_base"
    ):
        raise RuntimeError("unverified training data or warmup")
    return gates


@contextmanager
def device(stage, details):
    gates = host_check()
    proof = read(PROOF)
    if proof["m5"] != seal(proof["m5"]["snapshot"]):
        raise RuntimeError("frozen main results changed")
    if stage in ("arm2", "arm3"):
        if time.time() >= TRAIN_END - 300:
            raise TimeoutError("Scaled-v2 training window closed")
        folder = TRAIN
    elif stage == "frozen" and time.time() < FROZEN_END:
        folder = EVAL
    else:
        raise TimeoutError("invalid stage or evaluation cutoff")
    with rt._guarded_run(
        stage,
        {
            **details,
            "gates": gates,
            "stage": stage,
            "project": "scaled_v2",
            "cpu_receipt": rt.sha(PROOF),
        },
        folder,
    ) as run:
        yield run
