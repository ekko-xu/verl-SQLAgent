"""Read sealed selections and run each frozen engine once, independent of test outcomes."""

import ast
import hashlib
import subprocess
from pathlib import Path

from verl_sqlagent.eval.frozen_run import launch
from verl_sqlagent.eval.panels import PANELS
from verl_sqlagent.eval.schedule import batches
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.metrics import selected

BLOCKS = {
    "3": (["3"], list(PANELS), False, True),
    "2": (["2"], ["test_spider_real"], False, True),
    "base": (["0a", "0b"], ["test_bird"], True, False),
}

FIXED = [
    "arguments",
    "Engine",
    "clean_input",
    "profile",
    "evaluate_output",
    "sample",
    "jobs",
    "resume",
    "batch",
]


def invariant_digest(commit):
    def source(path):
        return subprocess.check_output(
            ["git", "show", f"{commit}:src/verl_sqlagent/{path}.py"], cwd=rt.ROOT
        )

    program = ast.parse(source("eval/frozen_run"))
    names = {el.name: el for el in program.body if getattr(el, "name", None) in FIXED}
    if set(names) != set(FIXED):
        raise ValueError("missing frozen scoring or sampling implementation")
    items = {name: hashlib.sha256(ast.dump(names[name]).encode()).hexdigest() for name in FIXED}
    for module in (
        "m1/frozen",
        "m1/native_loop",
        "env/sqlite_sandbox",
        "tools/sqlite_tool",
        "env/sql_normalize",
        "rewards/verl_reward",
        "rewards/ex_grader",
        "data/prompt_budget",
    ):
        items[module] = hashlib.sha256(source(module)).hexdigest()
    return items


def verified_file(item):
    path = (rt.ROOT / item["file"]).resolve(strict=True)
    if not path.is_relative_to(rt.ROOT / "artifacts") or rt.sha(path) != item["sha256"]:
        raise ValueError("changed input file " + str(path))
    return path


def sealed():
    path = rt.ROOT / "artifacts/m3/statistics.json"
    record = read(path)
    prior = read(verified_file(record["m2"]))
    verified_file(record["protocol"])
    if record["manifest"] != MANIFEST or set(record["arms"]) != {"2", "3"}:
        raise ValueError("unmatched training seal")
    if prior["selection"] not in record["arms"]["2"]["evidence"]:
        raise ValueError("Arm 2 selection changed after M2")
    commits = {r["commit"] for r in prior["inputs"]}
    code = invariant_digest(rt.git())
    for commit in commits:
        other = invariant_digest(commit)
        if code != other:
            raise ValueError(
                "different evaluation code " + ",".join(k for k in code if code[k] != other[k])
            )
    adapters = {}
    for a, model in record["arms"].items():
        d = (rt.ROOT / model["root"]).resolve(strict=True)
        for item in model["evidence"]:
            verified_file(item)
        pick = read(d / "selected.json")
        best = selected(pick["validation"])
        weights, config = verified_file(model["adapter"]), verified_file(model["config"])
        if not (
            model["summary"] == read(d / "summary.json")
            and model["summary"]["effective_steps"] == 80
            and model["summary"]["complete"]
            and pick["arm"] == a
            and pick["step"] == best["step"] == model["summary"]["best_step"]
            and weights.parent
            == config.parent
            == Path(pick["path"])
            == d / "adapters" / f"step_{best['step']:03d}"
        ):
            raise ValueError("missing or changed selected adapter")
        adapters[a] = weights.parent
    return record, prior, adapters, rt.sha(path), code


def block(which, prior=None):
    _, _, adapters, seal, _ = sealed()
    arms, splits, k8, plus = BLOCKS[which]
    print("SEALED EVALUATION", seal, batches(arms, splits, k8, plus), flush=True)
    return launch(arms, splits, k8, adapters.get(which), prior, plus_k8=plus, seal=seal)
