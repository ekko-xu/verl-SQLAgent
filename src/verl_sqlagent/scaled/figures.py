"""Five-arm uncertainty and the add-on training history, drawn only from saved numbers."""

from verl_sqlagent.eval.figures import ci, percent_axis
from verl_sqlagent.eval.graphics import ARM, INK, LIGHT, QUIET, SOFT, Canvas
from verl_sqlagent.eval.tables import DEFAULT, NAMES
from verl_sqlagent.m1.runtime import sha

PLOTS = ("comparison", "training")


def compare(data, meta, *, scale=2):
    c = Canvas(
        "V2.1",
        "Frozen execution accuracy across five policies",
        "BIRD-dev informed algorithm choice for Scaled-v2. Points show EX with 95% intervals from 20,000 paired database resamples.",
        990,
        meta,
        scale=scale,
    )
    c.legend((*DEFAULT, "v2"), 199)
    left, right = 329, 873
    percent_axis(c, left, right, 255, 832)
    winner = data["training"]["arm"]
    c.text(48, 242, "Data and model", 17, QUIET, True)
    c.text(1010, 242, "EX (%)", 17, QUIET, True, "end")
    c.text(1245, 242, "95% interval (%)", 17, QUIET, True, "middle")
    names = ("Single turn", "Multi-turn", "Trajectory GRPO", "Turn credit", "Scaled-v2")
    for i, (k, title) in enumerate(NAMES.items()):
        y = 266 + 194 * i
        block = data["greedy"][k]["rates"]["all"]
        z = block["intervals"]
        c.rect(45, y, 1390, 33, SOFT)
        c.text(53, y + 23, f"{title}  /  {block['n']:,} questions", 18, INK, True)
        delta = z["v2-" + winner]
        lo, hi = delta["ci95"]
        c.text(
            1421,
            y + 23,
            f"v2 minus Arm {winner}    {100 * delta['estimate']:+.2f} pp    [{100 * lo:+.2f}, {100 * hi:+.2f}]",
            17,
            INK,
            True,
            "end",
            limit=660,
        )
        for j, a in enumerate((*DEFAULT, "v2")):
            v = y + 51 + 29 * j
            c.text(68, v + 6, names[j], 17, ARM[a], a == "v2", limit=230)
            ci(c, z[a], left, right, v, ARM[a])
            c.text(1010, v + 6, f"{100 * z[a]['estimate']:.2f}", 17, ARM[a], True, "end")
            lo, hi = z[a]["ci95"]
            c.text(1245, v + 6, f"[{100 * lo:.2f}, {100 * hi:.2f}]", 17, ARM[a], False, "middle")
    c.text(
        50,
        886,
        "BIRD-dev uses 11 databases. Spider-dev and Spider-Realistic share databases. All three use SQLite result-set matching.",
        17,
        QUIET,
        limit=1380,
    )
    return c


def dynamic(data, meta, *, scale=2):
    s = data["training"]
    history = data["series"]
    c = Canvas(
        "V2.2",
        "Scaled-v2 training and validation",
        f"Batch {s['batch']} x G8   /   Seed {s['seed']}   /   {s['steps']} of {s['planned_steps']} updates   /   Highest validation EX at step {s['best_step']}.",
        960,
        meta,
        scale=scale,
    )
    panels = [
        ("Held-out validation EX (%)", "val_ex", 100),
        ("Groups with reward spread", "active_groups", 1),
        ("Zero-variance groups (%)", "zero_var_group_ratio", 100),
        ("Mean absolute log-probability gap", "delta", 1),
        ("Observation tokens", "observation_tokens", 1),
        ("Step duration (s)", "wall_s", 1),
    ]
    for i, (title, k, factor) in enumerate(panels):
        left = 120 + 704 * (i % 2)
        right = left + 573
        top = 236 + 219 * (i // 2)
        bottom = top + 113
        points = [(r["step"], r[k] * factor) for r in history if r[k] is not None]
        if k == "active_groups":
            end = s["batch"]
        elif k == "zero_var_group_ratio":
            end = 100
        else:
            end = max(y for _, y in points) * 1.12 or 1
        precision = 5 if k == "delta" else 0
        c.text(left - 66, top - 30, title, 19, INK, True, limit=465)
        for scalar in [0, 0.5, 1]:
            value = end * scalar
            y = bottom - (bottom - top) * scalar
            c.line(left, y, right, y, LIGHT)
            c.text(left - 9, y + 5, f"{value:.{precision}f}", 15, QUIET, False, "end")

        def xpos(n, left=left, right=right):
            return left + (right - left) * (n - 1) / (s["steps"] - 1)

        for n in [1, *range(20, s["steps"] + 1, 20)]:
            c.text(xpos(n), bottom + 23, n, 15, QUIET, False, "middle")
        curve = [(xpos(n), bottom - (bottom - top) * y / end) for n, y in points]
        if len(curve) > 1:
            c.path(curve, ARM["v2"], 2)
        if k == "val_ex":
            for (x, y), (n, val) in zip(curve, points, strict=True):
                color = ARM["2"] if n == s["best_step"] else ARM["v2"]
                c.dot(x, y, 5, color)
                c.text(x, y - 10, f"{val:.1f}", 15, color, True, "middle")
    c.text(
        50,
        864,
        "Horizontal axis shows completed updates. Validation uses the same 200 held-out questions every 20 steps. All observation gradients were zero.",
        16,
        QUIET,
        limit=1384,
    )
    return c


def figures(data, path, dest):
    meta = {k: data[k] for k in ("git", "hardware", "manifest")}
    s = data["training"]
    meta.update(
        experiment="Scaled-v2 follow-up",
        statistics_sha256=sha(path),
        inputs={v["file"]: v["sha256"] for v in data["inputs"]},
        commits={a: v["commit"] for a, v in data["main_training"].items()} | {"v2": s["commit"]},
        updates={a: v["effective_steps"] for a, v in data["main_training"].items()}
        | {"v2": s["effective_steps"]},
    )
    meta["footer"] = (
        f"{meta['hardware']}   /   Updates 2, 3, v2: {meta['updates']['2']}, {meta['updates']['3']}, {s['effective_steps']}     "
        f"Git {meta['git'][:12]}     Data {meta['manifest'][:12]}     Statistics {meta['statistics_sha256'][:12]}"
    )
    dest.mkdir()
    for tag, f in zip(PLOTS, (compare, dynamic), strict=True):
        f(data, meta).save(dest / tag)
    return meta
