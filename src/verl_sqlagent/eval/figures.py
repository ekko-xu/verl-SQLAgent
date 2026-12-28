"""Four deterministic displays. Every point comes from the sealed statistics JSON."""

import math
from statistics import fmean

from verl_sqlagent.eval.graphics import ARM, INK, LIGHT, QUIET, SOFT, TEAL, VIOLET, Canvas
from verl_sqlagent.eval.tables import DEFAULT
from verl_sqlagent.m1.runtime import sha

PLOTS = ("01_execution", "02_sampling", "03_recovery", "04_training")


def percent_axis(c, x0, x1, top, bottom):
    for pct in range(0, 101, 20):
        x = x0 + (x1 - x0) * pct / 100
        c.line(x, top, x, bottom, LIGHT)
        c.text(x, top - 11, f"{pct}", 15, QUIET, False, "middle")


def ci(c, item, x0, x1, y, color):
    if item["estimate"] is None:
        c.text((x0 + x1) / 2, y + 5, "N/A", 15, QUIET, False, "middle")
        return
    lo, hi = item["ci95"]
    positions = [x0 + (x1 - x0) * p for p in (lo, item["estimate"], hi)]
    c.whisker(*positions, y, color)


def execution(data, meta, scale):
    c = Canvas(
        "01",
        "Execution accuracy across held-out databases",
        "Greedy EX (%) on all questions. Whiskers show 95% intervals from 20,000 paired database resamples.",
        990,
        meta,
        scale=scale,
    )
    c.legend(DEFAULT, 202)
    datasets = [
        ("test_bird", "all", "BIRD-dev"),
        ("test_spider", "all", "Spider-dev"),
        ("test_spider_real", "all", "Spider-Realistic"),
        ("test_bird", "simple", "BIRD  /  Simple"),
        ("test_bird", "moderate", "BIRD  /  Moderate"),
        ("test_bird", "challenging", "BIRD  /  Challenging"),
    ]
    rows = [(label, data["greedy"][split]["rates"][sub]) for split, sub, label in datasets]
    x0, x1 = 306, 917
    top = 274
    for i in [0, 2, 4]:
        c.rect(45, top + 104 * i, 1390, 103, SOFT)
    c.text(50, 253, "Cohort", 17, QUIET, True)
    c.text(1025, 253, "EX (%)", 17, QUIET, True, "end")
    c.text(1247, 227, "Arm 3 minus Arm 2", 18, INK, True, "middle")
    c.text(1247, 252, "Percentage points  ·  95% CI", 16, QUIET, False, "middle")
    percent_axis(c, x0, x1, top - 9, top + 104 * 6 - 1)
    c.line(1063, 222, 1063, top + 104 * 6, LIGHT)
    bound = max([5] + [abs(v) * 100 for _, rec in rows for v in rec["intervals"]["3-2"]["ci95"]])
    limit = math.ceil(bound / 5) * 5
    for i, (label, rec) in enumerate(rows):
        y = top + i * 104
        c.text(58, y + 44, label, 19, INK, True, limit=235)
        c.text(
            58, y + 72, f"{rec['n']:,} questions  ·  {rec['databases']} DBs", 16, QUIET, limit=230
        )
        vals = rec["intervals"]
        for j, a in enumerate(DEFAULT):
            point = vals[a]
            v = y + 18 + j * 23
            ci(c, point, x0, x1, v, ARM[a])
            c.text(1024, v + 6, f"{100 * point['estimate']:.1f}", 17, ARM[a], True, "end")
        m = vals["3-2"]
        lo, hi = m["ci95"]
        color = ARM["3"] if lo > 0 else ARM["2"] if hi < 0 else QUIET
        c.line(1107, y + 68, 1387, y + 68, LIGHT)
        c.line(1247, y + 54, 1247, y + 82, QUIET)
        c.whisker(*(1247 + 137 * 100 * f / limit for f in (lo, m["estimate"], hi)), y + 68, color)
        c.text(
            1247,
            y + 35,
            f"{m['estimate'] * 100:+.2f}  [{lo * 100:+.2f}, {hi * 100:+.2f}]",
            18,
            color,
            True,
            "middle",
            limit=347,
        )
    c.text(1107, 919, f"-{limit}", 14, QUIET, False, "middle")
    c.text(1247, 919, "0", 14, QUIET, False, "middle")
    c.text(1387, 919, f"+{limit}", 14, QUIET, False, "middle")
    return c


def sampling(data, meta, scale):
    z = data["sampling"]
    c = Canvas(
        "02",
        "What eight samples add",
        f"BIRD-dev  ·  {z['panel']['n']} fixed questions, 8 draws each. Pass@8 counts any correct query. Voting uses execution results alone.",
        900,
        meta,
        scale=scale,
    )
    keys = ["pass1", "vote8", "pass8"]
    labels = ["Pass@1", "Vote@8", "Pass@8"]
    colors = [QUIET, TEAL, VIOLET]
    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        c.dot(58 + 183 * i, 197, 6, color)
        c.text(74 + 183 * i, 203, label, 18, color, True)
    x0, x1 = 347, 916
    top = 280
    for i in (0, 2):
        c.rect(45, top + i * 126, 1390, 125, SOFT)
    from verl_sqlagent.eval.graphics import LABEL

    c.text(53, 255, "Policy", 17, QUIET, True)
    c.text(1035, 255, "Rate (%)", 17, QUIET, True, "end")
    c.text(1249, 234, "Gain over Pass@1", 18, INK, True, "middle")
    c.text(1249, 258, "Percentage points  ·  95% CI", 16, QUIET, False, "middle")
    c.line(1068, 229, 1068, 784, LIGHT)
    percent_axis(c, x0, x1, top - 10, top + 126 * 4)
    for i, a in enumerate(DEFAULT):
        y = top + i * 126
        c.text(55, y + 57, LABEL[a], 19, INK, True)
        n = z["counts"][a]
        c.text(55, y + 85, f"{n['ties']} ties  ·  {n['no_vote']} without a vote", 16, QUIET)
        for j, (key, color) in enumerate(zip(keys, colors, strict=True)):
            m = z["metrics"][key]["intervals"][a]
            h = y + 30 + 33 * j
            ci(c, m, x0, x1, h, color)
            c.text(1035, h + 6, f"{100 * m['estimate']:.2f}", 18, color, True, "end")
            if j:
                change = z["within_arm"][a]["intervals"][key + "-pass1"]
                lo, hi = change["ci95"]
                c.text(
                    1249,
                    h + 6,
                    f"{change['estimate'] * 100:+.2f}  [{lo * 100:+.2f}, {hi * 100:+.2f}]",
                    18,
                    color,
                    True,
                    "middle",
                )
    c.text(
        51,
        816,
        "Whiskers show paired 95% intervals. Ties use the earliest draw. A question with no successful execution counts as a missed vote.",
        16,
        QUIET,
    )
    return c


def recovery(data, meta, scale):
    c = Canvas(
        "03",
        "Tool feedback and robustness to changed rows",
        "BIRD-dev  ·  The top panel groups final outcomes by the first tool response. The lower panel reuses frozen SQL on altered data.",
        1014,
        meta,
        scale=scale,
    )
    from verl_sqlagent.eval.graphics import LABEL

    z = data["behavior"]["test_bird"]
    c.text(49, 206, "A    Final EX within each first-response group", 23, INK, True)
    states = ["ERROR", "EMPTY RESULT", "OK", "NO TOOL"]
    offsets = [433, 716, 1000, 1283]
    for x, h in zip(
        offsets, ["SQL error", "Empty result", "Rows returned", "No tool"], strict=True
    ):
        c.text(x, 253, h, 18, QUIET, True, "middle")
    for i, a in enumerate(DEFAULT):
        y = 273 + 66 * i
        c.text(52, y + 36, LABEL[a], 18, ARM[a], True)
        for x, state in zip(offsets, states, strict=True):
            group = z["arms"][a]["matrix"][state]
            p = group["pass_rate"]
            light = (
                SOFT
                if p is None
                else (
                    "#" + "".join(f"{int(246 - (246 - v) * p * 0.8):02x}" for v in (85, 183, 177))
                )
            )
            c.rect(x - 137, y, 274, 60, light)
            if p is None:
                c.text(x, y + 36, "N/A", 18, QUIET, False, "middle")
            else:
                c.text(x - 27, y + 36, f"{100 * p:.1f}%", 20, INK, True, "end")
                c.text(x - 8, y + 36, f"{group['pass']} / {group['total']}", 17, INK)
    c.text(
        51,
        568,
        "Each cell shows the pass rate and the number correct out of the questions in that group. N/A indicates no observations.",
        16,
        QUIET,
    )
    c.line(48, 595, 1432, 595, LIGHT)
    audit = data["audit"]
    c.text(
        49,
        640,
        "B    How often a correct SQL prediction stays correct after resampling",
        23,
        INK,
        True,
    )
    c.text(
        51,
        678,
        f"Of {audit['n']} questions, {audit['evaluable']} have executable gold queries on both databases. The gold result changed on {audit['changed']}.",
        17,
        QUIET,
    )
    for j, (key, title) in enumerate(
        [
            ("retention", "All comparable questions"),
            ("on_changed_retention", "Changed gold result only"),
        ]
    ):
        left = 315 + j * 570
        c.text(left, 725, title, 18, INK, True)
        c.line(left, 739, left + 536, 739, LIGHT)
        for i, a in enumerate(DEFAULT):
            y = 769 + i * 39
            if not j:
                c.text(52, y + 5, LABEL[a], 17, ARM[a], True)
            row = audit["metrics"][key]["intervals"][a]
            q = row["estimate"]
            c.line(left, y, left + 308, y, LIGHT)
            ci(c, row, left, left + 308, y, ARM[a])
            msg = (
                f"{q:.1%}  ({int(row['numerator'])}/{int(row['denominator'])})"
                if q is not None
                else "N/A"
            )
            c.text(left + 533, y + 6, msg, 17, INK, False, "end", limit=205)
    c.text(
        51,
        929,
        "Retention scale from 0 to 100%. Whiskers show paired 95% intervals. A failed retest alone does not establish cheating.",
        15,
        QUIET,
    )
    return c


def training(data, meta, scale):
    c = Canvas(
        "04",
        "Training dynamics and hardware checks",
        "Only the 200-question validation split selects adapters. The two runs share a seed, training prompts, order and update budget.",
        1100,
        meta,
        scale=scale,
    )
    c.legend(("2", "3"), 202)
    c.text(
        1408,
        202,
        "Validation at each checkpoint  ·  Other lines show 5-step trailing means",
        16,
        QUIET,
        False,
        "end",
    )
    entries = [
        ("val", "Validation EX (%)", 100),
        ("mean_turns", "Assistant turns", 1),
        ("format", "Valid format (%)", 100),
        ("zero_var_group_ratio", "Equal terminal reward (%)", 100),
        ("entropy", "Policy entropy", 1),
        ("delta", "Mean absolute logp difference", 1),
        ("wall_s", "Seconds per update", 1),
        ("allocated_gib", "PyTorch allocated (GiB)", 1),
        ("window_peak_mib", "Card peak by step (GiB)", 1 / 1024),
    ]
    for j, (key, title, mul) in enumerate(entries):
        left = 48 + j % 3 * 472
        y = 245 + (j // 3) * 252
        x0, x1 = left + 88, left + 432
        y0, y1 = y + 44, y + 197
        c.text(left, y + 6, title, 18, INK, True, limit=438)
        pairs = {}
        for a in ("2", "3"):
            if key == "val":
                v = data["m3"]["arms"][a]["summary"]["validation"]
                pairs[a] = [(m["step"], 100 * m["ex"]) for m in v]
            else:
                raw = data["series"][a]
                pairs[a] = [
                    (
                        t["step"],
                        mul
                        * fmean(s[key] for s in raw[max(0, i - 4) : i + 1] if s[key] is not None),
                    )
                    for i, t in enumerate(raw)
                    if t[key] is not None
                ]
        values = [v for curve in pairs.values() for _, v in curve]
        low, high = min(values), max(values)
        if key == "delta":
            low, high = min(low, 0.015), max(0.015, high)
        pad = max(0.00001, 0.10 * (high - low), 0.03 * abs(high))
        low, high = max(0, low - pad), high + pad
        if mul == 100:
            high = min(100, high)
        if key == "zero_var_group_ratio":
            low, high = 0, 100

        def px(step, start=x0, end=x1):
            return start + step * (end - start) / 80

        def py(v, start=y0, end=y1, lo=low, hi=high):
            return start + (hi - v) * (end - start) / (hi - lo)

        for value in (high, (low + high) / 2, low):
            c.line(x0, py(value), x1, py(value), LIGHT)
            precision = 4 if key in ["delta", "entropy"] else (2 if high - low < 2 else 1)
            c.text(x0 - 10, py(value) + 5, f"{value:.{precision}f}", 14, QUIET, False, "end")
        for step in (0, 20, 40, 60, 80):
            c.text(px(step), y1 + 22, str(step), 14, QUIET, False, "middle")
        if key == "delta":
            for offset in range(0, 340, 13):
                c.line(x0 + offset, py(0.015), x0 + offset + 6, py(0.015), QUIET, 1.2)
        for a, curve in pairs.items():
            line = [(px(step), py(v)) for step, v in curve]
            c.path(line, ARM[a], 2.5)
            if key == "val":
                for x, h in line:
                    c.dot(x, h, 6 if a == "2" else 4.5, ARM[a])
            else:
                c.dot(*line[-1], 3, ARM[a])
    c.text(
        48,
        1010,
        "Horizontal axes show optimizer steps. Card peaks use sampled step windows. The dashed line marks 0.015. Validation time is excluded from update time.",
        15,
        QUIET,
        limit=1381,
    )
    return c


def figures(data, path, out, *, scale=2):
    arms = data["m3"]["arms"]
    steps = {a: m["summary"]["effective_steps"] for a, m in arms.items()}
    commits = {a: m["summary"]["commit"] for a, m in arms.items()}
    meta = {
        "experiment": data["kind"].replace("_", " "),
        "hardware": data["hardware"],
        "commits": commits,
        "updates": steps,
        "git": data["git"],
        "manifest": data["manifest"],
        "statistics_sha256": sha(path),
        "inputs": {v["file"]: v["sha256"] for v in data["inputs"]},
    }
    meta["footer"] = (
        f"{meta['hardware']}   /   Updates  2: {steps['2']}   3: {steps['3']}     "
        f"Git {meta['git'][:12]}     Data {meta['manifest'][:12]}     Statistics {meta['statistics_sha256'][:12]}"
    )
    out.mkdir(exist_ok=True, parents=True)
    for tag, func in zip(PLOTS, [execution, sampling, recovery, training], strict=True):
        func(data, meta, scale).save(out / tag)
    return meta
