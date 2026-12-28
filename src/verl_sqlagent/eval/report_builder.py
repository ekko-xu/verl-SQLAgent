"""M0 only. Summarize synthetic rollouts without filling in missing training metrics."""

import hashlib
import json
import os
import platform
from html import escape
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from .error_recovery import recovery_matrix
from .evaluate import group_candidates, sampling_metrics
from .stats import paired_cluster_bootstrap

LABEL = "[CPU SMOKE ONLY - NOT REAL BENCHMARK]"


def _pct(value):
    return "N/A" if value is None else f"{value:.1%}"


def _audit(records):
    non_empty = [row["ex"] for row in records if not row["is_empty_gold"]]
    paired = [row for row in records if row.get("counterfactual_ex") is not None]
    if any(row["counterfactual_ex"] not in (0, 1) for row in paired):
        raise ValueError("counterfactual_ex must be binary or None")
    passed = [row["counterfactual_ex"] for row in paired if row["ex"]]
    return {
        "empty_gold_ratio": 1 - len(non_empty) / len(records),
        "non_empty_n": len(non_empty),
        "non_empty_ex": mean(non_empty) if non_empty else None,
        "counterfactual_n": len(paired),
        "counterfactual_ex": mean(row["counterfactual_ex"] for row in paired) if paired else None,
        "original_pass_n": len(passed),
        "retained_pass_n": sum(passed),
        "retention": mean(passed) if passed else None,
    }


def _source(path, out):
    return {
        "path": os.path.relpath(path, out),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def _chart(base, title, rows, provenance):
    """Use the same row layout for static SVG and PNG. Rates share a 0–100% scale."""
    width, height = 1080, 220 + 60 * len(rows)
    bitmap = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(bitmap)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f"<title>{LABEL} {escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    ink, muted, accent = "#132E4C", "#485E72", "#006C71"

    def text(x, y, value, size, color=ink):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), value, fill=color, font=font)
        svg.append(
            f'<text x="{x}" y="{y + size}" font-family="DejaVu Sans, sans-serif" '
            f'font-size="{size}" fill="{color}">{escape(value)}</text>'
        )

    def bar(y, length, color):
        if length > 0:
            draw.rectangle((340, y, 339 + length, y + 19), fill=color)
            svg.append(f'<rect x="340" y="{y}" width="{length}" height="20" fill="{color}"/>')

    text(40, 22, LABEL, 17, "#9E411D")
    text(40, 54, title, 30)
    for i, (name, value) in enumerate(rows):
        y = 125 + 60 * i
        text(40, y, name, 20)
        bar(y + 3, 590, "#E5EDF1")
        if value is not None:
            bar(y + 3, round(value * 590), accent)
        text(954, y, _pct(value), 20, ink if value is not None else muted)
    text(40, height - 82, f"CPU: {provenance['cpu']}    |    Training updates: 0", 14, muted)
    text(40, height - 58, f"Git: {provenance['git_commit']}", 14, muted)
    text(40, height - 34, f"Manifest SHA-256: {provenance['manifest']['sha256']}", 14, muted)
    bitmap.save(base.with_suffix(".png"))
    base.with_suffix(".svg").write_text("\n".join([*svg, "</svg>"]), encoding="utf-8")


def _charts(sampling, recovery, audit):
    k = sampling["k"]
    return {
        "01_paired": (
            "First answer accuracy on the same questions",
            [
                ("Baseline", sampling["baseline_ex"]),
                ("Mock rollout", sampling["first_ex"]),
            ],
        ),
        "02_sampling": (
            f"Sampling and execution voting  /  K = {k}",
            [
                ("Pass@1", sampling["pass_at_1"]),
                (f"Pass@{k}", sampling["pass_at_k"]),
                (f"Execution vote@{k}", sampling["vote_at_k"]),
            ],
        ),
        "03_recovery": (
            "Final accuracy by first tool status",
            [
                (f"{state}  (n={counts['total']})", counts["pass_rate"])
                for state, counts in recovery["matrix"].items()
            ],
        ),
        "04_audit": (
            "Empty answers and row perturbation",
            [
                ("Empty gold share", audit["empty_gold_ratio"]),
                ("Non-empty gold EX", audit["non_empty_ex"]),
                ("Perturbed EX", audit["counterfactual_ex"]),
                ("Pass retention", audit["retention"]),
            ],
        ),
    }


def _markdown(stats, charts):
    s, r, a = stats["sampling"], stats["recovery"], stats["audit"]
    b, p = stats["bootstrap"], stats["provenance"]
    lo, hi = b["ci95"]
    lines = [
        f"# {LABEL}",
        "",
        f"本次只检查离线流程。{b['clusters']} 个合成数据库共 {b['questions']} 题，"
        f"每题 {s['k']} 条模拟轨迹。没有运行真实模型，不能据此判断训练效果。",
        "",
        "## 首个答案与采样",
        "",
        f"按执行结果集合判断答案是否正确（EX）。模拟基线正确率为 {_pct(s['baseline_ex'])}，"
        f"多轮模拟首答正确率为 {_pct(s['first_ex'])}，相差 {b['estimate'] * 100:+.2f} 个百分点。"
        f"95% 区间为 [{lo * 100:+.2f}, {hi * 100:+.2f}] 个百分点。",
        f"每题配对后在各层内整库有放回抽样 {b['n_boot']:,} 次，随机种子为 {b['seed']}。"
        "区间只用于检查计算过程。",
        "",
        f"随机选一条的平均通过率为 {_pct(s['pass_at_1'])}，"
        f"{s['k']} 条中至少一次通过的题目占 {_pct(s['pass_at_k'])}，"
        f"按执行结果投票的正确率为 {_pct(s['vote_at_k'])}。"
        "投票忽略执行失败的候选，平票取最早出现的结果，全部失败计错。",
        "",
        "## 第一轮工具状态与最终答案",
        "",
        "| 首次状态 | 通过 | 失败 | 通过率 |",
        "| --- | ---: | ---: | ---: |",
        *[
            f"| {state} | {row['pass']} | {row['fail']} | {_pct(row['pass_rate'])} |"
            for state, row in r["matrix"].items()
        ],
        "",
        f"在调用过工具的 {r['with_tool']} 条轨迹中，首轮报错率为 {_pct(r['first_error_rate'])}，"
        f"空结果率为 {_pct(r['first_empty_rate'])}。全部 {r['trajectories']} 条轨迹平均"
        f" {r['mean_turns']:.2f} 轮，重复查询占 {_pct(r['repeat_rate'])}"
        f"（{r['repeats']}/{r['tool_calls']}）。",
        "",
        "## 空集与行扰动检查",
        "",
        f"标准答案为空集的比例为 {_pct(a['empty_gold_ratio'])}，"
        f"其余 {a['non_empty_n']} 条轨迹正确率为 {_pct(a['non_empty_ex'])}。"
        f"共复查 {a['counterfactual_n']} 条轨迹，改变部分数据行后的正确率为"
        f" {_pct(a['counterfactual_ex'])}。原先通过的 {a['original_pass_n']} 条中，"
        f"{a['retained_pass_n']} 条仍通过。没有可用分母时图表标为 N/A。",
        "",
        "## 复核依据",
        "",
        f"- CPU 为 {p['cpu']}，Git 提交为 `{p['git_commit']}`。",
        f"- 切分清单为 `{p['manifest']['path']}`，SHA-256 为 `{p['manifest']['sha256']}`。",
        f"- 轨迹为 `{p['rollouts']['path']}`，SHA-256 为 `{p['rollouts']['sha256']}`。",
        "- 训练更新 0 步。训练零方差组占比、采样与训练对数概率差、峰值显存均为 N/A。",
        "- 分项数字与离线诊断见 [statistics.json](statistics.json)。",
        "",
        *[f"![{title}]({name}.svg)\n" for name, (title, _) in charts.items()],
    ]
    return "\n".join(lines) + "\n"


def build_smoke_report(
    out, records, *, seed=42, n_boot=20_000, manifest_path=None, diagnostics=None
):
    """Persist the exact ordered candidate data underlying every mock comparison."""
    records = list(records)
    groups = group_candidates(records)
    bootstrap = paired_cluster_bootstrap([g[0] for g in groups], seed=seed, n_boot=n_boot)
    sampling = sampling_metrics(groups)
    recovery = recovery_matrix(records)
    audit = _audit(records)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path(manifest_path) if manifest_path else out / "splits_manifest.json"
    raw = out / "mock_rollouts.jsonl"
    with raw.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    provenance = {
        "cpu": _cpu_name(),
        "git_commit": (diagnostics or {}).get("git_commit", "N/A"),
        "manifest": _source(manifest, out),
        "rollouts": _source(raw, out),
    }
    stats = {
        "label": LABEL,
        "provenance": provenance,
        "bootstrap": bootstrap,
        "sampling": sampling,
        "recovery": recovery,
        "audit": audit,
        "diagnostics": diagnostics or {},
        "training": {
            "effective_updates": 0,
            "zero_var_group_ratio": "N/A",
            "mean_abs_logp_gap": "N/A",
            "peak_gpu_memory": "N/A",
        },
    }
    charts = _charts(sampling, recovery, audit)
    for name, (title, rows) in charts.items():
        _chart(out / name, title, rows, provenance)
    (out / "statistics.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(_markdown(stats, charts), encoding="utf-8")
    return stats
