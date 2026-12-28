"""Build a self-contained numerical report from completed, sealed runs, on CPU."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image

from verl_sqlagent.eval import tables
from verl_sqlagent.eval.figures import PLOTS, figures
from verl_sqlagent.eval.final_inputs import OUT, check_worktree, runs
from verl_sqlagent.eval.final_metrics import behavior, sampling
from verl_sqlagent.eval.pairing import compare
from verl_sqlagent.eval.panels import save
from verl_sqlagent.eval.row_audit import score_audit
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.feedback import describe_feedback


def reproduced(main, old):
    """Require equality of all common, previously published comparison cells."""
    for split, panel in old["panels"].items():
        for subset, ref in panel["rates"].items():
            actual = main[split]["rates"][subset]
            if (ref["n"], ref["databases"]) != (actual["n"], actual["databases"]):
                raise ValueError("M2 denominator disagreement")
            for k in ("correct", "intervals"):
                if any(actual[k][a] != v for a, v in ref[k].items()):
                    raise ValueError("M2 aggregate changed in " + split + "/" + subset + "/" + k)


def summarize(base, arm2, arm3):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU finalization only")
    check_worktree()
    rt.check_space(200_000_000)
    stamp = time.time()
    data, greedy, draws, prior = runs(base, arm2, arm3)
    data["greedy"] = {k: compare(d, k) for k, d in greedy.items()}
    reproduced(data["greedy"], prior)
    data["behavior"] = {k: behavior(d) for k, d in greedy.items()}
    data["sampling"] = sampling(draws, greedy["test_bird"])
    data["audit"] = score_audit(greedy["test_bird"], data["inputs"])
    data["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: UP017
    data["report_cpu_wall_s"] = time.time() - stamp
    return data


def overview(data):
    result = ["# verl-SQLAgent 主线冻结结果", ""]
    bird = data["greedy"]["test_bird"]["rates"]["all"]["intervals"]
    result.extend(
        [
            f"BIRD-dev 上，单轮底座 0a 为 {bird['0a']['estimate']:.2%}，多轮底座 0b 为 {bird['0b']['estimate']:.2%}，"
            f"整轨训练 2 为 {bird['2']['estimate']:.2%}，轮级训练 3 为 {bird['3']['estimate']:.2%}。",
            "",
            f"整轨训练相对多轮底座变化 {tables.diff_text(bird['2-0b'])}。"
            f"轮级训练相对整轨训练变化 {tables.diff_text(bird['3-2'])}。"
            "两种训练只各运行一个种子，轮级优势和空轮过滤作为一组改动，无法单独估计每项改动的效果。",
            "",
        ]
    )
    for key in ("test_spider", "test_spider_real"):
        s = data["greedy"][key]["rates"]["all"]["intervals"]
        result.append(
            f"{tables.NAMES[key]} 上，轮级训练对整轨训练为 {tables.diff_text(s['3-2'])}。"
            f"相对单轮底座，整轨训练和轮级训练分别变化 {s['2-0a']['estimate'] * 100:+.2f} 和 "
            f"{s['3-0a']['estimate'] * 100:+.2f} 个百分点。"
        )
        result.append("")
    result += [
        "两种训练均从冻结的 Qwen3-4B-Instruct-2507 开始。0a 直接提交，0b、2 和 3 最多有五轮作答和四次工具调用。"
        "两臂都按 val-200 的贪心执行正确率独立选点，同分取早。三套测试题没有用于这四个臂的训练、调参或选点。"
        "环境未提供可用的 DeepSeek 凭据，轻量监督训练 1 及其后续训练 4 均记为 N/A。",
        "",
    ]
    return result


def train(data):
    result = ["## 训练动态与工程检查", ""]
    z = data["m3"]
    pair = z["matched"]
    result += [
        f"硬件为 {data['hardware']}。两种算法共用 {pair['controls']['identical_fields']} 项配置、相同初始矩阵、相同的题序和种子 42。"
        f"从 BIRD-train 的 60 个库、5,834 道合格题中打乱取前 {pair['prompts']} 道。每步 2 题，每题 8 条轨迹。"
        "每步训练既要有非零梯度，也要在推理引擎读到变化后的权重，才计入有效更新。",
        "",
    ]
    validation = []
    first = []
    health = []
    for a, m in z["arms"].items():
        s, h = m["summary"], m["health"]
        q = h["reward_categories"]
        validation.append(
            [
                a,
                *(f"{t['correct']}/{t['n']}" for t in s["validation"]),
                s["best_step"],
                tables.rate(s["best_val_ex"]),
            ]
        )
        first.append(
            [
                a,
                f"{s['effective_steps']}/{s['steps']}",
                s["num_sequences"],
                q["mixed_ex"],
                q["format_only"],
                f"{s['active_groups']}/{s['groups']}",
                tables.rate(s["zero_var_group_ratio"]),
                len(h["steps_no_reward_spread"]),
                f"{s['entropy']:.4f}",
            ]
        )
        health.append(
            [
                a,
                f"{s['mean_abs_logp_delta']:.6f}",
                s["observation_tokens"],
                s["max_masked_gradient"],
                f"{s['allocated_gib']:.2f} / {s['reserved_gib']:.2f}",
                s["peak_mib"],
                f"{s['wall_s']:.1f}",
                f"{s['duration_s'] / 3600:.2f}",
                f"{h['all']['mean_sampled_busy_pct']:.1f}%",
            ]
        )
    result += tables.table(
        ["臂", "验证步 20", "步 40", "步 60", "步 80", "选中步", "选中验证 EX"], validation
    )
    result += tables.table(
        [
            "臂",
            "有效更新",
            "轨迹",
            "有对有错组",
            "仅格式差异组",
            "有奖励差异组",
            "无差异组比例",
            "全无差异步",
            "平均策略熵",
        ],
        first,
    )
    result += [
        "终局奖励有差异的组包含执行结果不同的组和仅有格式罚分差异的组。即使同题终局奖励相同，KL 正则项、优化器动量或轮级优势仍可能改变权重。",
        "",
    ]
    result += tables.table(
        [
            "臂",
            "logp 绝对差均值",
            "观察 token",
            "观察梯度最大值",
            "Torch 分配 / 预留峰值 GiB",
            "整卡峰值 MiB",
            "平均秒/步",
            "总小时",
            "整程利用率",
        ],
        health,
    )
    c = z["arms"]["3"]["credit"]
    result += [
        "logp 差按助手 token 加权。单步时间含权重同步，验证和启动耗时计入总时长。整卡利用率取设备采样均值，采样间隙未补值。"
        "观察梯度指损失对观察 token 对数概率的直接梯度。观察仍属于后续生成的上下文。图中整卡逐步峰值按完成时间和记录时长估算采样窗口，整程峰值直接取设备采样的最大值。",
        "",
        describe_feedback(z["arms"]),
        "",
        f"轮级训练中实际核对了 {c['explorations']} 个探索轮和 {c['void_turns']} 个空轮。"
        f"整段优势与 CPU 复算最大差异为 {c['max_token_error']:.3g}。"
        "项目通过 AgentLoop 输出子类、奖励管理器和自定义估计器接入，没有修改 veRL 源码。",
        "",
    ]
    return result


def gates(data):
    smoke = data["m1"]["day0"]["values"]
    diag = data["m1"]["day1"]["values"]
    e = diag["estimates"]
    return [
        "## 训练前的两道检查",
        "",
        f"合成 SQLite 两步均完成 LoRA 同步，平均 {data['design']['day0_mean_seconds']:.2f} 秒。"
        f"整卡峰值 {smoke['gpu_peak_mib']['0']} MiB，logp 绝对差均值 {smoke['mean_abs_logp_delta']:.6f}。"
        f"{smoke['masked_tokens']} 个观察 token 的最大梯度为 {smoke['max_masked_gradient']:.6g}。"
        "按实测耗时将主线两臂固定为 80 步。",
        "",
        f"冻结模型在 val-200 的单轮 EX 为 {e['base']['estimate']:.2%}，超过最初预估的 25%–55%。"
        f"多轮采样 Pass@1 为 {e['pass1']['estimate']:.2%}，Pass@8 为 {e['pass8']['estimate']:.2%}，"
        f"差值为 {tables.interval(e['gap'], plus=True)} 个百分点。混合组占 {e['mixed']['estimate']:.2%}，"
        f"协议合规率为 {e['compliant']['estimate']:.3%}。按后续放行规则，两项止损线均未触发，直接开始强化学习。",
        "",
        "以上是训练前在验证集上的诊断。主表为未见库的贪心解码，采样表为 BIRD-dev 的 300 题分层子集。三者不混用。",
        "",
    ]


def provenance(data, digest):
    rows = [
        "## 证据与复核",
        "",
        f"报告生成时间为 {data['utc']}。生成代码提交为 {data['git']}。"
        f"数据切分清单 SHA-256 为 {data['manifest']}。statistics.json 的 SHA-256 为 {digest}。",
        "",
        "原始路径均相对项目根目录。逐项输入、采样种子、运行回执及摘要见 statistics.json，报告与图表校验见本目录 SHA256SUMS。",
        "",
    ]
    for d in ("day0", "day1"):
        rec = data["m1"][d]
        rows += [
            f"{d} 提交 {rec['values']['start']['commit']}，汇总文件 {rec['source']['file']}，SHA-256 为 {rec['source']['sha256']}。",
            "",
        ]
    for a, m in data["m3"]["arms"].items():
        s = m["summary"]
        rows += [
            f"Arm {a} 训练提交 {s['commit']}，训练记录 {m['root']}/training.jsonl，SHA-256 为 {s['history_sha256']}。"
            f"选定权重 {m['adapter']['file']}，SHA-256 为 {s['adapter']}。",
            "",
        ]
    rows += tables.table(
        ["冻结轨迹文件", "条数", "提交前 12 位", "SHA-256 前 16 位"],
        [[r["file"], r["n"], r["commit"][:12], r["sha256"][:16]] for r in data["inputs"]],
    )
    return rows


def render(data, digest):
    lines = overview(data) + tables.methods()
    sections = [
        tables.panels(data),
        tables.sampler(data),
        tables.recovery(data) + tables.audit(data),
        train(data),
    ]
    titles = ["跨库执行正确率", "八次采样与投票", "错误恢复与扰动复核", "训练曲线"]
    for name, title, rows in zip(PLOTS, titles, sections, strict=True):
        lines.extend(
            [
                rows[0],
                "",
                f"![{title}](figures/{name}.png)",
                "",
                f"[查看 {title} 的 SVG 矢量图](figures/{name}.svg)",
                "",
                *rows[2:],
            ]
        )
    return "\n".join(lines + gates(data) + provenance(data, digest)) + "\n"


def confirm(folder):
    raw = folder / "statistics.json"
    data = read(raw)
    if (folder / "report.md").read_text() != render(data, rt.sha(raw)):
        raise ValueError("rendered report and statistics disagree")
    for plot in PLOTS:
        stem = folder / "figures" / plot
        svg = ElementTree.parse(stem.with_suffix(".svg")).getroot()
        metadata = json.loads(svg.find("{*}metadata").text)
        with Image.open(stem.with_suffix(".png")) as png:
            if not (
                metadata == json.loads(png.info["provenance"])
                and metadata["statistics_sha256"] == rt.sha(raw)
                and metadata["git"] == data["git"]
                and metadata["manifest"] == data["manifest"]
                and png.size == tuple(2 * int(svg.attrib[k]) for k in ("width", "height"))
                and all(a < b for a, b in png.getextrema())
            ):
                raise ValueError("image evidence mismatch")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    sums = "".join(f"{rt.sha(p)}  {p.relative_to(folder)}\n" for p in files)
    if len(files) != 10 or (folder / "SHA256SUMS").read_text() != sums:
        raise ValueError("incomplete final report")
    return rt.sha(raw)


def publish(base, arm2, arm3):
    if OUT.exists():
        raise FileExistsError("preserve existing M4 results")
    data = summarize(base, arm2, arm3)
    with TemporaryDirectory(dir=OUT.parent, prefix=".m4-build-") as temp:
        dst = Path(temp) / "final"
        dst.mkdir()
        path = dst / "statistics.json"
        save(path, data)
        figures(data, path, dst / "figures")
        (dst / "report.md").write_text(render(data, rt.sha(path)))
        files = sorted(p for p in dst.rglob("*") if p.is_file())
        (dst / "SHA256SUMS").write_text(
            "".join(f"{rt.sha(p)}  {p.relative_to(dst)}\n" for p in files)
        )
        confirm(dst)
        if OUT.exists():
            raise FileExistsError(OUT)
        dst.rename(OUT)
    print("FROZEN SUMMARY", OUT, confirm(OUT), flush=True)
