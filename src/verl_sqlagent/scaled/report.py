"""Publish the scaled comparison without touching any file in the main report."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image

from verl_sqlagent.eval import tables as t
from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.scaled.aggregate import summarize
from verl_sqlagent.scaled.figures import PLOTS, figures
from verl_sqlagent.scaled.plan import ROOT

ALL = (*t.DEFAULT, "v2")
DELTA = tuple("v2-" + a for a in t.DEFAULT)


def overview(data):
    s = data["training"]
    m = data["cpu"]["decision"]
    arm = s["arm"]
    ref = data["main_training"][arm]
    reason = (
        "按计划完成" if s["reached_target"] else "为遵守 10:15 CST 训练时限，在完整更新边界提前结束"
    )
    title = "整轨 GRPO" if arm == "2" else "轮级计分与空轮过滤"
    lines = [
        "# Scaled-v2 独立评测报告",
        "",
        f"加量实验采用 Arm {arm} 的{title}，完成 {s['steps']} / {s['planned_steps']} 步，{reason}。"
        f"val-200 在第 {s['best_step']} 步选出最佳权重，答对 {round(200 * s['best_val_ex'])} 题。"
        f"该权重经历了 {s['batch'] * s['best_step']} 个训练问题。",
        "",
    ]
    for k, label in t.NAMES.items():
        cell = data["greedy"][k]["rates"]["all"]
        x = cell["intervals"]
        lines.append(
            f"- {label} 答对 {cell['correct']['v2']} / {cell['n']} 题，EX 为 {t.rate(x['v2']['estimate'])}。"
            f"相对原始 Arm {arm} 为 {t.interval(x['v2-' + arm], plus=True)} 个百分点，"
            f"相对多轮底座为 {t.interval(x['v2-0b'], plus=True)} 个百分点。"
        )
    lines += [
        "",
        "![五个模型的执行准确率和区间](figures/comparison.png)",
        "",
        "[查看 SVG](figures/comparison.svg) · [主线报告](../final/report.md) · [本次统计文件](statistics.json)",
        "",
        "## 解释边界",
        "",
        f"根据主线冻结报告，Arm 2 和 Arm 3 在 BIRD-dev 分别答对 {m['bird_correct']['2']} 和 {m['bird_correct']['3']} 道。"
        "算法按这个题数选择，同分看各自在 val-200 的最高成绩，再同分取 Arm 2。"
        "因此 BIRD-dev 参与了本次追加实验的算法选择。该数据集的总分、采样子集和扰动结果都按探索性证据解读，区间没有校正选优偏差。"
        "Spider 两套题没有参与这次选择。",
        "",
        "训练从冻结的 Qwen3-4B-Instruct-2507 重新初始化，没有接续任何已训练的 LoRA。"
        "仅使用校验过的 BIRD-train 训练分区。模型臂 0a、0b、2、3 的样本、权重和判分均取自主线已冻结的记录。"
        "0a 单轮作答，0b 可调用只读工具。2 与 3 同为每步两题的 80 步训练。"
        f"原始 Arm {arm} 按独立验证集选中第 {ref['best_step']} 步。",
        "",
        "训练量、批量、随机种子和 KL 系数同时改变，单次结果无法分离某个超参数的贡献。"
        "各项比较仅反映本次已完成的更新。两次训练均未使用监督微调。",
        "",
    ]
    return lines


def training(data):
    s = data["training"]
    h = data["health"]
    steps = s["validation"]
    cfg = data["cpu"]["config"][str(s["batch"])]
    lines = [
        "## 训练过程",
        "",
        "![验证曲线和训练健康记录](figures/training.png)",
        "",
        "[训练图的 SVG](figures/training.svg)",
        "",
        f"从 60 个库的 5,834 道训练题中按种子 {s['seed']} 一次打乱，每步 {s['batch']} 题，每题 8 条轨迹。"
        f"学习率 {cfg['lr']}，KL 系数 {cfg['kl']}，裁剪下界 0.20，上界 0.28。"
        "LoRA 秩 32，缩放参数 64，采用原生 SDPA。单卡 上每次反向传播处理 1 条轨迹。"
        f"共见 {s['groups']} 题，采样 {s['num_sequences']:,} 条轨迹。",
        "",
    ]
    if s["batch"] == 4:
        lines += [
            "每步 8 题的首次更新发生显存不足，按预定规则从同一底座改为每步 4 题，目标为 100 步。",
            "",
        ]
    lines += t.table(
        ["步骤", "累计题数", "答对 / 200", "贪心 EX", "格式合法率", "工具次数", "选中"],
        [
            [
                v["step"],
                v["step"] * s["batch"],
                v["correct"],
                t.rate(v["ex"]),
                t.rate(v["format_ok"]),
                v["tool_calls"],
                "是" if v["step"] == s["best_step"] else "",
            ]
            for v in steps
        ],
    )
    lines += [
        "每 20 步评同一组验证题，按正确题数降序选点，同分取早。实际有效更新要求非零梯度和已同步的权重变化。",
        "",
    ]
    panels = {**data["main_training"], "v2": s}
    perf = {**data["main_health"], "v2": h}
    lines += t.table(
        [
            "臂",
            "有效 / 已跑",
            "有差异组 / 全部组",
            "有对有错组",
            "仅格式差异组",
            "组内无差异率",
            "无差异步数",
            "策略熵",
        ],
        [
            [
                a,
                f"{q['effective_steps']} / {q['steps']}",
                f"{q['active_groups']} / {q['groups']}",
                perf[a]["reward_categories"]["mixed_ex"],
                perf[a]["reward_categories"]["format_only"],
                t.rate(q["zero_var_group_ratio"]),
                len(perf[a]["steps_no_reward_spread"]),
                f"{q['entropy']:.4f}",
            ]
            for a, q in panels.items()
        ],
    )
    lines += t.table(
        [
            "臂",
            "工具观察 token",
            "最大直接梯度",
            "平均 logp 绝对差",
            "分配 / 预留 GiB",
            "整卡峰值 MiB",
            "秒 / 步",
            "总小时",
            "整程平均利用率",
        ],
        [
            [
                a,
                q["observation_tokens"],
                q["max_masked_gradient"],
                f"{q['mean_abs_logp_delta']:.6f}",
                f"{q['allocated_gib']:.2f} / {q['reserved_gib']:.2f}",
                q["peak_mib"],
                f"{q['wall_s']:.2f}",
                f"{q['duration_s'] / 3600:.2f}",
                f"{perf[a]['all']['mean_sampled_busy_pct']:.1f}%",
            ]
            for a, q in panels.items()
        ],
    )
    lines += [
        "同题的 8 条轨迹构成一组。终局奖励不同的组包括执行成功与失败并存的组，也包括只因提交格式产生不同分数的组。"
        "整程时间与利用率包括初始化、验证和结束处理。logp 差按助手生成词元数加权。所有步骤的原始结果见统计文件的 series。",
        "",
        f"新增训练按冻结分词器复核了 {data['feedback']['counts']['trajectories']} 条轨迹。"
        f"其中 {data['feedback']['legacy_flags']} 条触发旧计数检查，均逐项核对工具路由、终局奖励和反向梯度，未解释差异为零。",
        "",
    ]
    if "credit" in data:
        replay = data["signal_replay"]["counts"]
        lines += [
            f"CPU 复核了 {data['credit']['explorations']:,} 次探索。"
            f"在终局奖励相同的 {replay['uniform_reward_groups']} 组中，"
            f"{replay['uniform_groups_with_nonzero_credit']} 组仍有非零轮级信号。"
            "这说明终局奖励没有差异时，探索步骤仍可能影响更新。"
            "这些计数不能单独证明最终准确率提高。",
            "",
        ]
    return lines


def render(data, digest):
    lines = overview(data) + t.methods() + t.panels(data, ALL, DELTA) + t.recovery(data, ALL)
    if not data["eligibility"]["before_1215_cst"]:
        if data["eligibility"].get("extras_eligible") and data.get("sampling"):
            lines += [
                "三项贪心评测在原定 12:15 之后完成。按追加授权，冻结评测窗口延至北京时间 14:15。"
                "训练仍按原定 10:15 截止，抽样题目、判分和权重选择规则保持不变。",
                "",
            ]
        else:
            lines += ["追加采样和扰动审计未完成，记为 N/A。", ""]
    lines += t.sampler(data, ALL, DELTA) + t.audit(data, ALL, DELTA) + training(data)
    s = data["training"]
    lines += [
        "## 可追溯记录",
        "",
        f"报告生成于 {data['utc']}，代码提交 {data['git']}，硬件 {data['hardware']}。数据清单 SHA-256 为 {data['manifest']}。"
        f"statistics.json 的 SHA-256 为 {digest}。",
        "",
        f"M5 原始快照 {data['cpu']['m5']['snapshot']}，原主表统计 SHA-256 为 {data['main'][0]['sha256']}。"
        "持久盘原件和主表均保持不变。",
        "",
        f"v2 复用 Arm {s['arm']} 的推理入口。新增轨迹在独立的 scaled_v2 路径中，文件名前缀标识其算法，使用的权重摘要可在 inputs 中逐项核对。",
        "",
        f"训练提交 {s['commit']}，日志 {s['root']}/training.jsonl，SHA-256 为 {s['history_sha256']}。"
        f"选定权重位于 {s['root']}/adapters/step_{s['best_step']:03d}/adapter_model.safetensors，SHA-256 为 {s['adapter']}。",
        "",
    ]
    lines += t.table(
        ["原始评测输入", "轨迹数", "提交前 12 位", "SHA-256 前 16 位"],
        [[v["file"], v["n"], v["commit"][:12], v["sha256"][:16]] for v in data["inputs"]],
    )
    return "\n".join(lines) + "\n"


def verify(root):
    path = root / "statistics.json"
    d = read(path)
    if render(d, rt.sha(path)) != (root / "REPORT.md").read_text():
        raise ValueError("inconsistent report")
    for name in PLOTS:
        stem = root / "figures" / name
        svg = ElementTree.parse(stem.with_suffix(".svg")).getroot()
        meta = json.loads(svg.find("{*}metadata").text)
        with Image.open(stem.with_suffix(".png")) as png:
            if not (
                json.loads(png.info["provenance"]) == meta
                and meta["git"] == d["git"]
                and meta["statistics_sha256"] == rt.sha(path)
                and meta["manifest"] == d["manifest"]
                and png.size == (2 * int(svg.attrib["width"]), 2 * int(svg.attrib["height"]))
            ):
                raise ValueError("wrong image provenance")
    files = [v for v in sorted((root / "figures").glob("*"))] + [path, root / "REPORT.md"]
    manifest = "".join(f"{rt.sha(p)}  {p.relative_to(root)}\n" for p in files)
    if len(files) != 6 or (root / "SHA256SUMS").read_text() != manifest:
        raise ValueError("missing report assets")
    return rt.sha(path)


def publish(train, greedy, k8=None):
    files = ("statistics.json", "figures", "REPORT.md", "SHA256SUMS")
    if any((ROOT / p).exists() for p in files):
        raise FileExistsError("preserve a previous publication")
    data = summarize(train, greedy, k8)
    with TemporaryDirectory(dir=ROOT, prefix=".scaled-report-") as folder:
        stage = Path(folder)
        path = stage / "statistics.json"
        save(path, data)
        figures(data, path, stage / "figures")
        (stage / "REPORT.md").write_text(render(data, rt.sha(path)))
        contents = sorted((stage / "figures").glob("*")) + [path, stage / "REPORT.md"]
        (stage / "SHA256SUMS").write_text(
            "".join(f"{rt.sha(p)}  {p.relative_to(stage)}\n" for p in contents)
        )
        verify(stage)
        for p in files:
            if (ROOT / p).exists():
                raise FileExistsError(p)
            os.rename(stage / p, ROOT / p)
    print("SCALED REPORT", ROOT, verify(ROOT), flush=True)
