"""Finalize the training comparison. Does not load test questions or test scores."""

import argparse
from pathlib import Path

from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.rl.feedback import describe_feedback
from verl_sqlagent.rl.matched import freeze


def render(result):
    pair = result["matched"]
    arms = result["arms"]
    credit = arms["3"]["credit"]
    lines = [
        "# M3 同条件训练对照",
        "",
        "两臂均已按 val-200 选定轻量权重。下面只核对训练过程和选点。泛化效果看 M4 的冻结测试。",
        "",
        f"单卡环境，底座 Qwen3-4B-Instruct-2507，种子 42。两臂起始 LoRA 矩阵摘要相同，"
        f"{pair['controls']['identical_fields']} 项共用配置逐项一致。两臂各用 {pair['prompts']} 题，每题 8 条，"
        f"顺序完全一致。变化项是轮级优势和空轮过滤的组合，无法拆分两个机制各自的贡献。",
        "",
        "| 臂 | 有效更新 | 验证最高 EX | 选中步 | 终局奖励无差异 | 观察 token | 观察梯度最大值 | logp 绝对差均值 | 整卡峰值 MiB | 秒/步 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, model in arms.items():
        s = model["summary"]
        lines.append(
            f"| {a} | {s['effective_steps']}/{s['steps']} | {s['best_val_ex']:.2%} | "
            f"{s['best_step']} | {s['zero_var_group_ratio']:.2%} | {s['observation_tokens']} | "
            f"{s['max_masked_gradient']:.6g} | {s['mean_abs_logp_delta']:.6f} | "
            f"{s['peak_mib']} | {s['wall_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "平均单步耗时包括参数同步，另计验证和冷启动。每步有非零梯度且同步到推理引擎的矩阵发生变化，才计为有效更新。",
            "",
            "## 每 20 步验证",
            "",
            "同一批 200 道题按数据库成组配对重采样 20,000 次，种子 42。区间用于描述验证集，同分选更早一步。"
            "每次 EX 单位为 %，差值单位为百分点。",
            "",
            "| 步数 | 整轨 2 | 轮级 3 | 3 减 2 和 95% 区间 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for step, vals in result["validation_only"].items():
        z = vals["intervals"]
        delta = z["3-2"]
        lo, hi = delta["ci95"]
        lines.append(
            f"| {step} | {100 * z['2']['estimate']:.2f} | {100 * z['3']['estimate']:.2f} | "
            f"{100 * delta['estimate']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |"
        )
    counts = arms["3"]["signal"]["counts"]
    lines.extend(
        [
            "",
            "## 轮级信号复核",
            "",
            f"在真实训练队列中核对到 {credit['explorations']} 个有效探索轮、{credit['void_turns']} 个空轮。"
            f"逐 token 优势与复算的最大绝对误差为 {credit['max_token_error']:.3g}。"
            f"终局奖励全部相同的 {counts['uniform_reward_groups']} 组中，"
            f"{counts.get('uniform_groups_with_nonzero_credit', 0)} 组出现非零轮级优势。此项只说明学习信号发生变化。",
            "",
            describe_feedback(arms),
            "",
            "空轮不允许正优势。训练仍有 KL 正则项。两臂均检查真实观察段上的损失对 logp 的梯度，并在 CPU 上复算两种算法。",
            "",
            "Arm 1 和 Arm 4 均为 N/A。当前环境未提供可用的 DeepSeek 凭据，未生成外部示范。",
            "",
            "## 可追溯信息",
            "",
            f"数据清单 SHA-256 为 {result['manifest']}。题序摘要为 {pair['order_sha256']}。"
            f"本表提交为 {result['git']}。各次回放、原始日志、配置和 SHA-256 见同目录 statistics.json。",
        ]
    )
    for a, model in arms.items():
        lines.extend(
            [
                "",
                f"Arm {a} 训练提交 {model['summary']['commit']}，选定权重 {model['adapter']['file']}，SHA-256 为 {model['adapter']['sha256']}。",
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm2", type=Path, required=True)
    parser.add_argument("--arm3", type=Path, required=True)
    args = parser.parse_args()
    rt.check_space()
    result = freeze(args.arm2, args.arm3)
    directory = rt.ROOT / "artifacts/m3"
    report = render(result)
    save(directory / "statistics.json", result)
    tmp = directory / "report.tmp"
    tmp.write_text(report)
    tmp.replace(directory / "report.md")
    print(report, flush=True)


if __name__ == "__main__":
    main()
