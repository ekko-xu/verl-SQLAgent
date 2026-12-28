"""First frozen comparison. Derive all rows from completed, unaltered panels after selection."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from verl_sqlagent.eval.pairing import compare, evidence, fetch_panel
from verl_sqlagent.eval.panels import save
from verl_sqlagent.m1 import runtime
from verl_sqlagent.m1.day1_data import MANIFEST
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.health import health
from verl_sqlagent.rl.inputs import PIN
from verl_sqlagent.rl.verify import baseline_receipt, summarize

OUT = runtime.ROOT / "artifacts/m2"
SPLITS = {"test_bird": "BIRD-dev", "test_spider": "Spider-dev"}


def parse_run(base, trained, frozen):
    base_ref = baseline_receipt(base)
    summary = summarize(trained)
    if not summary["complete"] or summary["arm"] != "2":
        raise ValueError("Arm 2 must be complete")
    if read(trained / "start.json")["baseline"] != base_ref:
        raise ValueError("different baseline run")
    if read(frozen / "start.json")["wall_time"] < read(trained / "hardware.json")["end_time"]:
        raise ValueError("test generation preceded selection")
    replay = read(trained / "replay.json")
    if (
        replay["commit"] != summary["commit"]
        or replay["arm"] != "2"
        or replay["files"]["training.jsonl"] != summary["history_sha256"]
        or any(runtime.sha(trained / k) != v for k, v in replay["files"].items())
        or replay["max_dr_grpo_span_error"] >= 1e-6
    ):
        raise ValueError("raw training replay incomplete")
    bundle = {
        "health": health(trained),
        "replay": evidence(trained / "replay.json"),
        "max_dr_grpo_span_error": replay["max_dr_grpo_span_error"],
        "hardware": "1 accelerator (64 GiB)",
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017
        "git": runtime.git(),
        "manifest": MANIFEST,
        "protocol": evidence(PIN),
        "selection": evidence(trained / "selected.json"),
        "training_summary": evidence(trained / "summary.json"),
        "arm2": summary,
        "baseline": base_ref,
        "eval_dir": str(frozen),
        "method": {
            "bootstrap": 20000,
            "seed": 42,
            "cluster": "db_id",
            "sampling": "greedy",
            "match": ["db_id", "question_id"],
        },
        "panels": {},
        "inputs": [],
    }
    for split in SPLITS:
        models = {}
        for arm in ("0a", "0b", "2"):
            records, ref = fetch_panel(
                base if arm != "2" else frozen,
                arm,
                split,
                adapter=None if arm != "2" else summary["adapter"],
            )
            models[arm] = records
            bundle["inputs"].append(ref)
        bundle["panels"][split] = compare(models, split)
    return bundle


def interval(item, delta=False):
    low, high = item["ci95"]
    if delta:
        return f"{item['estimate'] * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"
    return f"{item['estimate'] * 100:.2f} [{low * 100:.2f}, {high * 100:.2f}]"


def describe(name, row):
    delta = row["intervals"]["2-0b"]
    lo, hi = delta["ci95"]
    verdict = (
        "区间整体大于零" if lo > 0 else "区间整体小于零" if hi < 0 else "区间覆盖零，无法确认增益"
    )
    return f"{name} 相对多轮底座的变化为 {100 * delta['estimate']:+.2f} 个百分点，{verdict}。"


def render(b):
    a = b["arm2"]
    h = b["health"]
    categories = h["reward_categories"]
    lines = ["# M2 冻结对照", ""]
    for key, label in SPLITS.items():
        lines.append(describe(label, b["panels"][key]["rates"]["all"]))
    lines += [
        "",
        "表内 EX 单位为 %，差值单位为百分点，方括号为 95% 配对区间。每套测试集单独按 db_id 整库有放回抽样 20,000 次，种子为 42。每次所有臂使用相同的库和题目。主表按全量题数计算，无法执行的标准 SQL 保留在分母且该题不给分。",
        "",
        "| 数据与分组 | 题数 | 库数 | 单轮 0a | 多轮 0b | 整轨 RL 2 | 2 减 0a | 2 减 0b |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in SPLITS.items():
        for mode, x in b["panels"][key]["rates"].items():
            cells = [
                interval(x["intervals"][k], "-" in k) for k in ("0a", "0b", "2", "2-0a", "2-0b")
            ]
            lines.append(
                f"| {label} {mode} | {x['n']} | {x['databases']} | " + " | ".join(cells) + " |"
            )
    lines += [
        "",
        "## 选点与训练健康度",
        "",
        "仅按 val-200 贪心执行正确率选点，并列取早。测试集没有参与训练、筛选和选点。三个臂共用同一冻结问题、表结构预算与执行器。0a 仅允许一次作答，0b、2 均可在五轮内调用四次工具。",
        "",
        f"Arm 2 选中第 {a['best_step']} 步，验证执行正确率 {a['best_val_ex']:.2%}。完成 {a['effective_steps']}/{a['steps']} 次有非零梯度且适配器变化的更新。{a['groups']} 个问题组中有 {a['active_groups']} 个实际奖励不同，零方差组比例为 {a['zero_var_group_ratio']:.2%}。",
        "",
        f"平均绝对 logprob 差为 {a['mean_abs_logp_delta']:.6f}。{a['observation_tokens']} 个观察 token 的最大绝对梯度为 {a['max_masked_gradient']:.6g}。整卡峰值 {a['peak_mib']} MiB。单步平均 {a['wall_s']:.2f} 秒，包含参数同步，另计验证。总耗时 {a['duration_s'] / 3600:.2f} 小时。",
        "",
        f"如果只看执行对错，{h['groups_with_mixed_ex']} 组同时有对有错，{h['uniform_ex_ratio']:.2%} 的组没有区别。另有 {h['groups_differing_only_by_format_penalty']} 组只有格式惩罚导致奖励不同。完全同奖的步数有 {len(h['steps_no_reward_spread'])} 步。即使组内全同奖，KL 项和优化器动量仍可能带来更新。逐轮复算的整轨优势最大误差为 {b['max_dr_grpo_span_error']:.3g}。",
        "",
        f"把零方差组拆开看，{categories['all_correct']} 组全对，{categories['all_valid_wrong']} 组每条都提交了合法答案但全错，{categories['all_invalid']} 组全都没有提交合法答案。",
        "",
        f"单卡 {b['hardware']}。从初始化到退出，利用率采样均值 {h['all']['mean_sampled_busy_pct']:.1f}%，中位数 {h['all']['median_busy_pct']:.1f}%。估算从首步开始到末步验证结束的采样均值为 {h['steps_including_validation']['mean_sampled_busy_pct']:.1f}%。最大采样间隔 {h['all']['max_sample_gap_s']:.1f} 秒，没有给缺失时段补值。",
        "",
        "## 复核依据",
        "",
        f"报告提交 {b['git']}。数据清单 SHA-256 为 {MANIFEST}。训练提交 {a['commit']}，选中的 LoRA SHA-256 为 {a['adapter']}。原始运行和逐文件校验记录见 artifacts/m2/statistics.json。",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "trained", "frozen"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(strict=True), required=True)
    args = p.parse_args()
    runtime.check_space()
    b = parse_run(args.base, args.trained, args.frozen)
    save(OUT / "statistics.json", b)
    report = render(b)
    (OUT / "report.md").write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
