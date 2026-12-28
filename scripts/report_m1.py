"""Assemble an M1 status or acceptance report exclusively from persisted evidence."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verl_sqlagent.m1 import runtime as rt  # noqa: E402
from verl_sqlagent.m1.day1_data import MANIFEST, PROCESSED  # noqa: E402


def read(p):
    return json.loads(p.read_bytes())


def attempt_lines():
    """Link failed launches to the primary error and time-series evidence."""
    logs = rt.OUT / "single/jit/.machine/logs"
    paths = sorted(logs.glob("day0-*.log"))
    if not paths:
        return []
    rows = []
    errors = {
        "libcudart is not loaded": "休眠进入 CUDA 分配器，改为常驻推理引擎",
        "llir->amdgcn failed": "采样内核 JIT 失败，补齐独立 LLVM 并核验采样",
        "cannot import name 'RoutedExperts'": "稠密模型触发专家表导入，接收端已报错，手动中止等待",
    }
    for path in paths:
        log = path.read_text(errors="replace")
        runs = [
            p
            for p in (rt.OUT / "day0").iterdir()
            if p.is_dir() and f"artifacts/m1/day0/{p.name}" in log
        ]
        if len(runs) != 1 or not (runs[0] / "hardware.json").is_file():
            continue
        run = runs[0]
        hw = read(run / "hardware.json")
        if hw["completed"]:
            continue
        commit = read(run / "start.json")["commit"]
        reason = next((msg for key, msg in errors.items() if key in log), "见原始日志")
        peak = hw.get("peak_mib", {}).get("0", "N/A")
        rows.append(
            f"| {path.name} | {run.name} | {commit[:12]} | {hw['duration_s']:.1f} | {peak} | {reason} |"
        )
    if not rows:
        return []
    return [
        "### 未完成的尝试",
        "以下用时包含初始化及清理，不计入单步时间。峰值只覆盖各自已运行的部分。"
        f"日志位于 {logs.relative_to(rt.ROOT)}，每次的设备记录位于 artifacts/m1/day0 下相应目录。",
        "| 日志 | 运行目录 | Git | 总秒数 | 峰值 MiB | 故障与处理 |\n|---|---|---|---:|---:|---|",
        *rows,
    ]


def day0_lines(out):
    if not out:
        return [
            "尚无完整的两步 GPU 观测。有效更新、显存、OOM、LoRA、真实轨迹掩码与梯度、logprob 差和单步耗时均为 N/A。"
        ]
    d = read(out / "summary.json")
    if d["start"]["manifest"] != MANIFEST:
        raise ValueError("wrong Day-0 provenance")
    for name, h in d["sha256"].items():
        if rt.sha(out / name) != h:
            raise ValueError("changed Day-0 evidence")
    rows = [
        f"原始目录为 {out.relative_to(rt.ROOT)}。代码提交 {d['start']['commit']}。",
        f"有效更新 {d['effective_steps']}/2，零方差组比例 {d['zero_var_group_ratio']:.2%}。"
        f"共 {d['active_tokens']} 个助手 token，{d['masked_tokens']} 个被屏蔽 token。"
        f"平均绝对 logprob 差 {d['mean_abs_logp_delta']:.7f}，门槛小于 0.015。",
        f"观察位置最大梯度绝对值 {d['max_masked_gradient']:.9g}，助手位置最大值 {d['max_assistant_gradient']:.9g}。"
        "梯度指真实反向传播中损失对本位置 logprob 的导数。观察仍可作为后续生成的上下文。",
        "三条完整合成库真实生成轨迹、分段及逐 token 掩码在该目录的 examples.txt，原数组见 traces-*.jsonl 和 actor-*.jsonl。",
        "每步用时截至权重同步完成，显存单位为 MiB。整卡峰值来自约 0.4 秒间隔的 "
        f"{d['start'].get('memory_source', 'nvidia-smi')} 采样，可能漏掉更短的尖峰。",
    ]
    for step in d["steps"]:
        rows.append(
            f"- 第 {step['step']} 步用时 {step['wall_s']:.2f} 秒，平均绝对 logprob 差 "
            f"{step['mean_abs_logp_delta']:.7f}，工具观察 {step['observations']} 次，"
            f"适配器 B 矩阵摘要变化为 {step['lora_changed']}。"
        )
    for rank, mem in sorted(d["actor_peak_bytes"].items()):
        rows.append(
            f"- actor rank {rank} 的 PyTorch allocated / reserved 峰值为 "
            f"{mem['allocated'] / 2**20:.1f} / {mem['reserved'] / 2**20:.1f} MiB。"
        )
    for idx, mib in sorted(d["gpu_peak_mib"].items()):
        rows.append(f"- 物理卡 {idx} 整卡采样峰值 {mib} MiB。")
    rows.append("核验项 " + json.dumps(d["checks"], ensure_ascii=False))
    return rows


def day1_lines(out):
    if not out:
        return [
            "尚无完整的冻结模型诊断。单轮 EX、多轮 Pass@1 与 Pass@8、混合组、工具合规率及其置信区间均为 N/A。"
        ]
    d = read(out / "summary.json")
    if d["start"]["protocol"]["manifest"] != MANIFEST or d["sha256"] != rt.sha(
        out / "samples.jsonl"
    ):
        raise ValueError("wrong Day-1 provenance")
    if not d["hardware"]["completed"]:
        raise ValueError("incomplete Day-1")
    rows = [
        f"原始目录为 {out.relative_to(rt.ROOT)}，代码提交 {d['start']['commit']}。"
        "模型冻结，更新 0 步，无训练端 logprob。单轮贪心，多轮每题 8 次独立采样，温度 0.8，top_p 0.95。"
        "按题配对，在同一验证来源内按 9 个 db_id 整库重采样 20,000 次，种子 42。"
        "仅有 9 个库，区间不能替代终评。",
        "| 指标 | 点估计 | 95% 区间 |\n|---|---:|---:|",
    ]
    for key, label in [
        ("base", "单轮 EX"),
        ("pass1", "多轮 Pass@1"),
        ("pass8", "多轮 Pass@8"),
        ("gap", "Pass@8 减 Pass@1"),
        ("delta_vs_base", "Pass@1 减单轮 EX"),
        ("first", "多轮首样本 EX"),
        ("mixed", "有对有错的组"),
        ("zero_var_group_ratio", "奖励零方差组"),
        ("format", "最终答案合规"),
        ("compliant", "格式及工具协议合规"),
        ("any_tool", "实际用过工具"),
        ("used_and_compliant", "实际用过工具且合规"),
    ]:
        m = d["estimates"][key]
        lo, hi = m["ci95"]
        unit = " pp" if key in {"gap", "delta_vs_base"} else "%"
        rows.append(
            f"| {label} | {m['estimate'] * 100:.2f}{unit} | {lo * 100:.2f} 到 {hi * 100:.2f}{unit} |"
        )
    rows.extend(
        [
            "",
            "Pass@1 为全部候选正确率，Pass@8 为每题至少有一次正确的比例。合法直接作答允许零次工具调用。"
            "只要调用了工具，就要求每轮一个合法请求、实际执行且不超过四次。SQL 探索报错本身不判协议违规。"
            "混合组按 EX 计算，零方差组按实际奖励计算，格式错误为 −0.2。",
            f"计数为 {json.dumps(d['counts'])}。整卡峰值为 {d['hardware']['peak_mib']} MiB。",
            f"核验项 {json.dumps(d['checks'])}。",
        ]
    )
    return rows


def report(day0, day1, final):
    disk = rt.check_space()
    meta = read(PROCESSED / "splits_manifest.json")
    if rt.sha(PROCESSED / "splits_manifest.json") != MANIFEST:
        raise ValueError("manifest changed")
    exports = read(PROCESSED / "exports.json")
    for name, info in exports["files"].items():
        if rt.sha(PROCESSED / f"{name}.parquet") != info["sha256"]:
            raise ValueError("Parquet changed")
    if day1 and (
        not day0
        or read(day1 / "summary.json")["start"]["day0_sha256"] != rt.sha(day0 / "summary.json")
    ):
        raise ValueError("diagnostics must follow the named smoke run")
    outcomes = [read(p / "summary.json")["pass"] if p else None for p in [day0, day1]]
    state = "Go，满足 M2 双闸门数值条件。" if all(outcomes) else "No-Go，当前不放行 M2。"
    names = ["未完成" if x is None else "通过" if x else "未通过" for x in outcomes]
    if final and day0 and day1 and read(day0 / "start.json")["host"] == "single-device":
        from verl_sqlagent.m1.gates import audit

        result = audit(day0, day1)
        gate = rt.OUT / "gates.json"
        if gate.exists() and read(gate) != result:
            raise ValueError("gate changed")
        gate.write_text(json.dumps(result, indent=2) + "\n")
    if day1 and outcomes[0]:
        decision = read(day1 / "summary.json").get("goal_decision")
        if decision:
            if decision["hard_stop"]:
                state = "No-Go，触发用户指定的 Day-1 止损线。" + "、".join(decision["reasons"])
            elif decision["start"] == "train_only_format_warmup_200":
                state = "未触发止损。两臂须先用同一份纯训练集格式热身权重。"
            elif not outcomes[1]:
                state = "未达到全部原定目标，未触发用户指定的止损线。按本次授权从冻结底座继续。"
            names[1] = "原定目标全部达到" if outcomes[1] else "原定目标未全部达到"
    site = rt.OUT / "single"
    migrated = (site / "inventory.json").is_file()
    resources = []
    location = "仅在 paired 执行，0 CU。未启动 Colab、付费 GPU 或正式训练。"
    log = rt.OUT / "cpu_acceptance_final.log"
    if migrated:
        h = read(site / "inventory.json")
        if (
            h["protocol"]["manifest"] != MANIFEST
            or h["validation_count"] != 200
            or h["db_count"] != 9
            or h["verified_verl_files"] != 417
            or len(h["files"]) != 11
        ):
            raise ValueError("unexpected SINGLE input evidence")
        inventory = {
            Path(line.split("  ", 1)[1]).name: line.split("  ", 1)[0]
            for line in (rt.OUT / "qwen.sha256").read_text().splitlines()
        }
        if {k: v["sha256"] for k, v in h["files"].items()} != inventory:
            raise ValueError("SINGLE model differs from the paired cache")
        log = max(
            [rt.OUT / "cpu_single_port.log", *rt.OUT.glob("cpu-*.log")],
            key=lambda p: p.stat().st_mtime_ns,
        )
        location = (
            "paired 仅运行 CPU 任务。经用户授权，在用户已开启的单卡环境 上执行 M1 核验。"
            "Colab 用量 0 CU，未新开实例，报告仅覆盖 M1。超算平台的开机费用不折算为 CU。"
        )
        resources = [
            f"专用实例在 {h['time_utc']} 的项目占用为 {h['project_bytes'] / 1e9:.3f} GB，"
            f"工作盘可用 {h['free'] / 2**30:.2f} GiB。设备显存 {h['device']['total']:,} MiB。"
            "初次迁移接收 paired 已缓存的模型、项目代码和 val-200 文件，没有从模型站重新下载权重。"
            "11 个模型文件、9 个库、清单、验证 Parquet 与 gold 缓存均已复核。",
            "专用隔离环境使用 Python 3.10.12、发行版 torch 2.10.0 和 vLLM-DEVICE 0.21.0。"
            "PyTorch 需要 NumPy 1.26.4，低于当前 veRL 声明的版本下限。"
            "导入核验与运行记录分列，pip check 未全通过，见 artifacts/m1/single/artifacts/m1/single_setup。"
            "对照两端的硬件、框架与运行时差异见 docs/VERL_COMPAT.md。",
        ]
        probe = site / "artifacts/m1/single_imports.json"
        if probe.is_file():
            checked = read(probe)
            resources.append(
                f"预检提交 {checked['commit']}。veRL 一致文件 {checked['verified_verl_files']} 个，"
                f"专用后端 {checked['platform']}，原生 BF16 SDPA 前向及反向有限值检查为 {checked['sdpa_finite']}。"
                "这一步仅核验导入和张量运算，不计入 Day-0。"
            )
        receipt = rt.OUT / "single_data.json"
        if receipt.exists():
            frozen = read(receipt)
            if frozen["manifest_sha256"] != MANIFEST or frozen["databases"] != 100:
                raise ValueError("unexpected full data copy")
            resources.append(
                f"后续同步全部输入，共 {frozen['files']} 个文件，"
                f"{frozen['total_bytes'] / 1e9:.3f} GB。100 个不同数据库逐字节校验通过。"
                "离线复核题目与 gold、三个 Parquet 及元数据中两个执行路径的绑定，"
                "保留原始 paired 绝对路径和原始文件摘要，使用时再映射。"
            )
        detail = site / "outcome.md"
        if detail.exists():
            resources.append(detail.read_text().strip())
    sections = [
        "# verl-SQLAgent M1 " + ("验收报告" if final else "进度记录"),
        f"**{state}** Day-0 {names[0]}，Day-1 {names[1]}。{location}",
        f"记录于 {datetime.now(timezone.utc).isoformat(timespec='seconds')}。M0 基线为 e89d5f94e2217b1babd7257f393b190fb49a54cc，"  # noqa: UP017 - Python 3.10
        f"数据冻结提交 {meta['provenance']['git']}，报告生成时提交 {rt.git()}。",
        "## 资源与环境",
        f"{'SINGLE' if rt.SINGLE else 'paired'} 项目实际占用 {disk['project_bytes'] / 1e9:.3f} GB。"
        f"所在工作盘余量 {disk['free'] / 2**30:.2f} GiB。用 du -sxB1 避免把只读挂载内的逻辑文件重复计费。"
        "BIRD 训练来源的库逻辑体积 32.41 GB，镜像实际 8.40 GB。逐库解压和回读的 SHA-256 全部一致，原始压缩包已删除。",
        f"paired 复用 /srv/example/shared-model，在该机没有新增模型权重。11 个文件的 SHA-256 清单在 artifacts/m1/qwen.sha256，"
        f"清单摘要 {rt.sha(rt.OUT / 'qwen.sha256')}。Mac 仅用于网络转发，未在 Mac 保存数据或运行实验。",
        "独立 .venv-gpu 使用 Python 3.12.15、veRL 0.10.0.dev0、vLLM 0.24.0、torch 2.11.0+cu130、"
        "transformers 5.9.0、peft 0.19.1 和 Ray 2.55.1。上游 cf14ded3a448107e70a206fd201817cc1cbae348。"
        "只读使用上游 Git 对象及已有包缓存，366 个 Python 文件和 51 个随包 YAML 逐字节核对通过。"
        "无源码编译 flash-attn。环境锁见 artifacts/m1/runtime_lock.json。",
        *resources,
        "## 数据冻结",
        f"data/processed/splits_manifest.json 的 SHA-256 为 {MANIFEST}。"
        "训练、验证、BIRD-dev、Spider 家族之间逐对核对 db_id 和库文件 SHA-256，均无交集。"
        "Spider-Realistic 按计划复用 Spider-dev 的 19 个库。测试集仅做标准 SQL 预执行，全量保留。",
        "| 切分 | 库 | 原始 | 保留 | 可执行 | 超时 | 其他错误 | 成功但超过 2 秒 |\n|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "val", "test_bird", "test_spider", "test_spider_real"):
        s = meta["splits"][name]
        summary = read(rt.OUT / "gold" / f"{name}.summary.json")
        issue = summary["issue"]
        sections.append(
            f"| {name} | {len(s['db_ids'])} | {s['source_count']} | {s['sample_count']} | "
            f"{s['executable_count']} | {issue.get('timeout', 0)} | {issue.get('error', 0)} | {issue.get('slow', 0)} |"
        )
    errors = Counter(
        r["error"]
        for path in (rt.OUT / "gold").glob("train-*.json")
        for r in read(path)["audit"]
        if r["error"]
    )
    sections += [
        "",
        f"训练集的其他错误中，{errors['EX row limit exceeded (100000)']} 题超过 10 万行保护上限，"
        f"{errors['MemoryError']} 题触发内存保护。验证集 5 题和 BIRD-dev 1 题超行数上限。"
        "两套 Spider 各有 2 条标准结果含无法解码为 UTF-8 的文本。按预案单独列出，未改库、未改题。",
        "BIRD filtered 训练源无官方难度字段，保留 unknown。种子 42 整库分成 60 和 9 库。"
        "验证子集按各库有效样本量用最大余数法固定分配，所选题不看模型结果。"
        "完整验证集与 val-200 的表结构全部保留。训练集有 367 题压缩 DDL 格式，383 题保留全表索引和部分定义，"
        "问题与证据完整保留。Parquet 行数和校验见 data/processed/exports.json。",
        "## 沙箱与判分",
        "探索只取 11 行，最多显示 10 行。判分取完整结果，超出 100,000 行或 64 MiB 返回保护错误。"
        "每个进程的沙箱池至多有四个按需建立的 worker，SQL 内限 3 秒，外层 5 秒。"
        "超时回收并重建。工具超预算仍计次，最终答复中夹带未执行工具调用会被拒绝。",
    ]
    replay = read(rt.OUT / "val_sql_replay.json")["summary"]
    first = read(rt.OUT / "val-200.latency.json")["summary"]
    sections.append(
        f"val-200 标准 SQL 回放，仅测开销。首次判分均值 {first['mean_ms']:.2f} ms，中位数 "
        f"{first['median_ms']:.2f} ms，P95 {first['p95_ms']:.2f} ms。复核观察最大值为 "
        f"{replay['maxima']['n_rows']} 行、{replay['maxima']['n_chars']} 字符、{replay['maxima']['n_tokens']} tokens。"
    )
    for k, label in [("preview_ms", "探索"), ("grade_ms", "判分")]:
        t = replay[k]
        sections.append(
            f"- {label}复测 200 次，均值 {t['mean']:.2f} ms，中位数 {t['p50']:.2f} ms，"
            f"P95 {t['p95']:.2f} ms，低于 5 ms 的有 {t['below_5_ms']} 次。"
        )
    sections += [
        "判分均值未达到 5 ms 的工程目标，保持原有筛选标准。回放不计为模型 EX。",
        "## veRL 插件与 CPU 检查",
        "详见 docs/VERL_COMPAT.md。真实 Ray 进程和 TransferQueue 的合成对照中，仅换 RewardManager 时三个轮末为 "
        "[0, 0, 1]。增加项目内的输出类型后为 [0.03, −0.01, 1]，86 个工具观察 token 的奖励均为 0。"
        "没有改动 veRL。M3 已获准使用项目内的输出适配器、RewardManager 与估计器，须单独保护终局 EX。",
        "~~~text\n" + log.read_text().strip() + "\n~~~",
        "## Day-0 两步合成库检查",
        *day0_lines(day0),
        *attempt_lines(),
        "## Day-1 冻结模型验证",
        *day1_lines(day1),
        "原定目标为单轮 EX 25%–55%、Pass@8 与 Pass@1 相差至少 15 个百分点、"
        "混合组至少 35%、合规至少 70%。本次用户指定低于 8 个百分点或混合组低于 20% 硬止损。"
        "合规率不足 70% 时要求统一的纯训练集格式热身。",
        "## 证据",
        "本次封存的相对路径从 site 上的 /srv/example/verl-SQLAgent 起算。金标逐库用时和失败原因见 artifacts/m1/gold，"
        "非生成检查见 day0_cpu.log、day1_cpu.log、queue_contract.json。每次启动前的三次占用检查记录在该次运行的 start.json。"
        "可用性记录见 artifacts/m1/availability.jsonl。完整终评题未用于训练、调参或选点。",
    ]
    target = rt.ROOT / "docs/M1_REPORT.md" if final else rt.OUT / "STATUS.md"
    ledger = rt.OUT / "availability.jsonl"
    if not migrated and ledger.exists() and (not day0 or not day1):
        snapshots = [json.loads(line) for line in ledger.open()]
        last = snapshots[-1]
        sections.append(
            f"截至 {last['utc']}，已保存 {len(snapshots)} 个候选时刻的设备快照。"
            f"最近一次检测到 {len(last['idle'])} 张符合条件的空闲卡。"
            f"物理卡 0 到 3 的占用依次为 {last['used_mib']} MiB。"
        )
    if final:
        sections.append(
            "用 sha256sum -c artifacts/m1/evidence.sha256 复核运行记录。数据库逻辑内容由 scripts/prepare_m1.py 复核。"
        )
    lines = []
    for entry in sections:
        if (
            lines
            and not (entry.startswith("|") or entry.startswith("- "))
            and not lines[-1].startswith("|")
        ):
            lines.append("")
        lines.append(entry)
    target.write_text("\n".join(lines) + "\n")
    if final:
        receipt = rt.OUT / "evidence.sha256"
        paths = [
            p for p in rt.OUT.rglob("*") if p.is_file() and p not in [receipt, rt.OUT / "STATUS.md"]
        ]
        paths.extend(
            [
                target,
                rt.ROOT / "docs/VERL_COMPAT.md",
                PROCESSED / "splits_manifest.json",
                PROCESSED / "exports.json",
            ]
        )
        receipt.write_text(
            "".join(f"{rt.sha(p)}  {p.relative_to(rt.ROOT)}\n" for p in sorted(paths))
        )
    print(state, target, rt.sha(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day0", type=Path)
    parser.add_argument("--day1", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    report(
        args.day0.resolve() if args.day0 else None,
        args.day1.resolve() if args.day1 else None,
        args.final,
    )
