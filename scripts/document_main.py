"""Produce human-readable M5 documentation directly from the sealed M4 artifacts."""

from pathlib import Path

from verl_sqlagent.eval import tables as t
from verl_sqlagent.eval.final_report import confirm
from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.gates import read
from verl_sqlagent.rl.feedback import describe_feedback

OUT = rt.ROOT / "artifacts/final"
A = ("0a", "0b", "2", "3")
LABELS = ("单轮底座 0a", "多轮底座 0b", "整轨训练 2", "轮级训练 3")


def changed(row):
    lo, hi = row["ci95"]
    if lo > 0:
        return "整个区间都高于零"
    if hi < 0:
        return "整个区间都低于零"
    return "区间包含零，现有结果无法确定变化方向"


def fmt(p):
    return f"{p:.2%}"


def compact(d, digest):
    scores = {k: d["greedy"][k]["rates"]["all"] for k in t.NAMES}
    bird, spider, realistic = (scores[k]["intervals"] for k in t.NAMES)
    arm = d["m3"]["arms"]["2"]["summary"]
    trained = d["m3"]["arms"]["3"]["summary"]
    tool_metrics = d["behavior"]["test_bird"]["metrics"]
    calls = tool_metrics["mean_tool_calls"]["intervals"]
    protocol = tool_metrics["compliance"]["intervals"]
    lines = [
        "# verl-SQLAgent",
        "",
        "用强化学习训练 Qwen3-4B-Instruct-2507 检查 SQLite 数据库、读取报错或空结果，再提交 SQL。"
        "模型最多调用四次只读工具。训练时，数据库返回的内容只作下文的输入，模型对这些观察内容的直接损失梯度为零。",
        "",
        "## 主要发现",
        "",
        f"**轮级训练在 BIRD-dev 的 {scores['test_bird']['n']:,} 道题中答对 {scores['test_bird']['correct']['3']} 道，执行正确率为 {fmt(bird['3']['estimate'])}。** "
        f"多轮底座为 {fmt(bird['0b']['estimate'])}，各探索轮共用终局奖励的 GRPO 为 {fmt(bird['2']['estimate'])}。"
        f"轮级训练相对这两个参照分别变化 {t.interval(bird['3-0b'], plus=True)} 和 {t.interval(bird['3-2'], plus=True)} 个百分点。"
        "方括号内为同题配对的 95% 置信区间。",
        "",
        f"**单轮底座是更强的参照。** 直接写 SQL 的模型在 BIRD-dev 已有 {fmt(bird['0a']['estimate'])}。"
        f"轮级训练相对它为 {t.interval(bird['3-0a'], plus=True)} 个百分点，{changed(bird['3-0a'])}。"
        f"在 Spider-dev 和 Spider-Realistic 上，对应差值为 {t.interval(spider['3-0a'], plus=True)} 和 {t.interval(realistic['3-0a'], plus=True)} 个百分点。"
        "这两个区间都覆盖零。每种训练各运行一个种子，增益能否跨种子稳定仍待验证。",
        "",
        "### 未见数据库的贪心解码结果",
        "",
        "每格列出执行正确率 EX 的百分数与 95% 置信区间。EX 检查 SQL 执行后得到的行集合是否与标准答案相同。",
        "",
    ]
    lines += t.table(
        ["数据集", "题数", *LABELS],
        [
            [label, scores[k]["n"], *(t.interval(scores[k]["intervals"][a]) for a in A)]
            for k, label in t.NAMES.items()
        ],
    )
    lines += [
        "![三个数据集上的执行正确率](artifacts/final/figures/01_execution.png)",
        "",
        "区间在每个数据集内按数据库整库配对重抽 20,000 次。标准 SQL 不能执行时该题计零。"
        "三个数据集采用相同的行集合判分，Spider 系列没有使用官方测试套件。Spider-Realistic 与 Spider-dev 存在共用数据库。",
        "",
        "## 怎么读这个实验",
        "",
        "1. **先看工具本身。** 0a 与 0b 使用同一底座。0a 直接给 SQL，0b 可以查询数据库。"
        "直接给模型工具可能增加无效交互。判断强化学习的作用要同时看两个参照。",
        f"2. **再看训练。** 2 与 3 都从原始底座开始，共用 {arm['groups']} 题，"
        f"每题采样 8 次，各更新 {arm['effective_steps']} 步。每 20 步仅按独立验证集的 200 题选权重，分数相同取较早的一步。"
        "没有使用监督微调数据，Arm 1、4 记为 N/A。",
        "3. **最后看新办法。** 3 相对 2 同时加入轮级计分和空轮过滤。两者的独立效果还需拆开验证。"
        "错误修复率只描述先遇到相应反馈的题，不能单独证明模型学会了纠错。",
        "",
        f"**准确率与成本。** 在 BIRD-dev，平均每题工具调用数从整轨训练的 {calls['2']['estimate']:.2f} 次增加到轮级训练的 {calls['3']['estimate']:.2f} 次。"
        f"工具与格式合规率从 {fmt(protocol['2']['estimate'])} 变为 {fmt(protocol['3']['estimate'])}。"
        f"训练单步用时从 {arm['wall_s']:.1f} 秒增加到 {trained['wall_s']:.1f} 秒。",
        "",
        "## 报告与代码",
        "",
        "- [冻结结果与图表](artifacts/final/report.md) · [统计数据](artifacts/final/statistics.json) · [结果与误差分析](docs/RESULTS.md)",
        "- [环境和数据检查](docs/M1_REPORT.md) · [底座与整轨训练](artifacts/m2/report.md) · [配对消融](artifacts/m3/report.md)",
        "- [veRL 接口核对](docs/VERL_COMPAT.md) · [训练设置](docs/TRAINING.md) · [复核与恢复说明](docs/REPRODUCE.md)",
        "- [只读 SQLite 执行器](src/verl_sqlagent/env/sqlite_sandbox.py) · [工具](src/verl_sqlagent/tools/sqlite_tool.py) · [奖励](src/verl_sqlagent/rewards/verl_reward.py) · [训练](scripts/run_train_verl.py) · [评测](scripts/run_eval_all.py)",
        "",
        "## CPU 离线检查",
        "",
        "在已备好依赖的环境中运行以下命令。冒烟脚本只使用合成数据库和预设回复，不计入上表。真实测量在单卡环境 上完成，仅公开汇总。",
        "",
        "~~~bash",
        "uv run pytest -q",
        "uv run ruff check src scripts tests",
        "uv run python scripts/run_smoke_cpu.py --out artifacts/cpu_smoke",
        "~~~",
        "",
        f"主线报告代码为 {d['git']}。数据清单 SHA-256 为 {d['manifest']}。统计文件 SHA-256 为 {digest}。",
        "",
    ]
    return "\n".join(lines)


def notes(d, digest):
    ex = d["greedy"]
    bird = ex["test_bird"]["rates"]["all"]
    b = bird["intervals"]
    m = d["m3"]["arms"]
    s, r = (m[a]["summary"] for a in ("2", "3"))
    s2 = m["2"]["health"]["reward_categories"]
    audit = d["audit"]
    lines = [
        "# verl-SQLAgent 结果与误差分析",
        "",
        "## 实验概览",
        "",
        f"- 在 veRL 中为 Qwen3-4B 接入只读 SQLite 工具、轮级奖励和空轮过滤。单卡 上直接从底座进行 {r['effective_steps']} 步 LoRA 强化学习，"
        f"BIRD-dev 的 {bird['databases']} 个未见库共 {bird['n']:,} 题，贪心执行正确率由多轮底座的 {fmt(b['0b']['estimate'])} 提高到 {fmt(b['3']['estimate'])}，"
        f"按库配对提升 {t.interval(b['3-0b'], plus=True)} 个百分点（95% 区间）。",
        f"- 固定初始权重、种子和 {r['groups']} 题的训练顺序，对比轮级计分与整轨 GRPO。"
        f"在 BIRD-dev 和 Spider-dev 上分别多答对 {bird['correct']['3'] - bird['correct']['2']} 和 "
        f"{ex['test_spider']['rates']['all']['correct']['3'] - ex['test_spider']['rates']['all']['correct']['2']} 题。"
        f"逐项核对两臂共 {s['observation_tokens'] + r['observation_tokens']:,} 个观察 token，"
        f"反馈位置的直接梯度最大值为 {max(s['max_masked_gradient'], r['max_masked_gradient']):.4g}。",
        "",
        "讲提升时要说清参照。"
        f"单轮底座在 BIRD-dev 已有 {fmt(b['0a']['estimate'])}，轮级训练相对它为 {t.interval(b['3-0a'], plus=True)} 个百分点，{changed(b['3-0a'])}。"
        f"整轨训练相对单轮底座为 {t.interval(b['2-0a'], plus=True)} 个百分点，{changed(b['2-0a'])}。",
        "",
        "## 主表怎样复核",
        "",
        "0a 直接写 SQL，0b 可探库。2 训练整条回答，3 另对探索轮分配奖励并过滤空轮。下表为答对题数 / 全部题数，最后两列为配对差与 95% 区间，单位为百分点。",
        "",
    ]
    rows = []
    for k, name in t.NAMES.items():
        x = ex[k]["rates"]["all"]
        rows.append(
            [
                name,
                *(f"{x['correct'][a]} / {x['n']}" for a in A),
                *(t.interval(x["intervals"][a], plus=True) for a in ("2-0b", "3-2")),
            ]
        )
    lines += t.table(["数据集", *A, "2 减 0b", "3 减 2"], rows)
    lines += [
        "## 结果如何解读",
        "",
        "**多轮微调能否普遍超过直接回答？**",
        "",
    ]
    for k, label in t.NAMES.items():
        z = ex[k]["rates"]["all"]["intervals"]
        lines += [
            f"- {label} 相比 0a，整轨训练为 {t.interval(z['2-0a'], plus=True)} 个百分点，轮级训练为 {t.interval(z['3-0a'], plus=True)} 个百分点。"
        ]
    lines += [
        "",
        "每臂只用同一个种子 42 跑了一次。区间按库配对重抽 20,000 次，描述测试库构成的不确定性。没有估计多次独立重训的波动。"
        "Spider 两套题有共用的库。这里按行集合比对 SQL 结果，没有运行 Spider 官方套件。",
        "",
        "**80 步是否每步都有可区分的执行反馈？**",
        "",
        f"整轨训练的 {s['groups']} 个问题中，{s2['mixed_ex']} 个同时生成了正确和错误的答案，"
        f"{s2['format_only']} 个只体现出格式罚分的差异。"
        f"{len(m['2']['health']['steps_no_reward_spread'])} 步中两组题的终局奖励都没有组内差异。"
        "这些步骤仍可能受 KL 正则和优化器动量影响。计为有效更新需要同时满足梯度非零、同步后的推理权重发生变化。",
        "",
        "**轮级计分值得采用吗？**",
        "",
        f"对比 3 和 2，BIRD-dev 为 {t.interval(b['3-2'], plus=True)} 个百分点，{changed(b['3-2'])}。"
        "只有两个改动合在一起的结果。要区分哪个改动有效，需要固定预算，分别去掉轮级计分和空轮过滤，并增加独立种子。",
        "",
        "**为什么轮级计分能在终局分数相同时提供反馈？**",
        "",
        "举个机制示例。同一道题采样八次，如果八次最终都错、格式也都合法，整轨的组内相对奖励全是零。"
        "如果其中一次在报错后修正了查询，轮级方法可以将这次状态变化分配给相应探索轮，同时保留最终判错。"
        f"实测 Arm 3 有 {m['3']['signal']['counts']['uniform_reward_groups']} 组终局得分相同，"
        f"其中 {m['3']['signal']['counts'].get('uniform_groups_with_nonzero_credit', 0)} 组存在非零轮级优势。"
        "这说明学习信号发生了变化，尚不能把正确率提升完全归因于这个机制。",
        "",
        "**工具报错后还能做对吗？**",
        "",
        "按首次工具反馈分组。下表给出 BIRD-dev 中最终正确的题数 / 进入该组的题数。"
        "进入各组的题目随模型而变，直接相减不能代表因果提升。",
        "",
    ]
    beh = d["behavior"]["test_bird"]
    rows = []
    for a in A:
        matrix = beh["arms"][a]["matrix"]
        cells = [matrix[s] for s in ("ERROR", "EMPTY RESULT", "NO TOOL")]
        rows.append(
            [
                a,
                *(f"{z['pass']} / {z['total']}" if z["total"] else "N/A" for z in cells),
                t.interval(beh["metrics"]["mean_tool_calls"]["intervals"][a], scale=1),
            ]
        )
    lines += t.table(
        ["臂", "报错后答对", "空结果后答对", "未用工具答对", "平均调用数和 95% 区间"], rows
    )
    lines += [
        "**八次生成能否直接拿到 Pass@8？**",
        "",
        "Pass@8 只要其中一次正确就计成功。实际部署时没有标准答案，可以按执行结果集合投票。"
        "下表使用固定的 BIRD-dev 分层 300 题，单位为百分数。Pass@1 是从八次中均匀抽一次的期望。",
        "",
    ]
    sampler = d["sampling"]["metrics"]
    lines += t.table(
        ["臂", "Pass@1", "Pass@8", "执行投票@8"],
        [
            [a, *(t.interval(sampler[k]["intervals"][a]) for k in ("pass1", "pass8", "vote8"))]
            for a in A
        ],
    )
    lines += [
        "**空集和碰巧得到一样的值会不会抬高成绩？**",
        "",
        f"BIRD-dev 有 {ex['test_bird']['empty_gold']} 道标准结果为空。"
        f"再对 {audit['n']} 题扰动数据库行，{audit['evaluable']} 题的标准 SQL 在原库和副本都能跑，"
        f"其中 {audit['changed']} 题的标准结果发生了变化。扰动只检查部分输入，不能证明 SQL 在所有库上都等价。",
        "",
    ]
    lines += t.table(
        ["臂", "非空 EX（%）", "扰动前 EX（%）", "扰动后 EX（%）", "原先答对后仍答对（%）"],
        [
            [
                a,
                t.interval(ex["test_bird"]["rates"]["non_empty"]["intervals"][a]),
                *(
                    t.interval(audit["metrics"][k]["intervals"][a])
                    for k in ("before", "after", "retention")
                ),
            ]
            for a in A
        ],
    )
    lines += ["## 训练证据", "", describe_feedback(m), ""]
    rows = []
    for a, q in (("2", s), ("3", r)):
        rows.append(
            [
                a,
                q["effective_steps"],
                q["best_step"],
                fmt(q["best_val_ex"]),
                fmt(q["zero_var_group_ratio"]),
                f"{q['mean_abs_logp_delta']:.6f}",
                q["peak_mib"],
                f"{q['wall_s']:.2f}",
            ]
        )
    lines += t.table(
        [
            "臂",
            "有效更新",
            "验证选中步",
            "验证 EX",
            "组内奖励无差异",
            "平均 logp 绝对差",
            "整卡峰值 MiB",
            "秒 / 步",
        ],
        rows,
    )
    for a in ("2", "3"):
        item = m[a]
        lines += [
            f"- Arm {a} 训练提交 {item['summary']['commit']}。原始文件 {item['root']}/training.jsonl 的 SHA-256 为 {item['summary']['history_sha256']}。"
        ]
    lines += [
        "",
        f"冻结报告代码 {d['git']}，硬件 {d['hardware']}。数据清单 SHA-256 为 {d['manifest']}，统计文件 SHA-256 为 {digest}。",
        "",
        "[完整报告](../artifacts/final/report.md) · [统计数据与逐文件摘要](../artifacts/final/statistics.json) · [返回项目](../README.md)",
        "",
    ]
    return "\n".join(lines)


def generate():
    digest = confirm(OUT)
    data = read(OUT / "statistics.json")
    if data["bootstrap"]["draws"] != 20_000 or set(data["m3"]["arms"]) != {"2", "3"}:
        raise ValueError("unexpected design")
    readme, notes_path, reproduce = (
        Path(p) for p in ("README.md", "docs/RESULTS.md", "docs/REPRODUCE.md")
    )
    if not reproduce.exists():
        old = readme.read_text()
        if not old.startswith("# verl-SQLAgent · M1"):
            raise ValueError("not the M1 technical overview")
        tail = old[old.index("## site 数据与备份") :].replace(
            "(docs/VERL_COMPAT.md)", "(VERL_COMPAT.md)"
        )
        prefix = """# 数据复核、运行环境与快照恢复

本页先说明主线的复核方法，后半部分保留了 M1 的操作记录。paired 只承担数据准备和 CPU 验证。本次训练和正式评测在 site 上完成，两个环境的二进制包不可混用。

## 先核对结果

正式指标的分母、配对差和原始记录路径见[冻结报告](../artifacts/final/report.md)。发布仓可以直接核验主表和八个图像文件。

~~~bash
(cd artifacts/final && sha256sum --check SHA256SUMS)
~~~

持久盘的每份快照都有独立的 SHA256SUMS、project.bundle 和 source 目录。先在快照根目录运行 sha256sum --check --quiet SHA256SUMS。复核原始证据时，在空目录内从 bundle 的 main 恢复代码，再把快照的 artifacts、data 目录放到恢复后的项目根目录，快照的 logs 对应运行时的 .machine/logs。不要在快照原件中启动新实验。从恢复出的项目根目录可运行以下命令。

~~~bash
sha256sum --check --quiet artifacts/m1/evidence.sha256
(cd artifacts/final && sha256sum --check --quiet SHA256SUMS)
~~~

## 对照代码和原始记录

- 训练过程看 scripts/run_train_verl.py、每臂的 training.jsonl 和 rollout-步骤-0.json。验证曲线和选中权重记录在 selected.json。回放核对入口为 scripts/replay_updates.py、scripts/replay_signal_cpu.py。
- 冻结终评的命令入口为 scripts/run_eval_all.py。统计文件的 inputs 中有 16 份原始输出的路径、SHA-256、对应提交、适配器和轨迹数。保留 M2 的已完成输出，M4 只补缺少的部分。每臂每题仅用一次贪心结果，300 道采样题另外保留每题八次的结果。
- src/verl_sqlagent/eval/pairing.py 按数据库与题号匹配，final_metrics.py 复算采样正确率、投票和状态转移，row_audit.py 生成临时副本。final_report.py 生成主线报告，scripts/document_main.py 从核验过的统计文件提取本页所用的结果。
- 测试集的数据库摘要、标准查询缓存和原始权重需要另行备齐。绝对路径、授权时段和设备检查针对原始运行实例。CPU 测试和查看发布报告均无需远程算力。

发布仓仅包含汇总和代码，检查原始证据需要快照内的日志和数据清单。私有快照的 Git bundle 仅含 main 的已提交源码，完整数据库和模型底座另行提供。SINGLE 运行时使用项目内的 Python 3.10 环境，依赖和兼容限制详见 [M1 报告](M1_REPORT.md)。CPU 验证的 uv 锁文件对应 Python 3.12。

"""
        reproduce.write_text(prefix + tail)
    readme.write_text(compact(data, digest))
    notes_path.write_text(notes(data, digest))
    for p in (readme, notes_path):
        if p.read_text().count(digest) != 1:
            raise ValueError("missing digest")
        print(p, rt.sha(p), flush=True)


if __name__ == "__main__":
    generate()
