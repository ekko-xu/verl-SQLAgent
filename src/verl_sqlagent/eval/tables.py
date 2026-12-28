"""Markdown renderers shared by sealed comparison tables. No implicit test selection."""

NAMES = {
    "test_bird": "BIRD-dev",
    "test_spider": "Spider-dev",
    "test_spider_real": "Spider-Realistic",
}
LABELS = {
    "all": "全部",
    "simple": "简单",
    "moderate": "中等",
    "challenging": "困难",
    "non_empty": "非空标准结果",
    "executable": "标准 SQL 可执行",
}
DEFAULT = ("0a", "0b", "2", "3")
DEFAULT_DIFF = ("0b-0a", "2-0b", "2-0a", "3-2", "3-0b", "3-0a")


def interval(item, scale=100, plus=False, precision=2):
    if not item or item["estimate"] is None:
        return "N/A"
    template = f"{{:{'+' if plus else ''}.{precision}f}}"
    p, low, high = (template.format(scale * v) for v in (item["estimate"], *item["ci95"]))
    return f"{p} [{low}, {high}]"


def rate(x, digits=2):
    return f"{x:.{digits}%}" if x is not None else "N/A"


def table(columns, records):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"

    out = [row(columns), row(["---"] + ["---:"] * (len(columns) - 1))]
    for values in records:
        if len(values) != len(columns):
            raise ValueError("missing cells in results")
        out.append(row(values))
    return out + [""]


def diff_text(entry):
    low, high = entry["ci95"]
    direction = (
        "区间整体高于零"
        if low > 0
        else "区间整体低于零"
        if high < 0
        else "区间覆盖零，方向仍不确定"
    )
    return f"{entry['estimate'] * 100:+.2f} 个百分点，{direction}"


def panels(data, arms=DEFAULT, deltas=DEFAULT_DIFF):
    full = []
    diffs = []
    gold = []
    for key, label in NAMES.items():
        z = data["greedy"][key]
        for mode in ("all", "simple", "moderate", "challenging", "executable", "non_empty"):
            if mode not in z["rates"]:
                continue
            block = z["rates"][mode]
            x = block["intervals"]
            title = f"{label} · {LABELS[mode]}"
            full.append(
                [title, f"{block['n']} / {block['databases']}", *(interval(x[a]) for a in arms)]
            )
            if mode in {"all", "simple", "moderate", "challenging", "non_empty"}:
                diffs.append([title, *(interval(x[k], plus=True) for k in deltas)])
        total = z["rates"]["all"]
        gold.append(
            [
                label,
                total["n"],
                z["unexecutable"],
                z["empty_gold"],
                rate(z["empty_gold"] / total["n"]),
                *(total["correct"][a] for a in arms),
            ]
        )
    lines = [
        "## 冻结贪心评测",
        "",
        "EX 指预测 SQL 与标准 SQL 在同一数据库上得到相同的行集合。行顺序和重复次数不计，列顺序保留。"
        "主表分母包含整套题，标准 SQL 无法执行时该题计零。另列能执行的题以及剔除空集后的非空 EX。",
        "",
        "下表为百分数与 95% 区间。题数和库数均指该行实际覆盖的范围。",
        "",
    ]
    lines += table(["数据与分组", "题 / 库", *arms], full)
    lines += [
        "### 同题配对差值",
        "",
        "表头按前一臂减后一臂读取，单位为百分点。每个区间由两臂在同一组重抽数据库上的差值直接计算。",
        "",
    ]
    lines += table(["数据与分组", *deltas], diffs)
    lines += ["### 分母和答对题数", "", "空结果占比以全部题为分母。最后几列是各臂的正确题数。", ""]
    lines += table(["集合", "总数", "标准 SQL 失败", "标准结果为空", "空集占比", *arms], gold)
    return lines


def sampler(data, arms=DEFAULT, deltas=DEFAULT_DIFF):
    lines = ["## 同题采样八次", ""]
    k = data.get("sampling")
    if not k:
        return lines + ["本次未运行，记为 N/A。", ""]
    panel = k["panel"]
    lines += [
        f"固定抽取 BIRD-dev {panel['n']} 题，覆盖 {len(panel['by_db'])} 个数据库。"
        f"简单、中等、困难题分别为 {panel['by_difficulty']['simple']}、"
        f"{panel['by_difficulty']['moderate']}、{panel['by_difficulty']['challenging']} 道。"
        "每臂每题采样 8 次，温度 0.8，top-p 0.95，各臂共用相同的题目和采样种子。",
        "",
        "Pass@1 是八次中随机取一次的期望正确率。Pass@8 只问八次中是否至少有一次答对，部署时无法直接知道哪次是对的。"
        "执行投票按返回的行集合分组，忽略执行失败，选票数最多的一组，平票取采样序号最早的一组。没有有效票的题计零。",
        "",
    ]
    measures = {
        "pass1": "Pass@1",
        "pass8": "Pass@8",
        "vote8": "执行投票@8",
        "mixed": "同题有对有错",
        "first_draw": "第 1 次采样",
    }
    lines += table(
        ["指标（%）", *arms],
        [
            [label, *(interval(k["metrics"][m]["intervals"][a]) for a in arms)]
            for m, label in measures.items()
        ],
    )
    lines += table(
        ["差值（百分点）", *deltas],
        [
            [label, *(interval(k["metrics"][m]["intervals"][d], plus=True) for d in deltas)]
            for m, label in measures.items()
            if m in ("pass1", "pass8", "vote8")
        ],
    )
    rows = []
    for a in arms:
        z = k["within_arm"][a]["intervals"]
        counts = k["counts"][a]
        rows.append(
            [
                a,
                interval(z["greedy"]),
                interval(z["pass8-pass1"], plus=True),
                interval(z["vote8-pass1"], plus=True),
                counts["ties"],
                counts["no_vote"],
            ]
        )
    lines += table(
        [
            "臂",
            "同子集贪心 EX（%）",
            "Pass@8 减 Pass@1（百分点）",
            "投票减 Pass@1（百分点）",
            "平票题",
            "无票题",
        ],
        rows,
    )
    return lines


def recovery(data, arms=DEFAULT):
    lines = [
        "## 首次工具反馈与最终正确率",
        "",
        "首次报错、首次空结果的分母是使用过工具的题。报错后答对、空结果后答对的分母是首次反馈属于该状态的题。"
        "重复率按重复查询次数除以全部工具调用次数计算。交互轮数含最后的作答。"
        "没有调用工具的题单列，分母为零时写 N/A。各臂使用工具的题目可能不同，条件比例仅描述行为。",
        "",
    ]
    metrics = {
        "used_tool": "使用工具（%）",
        "first_error_rate": "首次报错（%）",
        "first_empty_rate": "首次空结果（%）",
        "error_to_pass": "报错后答对（%）",
        "empty_to_pass": "空结果后答对（%）",
        "mean_turns": "平均交互轮数",
        "mean_tool_calls": "平均调用次数",
        "repeat_rate": "重复查询率（%）",
        "format": "提交格式合法（%）",
        "compliance": "格式及工具协议合规（%）",
        "assistant_tokens": "平均生成 token 数",
        "grading_ms": "平均判分耗时（毫秒）",
    }
    for key, label in NAMES.items():
        z = data["behavior"][key]
        lines += [f"### {label}", "", "每个格子列出最终答对题数 / 该状态题数。", ""]
        rows = []
        for state, title in (
            ("ERROR", "报错"),
            ("EMPTY RESULT", "空结果"),
            ("OK", "非空结果"),
            ("NO TOOL", "未用工具"),
        ):
            cells = [z["arms"][a]["matrix"][state] for a in arms]
            rows.append(
                [
                    title,
                    *(
                        f"{v['pass']} / {v['total']}" if v["total"] else "N/A（0 题）"
                        for v in cells
                    ),
                ]
            )
        lines += table(["首次状态", *arms], rows)
        lines += table(
            ["指标", *arms],
            [
                [
                    title,
                    *(
                        interval(z["metrics"][m]["intervals"][a], 100 if "（%）" in title else 1)
                        for a in arms
                    ),
                ]
                for m, title in metrics.items()
            ],
        )
    return lines


def audit(data, arms=DEFAULT, deltas=DEFAULT_DIFF):
    lines = ["## 行扰动复核", ""]
    z = data.get("audit")
    if not z:
        return lines + ["本次未运行，记为 N/A。", ""]
    removed = sum(v["removed"] for v in z["tables"].values())
    lines += [
        f"BIRD-dev 预先固定的 {z['n']} 题覆盖 {z['db_count']} 个库。逐库复制后按主键或内部行号排序，"
        "使用种子 42 分页抽样，每张非空普通表删除行数的十分之一，向下取整，至少一行。"
        f"共删除 {removed:,} 行。保持表结构不变，执行前后分别校验原库和副本摘要。"
        "副本改为只读后，重新执行同一问题的标准 SQL 和各臂已冻结的预测 SQL。",
        "",
        f"原库与副本上的标准 SQL 均能执行的有 {z['evaluable']} 题，"
        f"其中 {z['changed']} 题的标准结果真的发生了变化。保留率指原本答对的题中，扰动后仍答对的比例。"
        "扰动可能破坏表间参照关系，个别查询还可能存在排序并列。变化可以提示偶然匹配，不能单凭一次扰动判定作弊。",
        "",
    ]
    kinds = {
        "before": "原库 EX",
        "after": "扰动 EX",
        "retention": "原本答对后仍答对",
        "on_changed_before": "标准结果改变题的原库 EX",
        "on_changed_after": "标准结果改变题的扰动 EX",
        "on_changed_retention": "标准结果改变题的保留率",
    }
    lines += table(
        ["指标（%）", *arms],
        [[t, *(interval(z["metrics"][k]["intervals"][a]) for a in arms)] for k, t in kinds.items()],
    )
    lines += table(
        ["差值（百分点）", *deltas],
        [
            [t, *(interval(z["metrics"][k]["intervals"][d], plus=True) for d in deltas)]
            for k, t in kinds.items()
        ],
    )
    lines += table(
        ["臂", "对→对", "对→错", "错→对", "错→错", "标准结果改变且原本答对"],
        [
            [
                a,
                *(z["counts"][a][k] for k in ("pass_pass", "pass_fail", "fail_pass", "fail_fail")),
                int(z["metrics"]["on_changed_retention"]["intervals"][a]["denominator"]),
            ]
            for a in arms
        ],
    )
    return lines


def methods():
    return [
        "## 统计口径",
        "",
        "每个测试集及难度分组各自按 db_id 整库有放回地抽样 20,000 次，种子为 42。"
        "同一次抽样的所有模型使用相同数据库和题目。每次按抽中的题数重算比例，取第 2.5 和 97.5 百分位组成 95% 区间。"
        "条件指标分母为零的重抽样本不参与该区间，实际有效次数写在 statistics.json。"
        "这些区间描述给定训练结果下数据库构成带来的不确定性，没有覆盖重新训练的随机性，也没有校正多重比较。",
        "",
        "Spider-Realistic 与 Spider-dev 有共用的库，两个分数分别列出。所有结果都用本项目统一的 SQLite 行集合匹配，"
        "Spider 系列未运行官方测试套件，不宜直接对照官方榜单。",
        "",
    ]
