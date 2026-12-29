# verl-SQLAgent

[查看 Scaled-v2 加量实验](artifacts/scaled_v2/REPORT.md) · [五组统计与置信区间](artifacts/scaled_v2/statistics.json)

加量实验第 40 步在 val-200 答对 124 题，BIRD-dev、Spider-dev 和 Spider-Realistic 分别为 47.20%、68.47% 和 62.80%。主线 Arm 3 在三套题上仍有最高的贪心执行准确率。加量实验按主线 BIRD-dev 选择了算法，该集结果用于探索。下文保留 M5 主线结论。

用强化学习训练 Qwen3-4B-Instruct-2507 检查 SQLite 数据库、读取报错或空结果，再提交 SQL。模型最多调用四次只读工具。训练时，数据库返回的内容只作下文的输入，模型对这些观察内容的直接损失梯度为零。

## 主要发现

**轮级训练在 BIRD-dev 的 1,534 道题中答对 768 道，执行正确率为 50.07%。** 多轮底座为 39.24%，各探索轮共用终局奖励的 GRPO 为 45.96%。轮级训练相对这两个参照分别变化 +10.82 [+7.50, +13.59] 和 +4.11 [+1.98, +6.05] 个百分点。方括号内为同题配对的 95% 置信区间。

**单轮底座是更强的参照。** 直接写 SQL 的模型在 BIRD-dev 已有 44.26%。轮级训练相对它为 +5.80 [+2.16, +10.24] 个百分点，整个区间都高于零。在 Spider-dev 和 Spider-Realistic 上，对应差值为 +1.35 [-2.85, +5.22] 和 +3.54 [-1.29, +8.47] 个百分点。这两个区间都覆盖零。每种训练各运行一个种子，增益能否跨种子稳定仍待验证。

### 未见数据库的贪心解码结果

每格列出执行正确率 EX 的百分数与 95% 置信区间。EX 检查 SQL 执行后得到的行集合是否与标准答案相同。

| 数据集 | 题数 | 单轮底座 0a | 多轮底座 0b | 整轨训练 2 | 轮级训练 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BIRD-dev | 1534 | 44.26 [34.23, 53.21] | 39.24 [30.02, 47.44] | 45.96 [35.30, 55.23] | 50.07 [38.16, 60.45] |
| Spider-dev | 1034 | 70.89 [62.58, 79.73] | 57.45 [50.58, 65.38] | 63.83 [56.04, 71.72] | 72.24 [63.87, 80.55] |
| Spider-Realistic | 508 | 63.58 [50.98, 78.97] | 50.98 [41.22, 63.41] | 60.43 [50.07, 73.97] | 67.13 [56.05, 79.71] |

![三个数据集上的执行正确率](artifacts/final/figures/01_execution.svg)

区间在每个数据集内按数据库整库配对重抽 20,000 次。标准 SQL 不能执行时该题计零。三个数据集采用相同的行集合判分，Spider 系列没有使用官方测试套件。Spider-Realistic 与 Spider-dev 存在共用数据库。

## 怎么读这个实验

1. **先看工具本身。** 0a 与 0b 使用同一底座。0a 直接给 SQL，0b 可以查询数据库。直接给模型工具可能增加无效交互。判断强化学习的作用要同时看两个参照。
2. **再看训练。** 2 与 3 都从原始底座开始，共用 160 题，每题采样 8 次，各更新 80 步。每 20 步仅按独立验证集的 200 题选权重，分数相同取较早的一步。没有使用监督微调数据，Arm 1、4 记为 N/A。
3. **最后看新办法。** 3 相对 2 同时加入轮级计分和空轮过滤。两者的独立效果还需拆开验证。错误修复率只描述先遇到相应反馈的题，不能单独证明模型学会了纠错。

**准确率与成本。** 在 BIRD-dev，平均每题工具调用数从整轨训练的 1.55 次增加到轮级训练的 2.05 次。工具与格式合规率从 98.63% 变为 92.11%。训练单步用时从 131.3 秒增加到 145.0 秒。

## 报告与代码

- [冻结结果与图表](artifacts/final/report.md) · [统计数据](artifacts/final/statistics.json) · [结果与误差分析](docs/RESULTS.md)
- [环境和数据检查](docs/M1_REPORT.md) · [底座与整轨训练](artifacts/m2/report.md) · [配对消融](artifacts/m3/report.md)
- [veRL 接口核对](docs/VERL_COMPAT.md) · [训练设置](docs/TRAINING.md) · [复核与恢复说明](docs/REPRODUCE.md)
- [只读 SQLite 执行器](src/verl_sqlagent/env/sqlite_sandbox.py) · [工具](src/verl_sqlagent/tools/sqlite_tool.py) · [奖励](src/verl_sqlagent/rewards/verl_reward.py) · [训练](scripts/run_train_verl.py) · [评测](scripts/run_eval_all.py)

## CPU 离线检查

在已备好依赖的环境中运行以下命令。冒烟脚本只使用合成数据库和预设回复，不计入上表。真实测量在单卡环境 上完成，仅公开汇总。

~~~bash
uv run pytest -q
uv run ruff check src scripts tests
uv run python scripts/run_smoke_cpu.py --out artifacts/cpu_smoke
~~~

