# verl-SQLAgent

**模型在数据库中查错了，下一步该怎么改？** 这个项目在 veRL 里给 Qwen3-4B-Instruct-2507 接入只读 SQLite 工具。模型可以先查表、看报错、换条件，最多探索四次，再提交最终 SQL。

[主线报告](artifacts/final/report.md) · [结果解读](docs/RESULTS.md) · [逐轮优势代码](src/verl_sqlagent/algo/mt_sql_credit.py) · [加量实验](artifacts/scaled_v2/REPORT.md) · [本地验收](docs/REPRODUCE.md)

**主要结果**　BIRD-dev 的 11 个未见数据库共 1,534 题。相同训练预算下，整条轨迹共享终局分数的 GRPO 答对 705 题，逐轮分配奖励并过滤无效轮次的方案答对 768 题。执行正确率从 **45.96% 提高到 50.07%**，配对差为 **+4.11 个百分点**，95% 区间为 [+1.98, +6.05]。

**代价和局限**　平均每题工具调用次数从 1.55 增至 2.05，格式合规率从 98.63% 降至 92.11%。每个训练配置只跑了一个种子。区间反映测试数据库的差异，不能估计换种子重训后的波动。

## 一条轨迹如何训练

1. **执行。** [只读工具](src/verl_sqlagent/tools/sqlite_tool.py)返回错误、空结果或少量预览行。[终局评分](src/verl_sqlagent/rewards/verl_reward.py)独立执行最终 SQL，与标准结果比对。能查出数据不代表答对问题。
2. **分配。** 对同一问题的 8 次尝试做组内比较。重复查询、修复报错和普通成功得到不同的局部信号。[消息传递](src/verl_sqlagent/algo/transport.py)分开存放终局与过程信息，防止信号重复计入总分。
3. **更新。** [优势函数](src/verl_sqlagent/algo/mt_sql_credit.py)只给助手生成的位置分配优势。工具回复作为后续输入，其自身的对数概率不参与策略损失。两臂合计核查 299,874 个观察 token，这些位置的直接梯度最大绝对值为 0。

## 未见数据库上的执行正确率

表中给出执行正确率（EX，%）和 95% 置信区间。EX 检查 SQL 执行后得到的行集合是否与标准答案相同。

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

**与直接回答比较。** 轮级训练相对单轮底座在 BIRD-dev 上提高 5.80 个百分点，95% 区间为 [+2.16, +10.24]。在 Spider-dev 和 Spider-Realistic 上分别提高 1.35 和 3.54 个百分点，两个区间都包含 0。

### 加大批量后，三套题的分数都下降了

[Scaled-v2](artifacts/scaled_v2/REPORT.md) 将每步题数从 2 增至 8，改用种子 1042，实际完成 57 步。验证集选中第 40 步，BIRD-dev 得分 47.20%，Spider-dev 68.47%，Spider-Realistic 62.80%。三个点估计均低于主线的轮级方案。BIRD-dev 的配对差区间覆盖零，且它参与过该轮方案选择。训练题、种子、批量和步数一起变化，无法单独归因为数据量。

[五组统计与区间](artifacts/scaled_v2/statistics.json) · [主线与加量结果图](artifacts/scaled_v2/figures/comparison.svg)

## 报告与代码

- [冻结结果与图表](artifacts/final/report.md) · [统计数据](artifacts/final/statistics.json) · [结果与误差分析](docs/RESULTS.md)
- [环境和数据检查](docs/M1_REPORT.md) · [底座与整轨训练](artifacts/m2/report.md) · [配对消融](artifacts/m3/report.md)
- [veRL 接口核对](docs/VERL_COMPAT.md) · [训练设置](docs/TRAINING.md) · [复核说明](docs/REPRODUCE.md)
- [只读 SQLite 执行器](src/verl_sqlagent/env/sqlite_sandbox.py) · [工具](src/verl_sqlagent/tools/sqlite_tool.py) · [奖励](src/verl_sqlagent/rewards/verl_reward.py) · [训练](scripts/run_train_verl.py) · [评测](scripts/run_eval_all.py)

## CPU 本地验收

使用 Python 3.12 与 uv。首次安装需要下载依赖。以下检查覆盖执行器、优势计算、观察掩码和统计。合成流程使用临时数据库与预设回答，结果与上表的训练评测分开存放。

```bash
uv sync --locked
uv run ruff check src scripts tests
uv run pytest -q
uv run python scripts/run_smoke_cpu.py --out artifacts/cpu_smoke
python3 scripts/verify_publication.py
```

原始数据库、模型、逐题回答和运行日志不随仓库分发。训练集与评测集按数据库隔离。硬件检查示例不会授权新作业。原始实验的提交与公开副本各自维护，见[发布说明](PUBLICATION.md)。
