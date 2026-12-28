# 工具与训练接口验收

## 数据冻结

data/processed/splits_manifest.json 的 SHA-256 为 70e8c9cecfd5780e1cad6a647ba61fe88759e3b99764c1167f7a0eaafed347a4。训练、验证、BIRD-dev、Spider 家族之间逐对核对 db_id 和库文件 SHA-256，均无交集。Spider-Realistic 按计划复用 Spider-dev 的 19 个库。测试集仅做标准 SQL 预执行，全量保留。
| 切分 | 库 | 原始 | 保留 | 可执行 | 超时 | 其他错误 | 成功但超过 2 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 60 | 5891 | 5834 | 5834 | 18 | 22 | 17 |
| val | 9 | 710 | 705 | 705 | 0 | 5 | 0 |
| test_bird | 11 | 1534 | 1534 | 1526 | 7 | 1 | 0 |
| test_spider | 20 | 1034 | 1034 | 1032 | 0 | 2 | 0 |
| test_spider_real | 19 | 508 | 508 | 506 | 0 | 2 | 0 |


训练集的其他错误中，18 题超过 10 万行保护上限，4 题触发内存保护。验证集 5 题和 BIRD-dev 1 题超行数上限。两套 Spider 各有 2 条标准结果含无法解码为 UTF-8 的文本。按预案单独列出，未改库、未改题。

BIRD filtered 训练源无官方难度字段，保留 unknown。种子 42 整库分成 60 和 9 库。验证子集按各库有效样本量用最大余数法固定分配，所选题不看模型结果。完整验证集与 val-200 的表结构全部保留。训练集有 367 题压缩 DDL 格式，383 题保留全表索引和部分定义，问题与证据完整保留。Parquet 行数和校验见 data/processed/exports.json。

## 沙箱与判分

探索只取 11 行，最多显示 10 行。判分取完整结果，超出 100,000 行或 64 MiB 返回保护错误。每个进程的沙箱池至多有四个按需建立的 worker，SQL 内限 3 秒，外层 5 秒。超时回收并重建。工具超预算仍计次，最终答复中夹带未执行工具调用会被拒绝。

val-200 标准 SQL 回放，仅测开销。首次判分均值 46.04 ms，中位数 1.73 ms，P95 208.61 ms。复核观察最大值为 10 行、702 字符、250 tokens。
- 探索复测 200 次，均值 37.02 ms，中位数 2.13 ms，P95 182.51 ms，低于 5 ms 的有 133 次。
- 判分复测 200 次，均值 43.64 ms，中位数 1.60 ms，P95 196.29 ms，低于 5 ms 的有 136 次。

判分均值未达到 5 ms 的工程目标，保持原有筛选标准。回放不计为模型 EX。

## veRL 插件与 CPU 检查

详见 docs/VERL_COMPAT.md。真实 Ray 进程和 TransferQueue 的合成对照中，仅换 RewardManager 时三个轮末为 [0, 0, 1]。增加项目内的输出类型后为 [0.03, −0.01, 1]，86 个工具观察 token 的奖励均为 0。没有改动 veRL。M3 已获准使用项目内的输出适配器、RewardManager 与估计器，须单独保护终局 EX。

~~~text
e9de6eaadefd318d1081b18170550e8faf97c30b
uv run pytest -q
........................................................................ [ 64%]
.......................................                                  [100%]
111 passed in 11.07s
uv run ruff check src scripts tests
All checks passed!
uv run python scripts/run_smoke_cpu.py --out artifacts/cpu_smoke
[CPU SMOKE ONLY - NOT REAL BENCHMARK]
split verification OK | 5 synthetic splits | 3 validation questions
CPU mock | 24 trajectories | 36 tool calls | observation mask nonzero=0 | max abs gradient=0.0
EX + recovery + row perturbation OK | bootstrap=20000 | 4 SVG + 4 PNG
PASS | artifacts/cpu_smoke/report.md | artifacts/cpu_smoke/statistics.json
~~~

## Day-0 两步合成库检查

原始目录为 artifacts/m1/day0/20261228-074035。代码提交 da69564e37dd7042ae2dfe12ecce39ff937c444e。

有效更新 2/2，零方差组比例 25.00%。共 19337 个助手 token，12765 个被屏蔽 token。平均绝对 logprob 差 0.0081040，门槛小于 0.015。

观察位置最大梯度绝对值 0，助手位置最大值 9.57330412e-05。梯度指真实反向传播中损失对本位置 logprob 的导数。观察仍可作为后续生成的上下文。

三条完整合成库真实生成轨迹、分段及逐 token 掩码在该目录的 examples.txt，原数组见 traces-*.jsonl 和 actor-*.jsonl。

每步用时截至权重同步完成，显存单位为 MiB。整卡峰值来自约 0.4 秒间隔的 DEVICE sysfs mem_info_vram_used 采样，可能漏掉更短的尖峰。
- 第 1 步用时 364.62 秒，平均绝对 logprob 差 0.0069036，工具观察 83 次，适配器 B 矩阵摘要变化为 True。
- 第 2 步用时 302.54 秒，平均绝对 logprob 差 0.0091799，工具观察 95 次，适配器 B 矩阵摘要变化为 True。
- actor rank 0 的 PyTorch allocated / reserved 峰值为 15913.1 / 26746.0 MiB。
- 物理卡 0 整卡采样峰值 47151 MiB。

核验项 {"two_steps_oom_free": true, "adapter": true, "observation_mask": true, "zero_gradient": true, "logp": true}

## Day-1 冻结模型验证

原始目录为 artifacts/m1/day1/20261228-075735，代码提交 b35af60d0ca94d67dd89aa28741ab90be373d92b。模型冻结，更新 0 步，无训练端 logprob。单轮贪心，多轮每题 8 次独立采样，温度 0.8，top_p 0.95。按题配对，在同一验证来源内按 9 个 db_id 整库重采样 20,000 次，种子 42。仅有 9 个库，区间不能替代终评。
| 指标 | 点估计 | 95% 区间 |
|---|---:|---:|
| 单轮 EX | 59.50% | 51.27 到 69.19% |
| 多轮 Pass@1 | 40.00% | 33.25 到 47.50% |
| 多轮 Pass@8 | 58.00% | 52.63 到 63.69% |
| Pass@8 减 Pass@1 | 18.00 pp | 15.51 到 20.63 pp |
| Pass@1 减单轮 EX | -19.50 pp | -30.86 到 -11.38 pp |
| 多轮首样本 EX | 37.00% | 29.09 到 46.88% |
| 有对有错的组 | 38.00% | 31.37 到 44.06% |
| 奖励零方差组 | 40.50% | 31.78 到 51.04% |
| 最终答案合规 | 77.12% | 73.65 到 80.19% |
| 格式及工具协议合规 | 77.12% | 73.65 到 80.19% |
| 实际用过工具 | 100.00% | 100.00 到 100.00% |
| 实际用过工具且合规 | 77.12% | 73.65 到 80.19% |


Pass@1 为全部候选正确率，Pass@8 为每题至少有一次正确的比例。合法直接作答允许零次工具调用。只要调用了工具，就要求每轮一个合法请求、实际执行且不超过四次。SQL 探索报错本身不判协议违规。混合组按 EX 计算，零方差组按实际奖励计算，格式错误为 −0.2。

计数为 {"base_correct": 119, "multi_correct": 640, "any_correct": 116, "mixed": 76, "compliant": 1234, "tool_calls": 2340, "tool_status": {"ERROR": 365, "OK": 1819, "EMPTY RESULT": 156}, "valid_calls": 2340, "assistant_tokens": 248142}。整卡峰值为 {'0': 46109} MiB。

核验项 {"base_range": false, "pass_gap": true, "mixed_groups": true, "format_and_tool": true}。

原定目标为单轮 EX 25%–55%、Pass@8 与 Pass@1 相差至少 15 个百分点、混合组至少 35%、合规至少 70%。本次用户指定低于 8 个百分点或混合组低于 20% 硬止损。合规率不足 70% 时要求统一的纯训练集格式热身。

