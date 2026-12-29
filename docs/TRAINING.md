# 同预算训练与结果复核

Arm 2 与 Arm 3 共用一份冻结训练清单。评估端的准确率只描述冻结结果，选点只读取 val-200。M1 的上游接口与队列验证见 [VERL_COMPAT.md](VERL_COMPAT.md)。本文补充后续实测和复核方法。

## 训练预算与起点

两臂都从同一份冻结的 Qwen3-4B-Instruct-2507 开始。种子 42，按库隔离，训练只用 BIRD-train。全部 5,834 条可用训练样本先一次性打乱，固定使用前 160 题，每步 2 题，每题 8 条候选。验证题固定 200 道。训练总预算为 80 步，每 20 步先保存轻量权重再整套验证，同分取更早一步。没有根据奖励过滤或重新抽组，以免两臂实际使用的题目不同。

每次更新必须同时有非零梯度范数和 vLLM 端 LoRA 矩阵摘要变化，才能计为有效更新。相同奖励的组仍可能受 KL 项和优化器动量影响。因此单列全对、全错、全无效、仅格式扣分有差异、执行对错混合五类。零方差组按实际结果奖励计算，另报执行结果全同的比例。

启动前读取两份完整解析后的 Hydra 配置。除实验名称、输出路径和臂标记外，允许的区别仅为估计器及其两个系数、奖励管理器的来源和类名及模块路径、输出适配器的配置路径。首次同步后核对 vLLM 读取的两组初始矩阵摘要，逐步核对问题 ID、同组 8 条、使用的权重版本以及 LoRA 同步。相同种子和输入控制实验条件，异步工具和算子调度仍可能造成采样差异。

## 信号如何进入队列

1. 两臂均使用同一份 Parquet，agent_name 均为 tool_agent。Arm 3 的 Ray 工作进程通过 actor_rollout_ref.rollout.agent.agent_loop_config_path 读取 configs/agent_credit.yaml，按同名条目选择项目内 CreditLoop。它调用原生 ToolAgentLoop.run，只检查返回的掩码、标记观察段来源并替换输出类型。生成、工具执行、截断与损失路径保持一致。
2. reward.reward_manager.source 取 importlib，name 取 CreditManager，module.path 为 pkg://verl_sqlagent.rl.credit_plugin。管理器调用上游 NaiveRewardManager.run_single 和两臂共用的 outcome.compute_score，保留完整轨迹的格式审查与终局 EX。遗漏的调用标签会导致整轨无效，即使最后一段单看能解析。终局始终为 1、0 或 −0.2。
3. 合法探索的信息只来自 SQLiteTool 的执行记录。把观察文本的固定开头与该记录对齐，避免将第一行返回的空集提示误读成非空成功，也不会从结果单元格推断状态。恢复为非空取 +0.05，首次非空取 +0.03，重复或未修复报错取 −0.05，其他取 0。无效工具轮用保留值 −0.01 表示，解码后变成空轮，信号为零，排除在探索均值外。
4. 原生流式队列先计算 reward，再调用 AgentLoopOutput.as_dict。项目子类只在训练时将上述信息写在对应助手段的最后一个 token。终局、观察段和填充位置不写探索信号。验证队列始终只含终局分数。
5. 驱动和 Ray 训练进程都在初始化 trainer 前导入注册函数。mt_sql_credit 从 token_level_rewards 解出轮次，先分离最后的终局分数，再计算同题组内的结果均值和有效探索均值。正优势空轮截到零，观察段优势为零。原始训练队列里 rm_scores 的总和可含传输值，报告中的执行准确率、奖励分组和选点只用终局结果。
6. 每步的 credit_proof 从解码段和工具记录复算信号位置，核对队列中实际的整段优势。反向钩子检查 d(loss)/d(logp) 在每个观察 token 上均为零。工具观察仍属于后续作答的上下文。

## 不占用加速卡的实测

原实验在单卡环境中使用 `scripts/single_env.sh`。公开脚本保留了检查流程，部署变量均为示例。该脚本默认隐藏加速卡，进入 GPU 入口后还会检查机器身份、时间、健康状态和空闲情况。CPU 检查额外设置 VLLM_PLUGINS 为空，厂商配置导入时只提供静态架构标记。合成队列用的生成客户端只回复固定字符串，Ray 资源表的 GPU 数为 0。真实生成进程不会用到这些 CPU 测试替身。

- scripts/check_credit_queue.py 在本地 Ray 上用真实 veRL V1 流程发送 8 条合成训练轨迹和 1 条验证轨迹。探针输出见 artifacts/m2/queue_cpu.json。同一示例的探索值为 0.03、−0.05，终局为 1，验证时对应为 0、0、1。
- scripts/replay_signal_cpu.py 只读取训练轨迹，逐步校验传递、排序和退化等价。Arm 2 训练目录下的 signal_replay.json 记录 1,280 条轨迹、1,901 个观察段和 76 个空轮。非空轮 165,440 个 token 在 gamma=1、lam=0 时与原生 Dr. GRPO 的最大误差为 0。只做反向传播检查，没有优化器更新。这是传输和数值验证，无法预测 Arm 3 准确率。
- scripts/check_vllm_lora.py 通过厂商的 LoRAModel.from_local_checkpoint 读取轻量权重，仅在 CPU 验证期间关闭锁页内存探测。逐个比较全部 504 个矩阵。实际加载结果另由冻结推理进程的 add_lora 和 list_loras 核对。
- scripts/replay_updates.py 从训练原始记录独立检查同题分组、梯度、权重变化及终局分数。step 的耗时覆盖生成、训练与同步，验证和初始化另计。利用率是系统设备采样均值，未对缺失时间补值。
