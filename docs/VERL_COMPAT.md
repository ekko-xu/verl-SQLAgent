# veRL 接口与多轮奖励

以下接口按实验时的 veRL 0.10.0.dev0 核对。后续发行版可能调整参数，接入前要复查相应源码。

## 工具

`verl/tools/base_tool.py:24–93` 定义 `verl.tools.base_tool.BaseTool`。类型在 `verl.tools.schemas`，包括 `OpenAIFunctionToolSchema` 以及 `ToolResponse(text: str | None = None, image: list | None = None, video: list | None = None)`。以下签名省略 self。

```python
__init__(config: dict, tool_schema: OpenAIFunctionToolSchema)
get_openai_tool_schema() -> OpenAIFunctionToolSchema
async create(instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]
async execute(instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]
async calc_reward(instance_id: str, **kwargs) -> float
async release(instance_id: str, **kwargs) -> None
```

`verl.tools.tool_registry.initialize_tools_from_config(tools_config_file)` 读取 `tools[].class_name`、`config.type=native` 和 `tool_schema`。这里的函数参数名不是 Hydra 键。见 `tool_registry.py:55–78`。

`verl.experimental.agent_loop.tool_agent_loop.ToolAgentLoop` 用 `@register("tool_agent")` 注册。构造函数为 `__init__(self, *args, tools: Optional[ToolListWrap] = None, **kwargs)`，入口为 `async run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput`。读 `raw_prompt` 和 `tools_kwargs`。实际调用链见该文件 131–212、290–325、443–518 行及 `verl/utils/dataset/rl_dataset.py:387–409`。

1. 每条数据带 `agent_name=tool_agent`。数据集把 `extra_info.tools_kwargs` 提升到顶层。数据库位置仅由受信数据的 `execute_sql.create_kwargs.db_path` 注入。
2. **每次调用**都会 `create(create_kwargs=...)`，接着 `execute(instance_id, tool_args, agent_data=agent_data)`，最后 `release(instance_id)`。调用方丢弃返回三元组的第三项。因此同时把轨迹保存在 `agent_data.extra_fields["sql_trace"]`，不能靠实例跨轮存活。工具的标量奖励固定 0。
3. 工具上下文交给 `ct_merge_context_msg` 合并。按 `agent_loop.py:577–586` 的约定，生成 token 为 1，工具观察和 padding 为 0。M0 用独立的角色序列和 PyTorch CPU 反向传播验证，实际 token 边界留给 Day-0。
4. `num_turns` 在该版为 user_turns + assistant_turns + 1，不能当成助手轮数。M0 使用显式助手轮数或由轨迹推导。真实奖励接口会解码整段响应，M1 要验证最终助手文本和工具观察的隔离，防止把工具返回中的标签误当作提交。

## Hydra 与奖励

以 `verl/trainer/config/_generated_ppo_trainer.yaml` 的 292–363、434–451、777–793、859–870 行为准。M0 的 YAML 仅是合并到官方配置的覆盖项，禁止直接启动。

| 用途 | 当前工作树的键 |
| --- | --- |
| 异步多轮 | `actor_rollout_ref.rollout.mode=async`，其下 `multi_turn.enable=true`、`multi_turn.tool_config_path`、`multi_turn.max_assistant_turns=5`、`multi_turn.max_parallel_calls=1`、`agent.default_agent_loop=tool_agent` |
| 模型和注意力 | `actor_rollout_ref.model.path`、`override_config.attn_implementation=sdpa`，后者见 `verl/workers/config/model.py:185–220`。单卡需显式设置推理并行度 1 |
| 奖励 | `reward.custom_reward_function.path/name`、`reward.reward_manager.source=register`、`reward.reward_manager.name=naive`、`reward.reward_model.enable=false`。蓝图示例中的顶层旧键不作为加载依据 |
| 优势 | `algorithm.adv_estimator`、`algorithm.norm_adv_by_std_in_grpo=false`、`algorithm.gamma` 与 `algorithm.lam` |

`verl.trainer.ppo.reward.get_custom_reward_fn(config: DictConfig) -> Optional[RawRewardFn]` 通过路径加载函数，附加 `reward_kwargs`。`load_reward_manager(config: DictConfig, tokenizer: Any, **reward_kwargs: Any) -> RewardManagerBase` 实例化管理器。见 `reward.py:50–157`。

`verl.experimental.reward_loop.reward_manager.naive.NaiveRewardManager.__init__(self, config, tokenizer, compute_score, reward_router_address=None, reward_model_tokenizer=None)` 的 `async run_single(self, data: DataProto) -> dict` 合并 `extra_info`、`tool_extra_fields`、`num_turns`、`rollout_reward_scores`。以关键字调用 `compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)`，其中 ground_truth 来自 `reward_model.ground_truth`。返回标量或含 `score` 的字典，诊断字段进入 `reward_extra_info`。M0 仅执行预测 SQL，gold 来自缓存。

## 优势注册与输入约定

- `verl.trainer.ppo.core_algos.register_adv_est(name_or_enum: str | AdvantageEstimator) -> Any` 返回装饰器，按名称注册并返回原函数。同名异函数会报错。原生 `compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, epsilon=1e-6, norm_adv_by_std_in_grpo=True, config=None)` 在关闭除标准差时做组内去均值。单样本组按原实现减 0。见 `core_algos.py:116–149,268–332`。
- `verl.trainer.main_ppo.main` 选择 TaskRunner，`run_ppo` 创建 Ray 远程实例并调用 `runner.run.remote(config)`。须在**实际做优势计算的进程**首次查表前导入注册模块，仅驱动进程 import 不能保证 Ray 端已注册。默认 `trainer.use_v1=true`。
- `verl/trainer/ppo/v1/trainer_base.py:1716–1759` 提取的字段不含工具轨迹。经 `v1/utils.py:167` 转至 `ray_trainer.py:250–281`，自定义函数收到 `token_level_rewards, response_mask, config` 和可选 `index, reward_baselines`。返回一对与 mask 同形的张量 `(advantages, returns)`，不是 DataProto。
- **M3 风险**：普通自定义估计器不会自动收到 `non_tensor_batch`。M0 由 mock 显式传入 `turn_records`，缺少时直接报错，禁止默默忽略微信号。下文记录 M1 对传输机制的验证。M3 尚需在估计器内约定解码方式，保持整轨 EX、组内排序和微奖励分离。不修改 rollout、FSDP 或 trainer 源码。

核对用 SHA-256 如下，路径相对上述源码根目录。

```text
2a6ab14f689b9f44b8aa96f0bb881a2013a6c656bcb8ec088930bf8a4d2fc739  verl/tools/base_tool.py
b5c3a38a44015c27da2dcf1a1f5204f038b895bbf3678c4b1575f62fe1ba5c08  verl/tools/schemas.py
c6025fe19ea29151e1926538be8de0d45785e4f2152e54b71e2639f8a0a9ff78  verl/experimental/agent_loop/tool_agent_loop.py
a54b6d812db4441e8b0989ae69d2c46b0a0a7b584296f73d8316f264462c37cb  verl/trainer/ppo/core_algos.py
eb41f99ccc66976eab14ebe35aa1aa5b7318e02469240ef1569ac4c884c94312  verl/trainer/ppo/ray_trainer.py
36c33a854d24cbd3ed87a86855341308d89ac024af9a27e0b1d973ff887dd96a  verl/trainer/ppo/v1/trainer_base.py
10d99d93f2525148a74ca5260c51b8d945eda20f656219f02f112a0f75882e85  verl/trainer/ppo/reward.py
85a7a6872e2c9684c1252393755c8fe39d8fdf9393608c98cacd025821ba1d51  verl/experimental/reward_loop/reward_manager/naive.py
```

### RewardManager 与跨进程传递

- 配置 reward.reward_manager.source=importlib，name 填类名，module.path 传绝对文件路径或 pkg:// 包路径。实际取类名的是 name。另可用 source=register 并在每个使用注册表的进程先导入插件。调用链见 verl/trainer/ppo/reward.py 89–157 行。
- 通过 ray_kwargs.ray_init.runtime_env.py_executable 指向本项目 .venv-gpu/bin/python3，在同一个 runtime_env 的 env_vars 中设置 PYTHONPATH=/srv/example/verl-SQLAgent/src。使用 GPU 时由 Ray 分配可见设备。检查脚本限定 num_gpus=0。
- 批量奖励入口 RewardManagerBase.assemble_rm_scores(data, scores: list[float]) -> torch.Tensor 可以生成 token 级分数，见 experimental/reward_loop/reward_loop.py:362。但该方法只在调用 compute_rm_score 的批量路径执行。当前无神经奖励模型的 V1 多轮路径使用流式奖励，reward_loop.py:313–322 返回 worker handles。agent_loop.py:967–1028 仅接收 reward_score 和 reward_extra_info。AgentLoopOutput.as_dict 在 143–148 行把标量放在最后一个位置。trainer/ppo/v1/agent_loop_tq.py:160,194 先算分，再调用 as_dict。trainer_base.py 的 _compute_advantage 只读取 rm_scores 等固定字段。关闭 KL in reward 才能原样传给 token_level_rewards。
- 因此，仅换 RewardManager 不能让当前原生流式路径自动产生分段微奖励。不得把整个组的标量得分改成微信号之和。M1 只验证接口，不启动 Arm 3。用户已核准下述项目内输出适配，M3 仍需做真实传递检查。

脚本 scripts/check_verl_contract.py 在 Ray 子进程中实测成功。导入的模块和解释器均位于本项目下，设备数 0。给定合成掩码 [1,1,0,0,1,1]，原生流式输出 [0,0,0,0,0,1]。单独调用批量钩子、或用脚本内部的测试输出类型在 as_dict 中把 reward_extra_info 组装到助手轮末尾，得到 [0,0.03,0,0,0,1]。后者成功传给原生 compute_advantage 调用的测试估计器。原始输出见 artifacts/m1/contract.log。测试没有覆盖真实采样、TransferQueue 和分布式训练。

### M1 真实队列对照

2026-12-28 在 paired 的提交 76355a6c18f02c8751c2bede726443c6e95595aa 上，运行 scripts/probe_queue.py。真实的 Ray AgentLoopWorkerTQ 调用了原生 ToolAgentLoop、SQLiteTool 和远程 RewardLoopWorker。生成客户端只回放三个固定的合成回复，使用本地 Qwen3 分词器，不加载模型权重。RewardManager 插件只返回测试标记和固定终值。该测试还走了 TransferQueue、原生 PPOTrainer._compute_advantage 和临时注册的只读测试估计器。两次均禁用 KL in reward。

| 输出类型 | 第一轮末尾，位置 19 | 第二轮末尾，位置 82 | 最终位置 133 | 86 个观察 token 的最大奖励绝对值 |
| --- | ---: | ---: | ---: | ---: |
| 自定义 RewardManager 配原生输出 | 0 | 0 | 1 | 0 |
| 同一管理器配项目内输出适配器 | 0.03 | −0.01 | 1 | 0 |

原始值按 float32 保存，见 artifacts/m1/queue_contract.json 和 queue_contract.log。两条路径都没有调用批量钩子。适配器由 actor_rollout_ref.rollout.agent.agent_loop_config_path 加载，文件为具名条目列表，name 与数据的 agent_name 对应，_target_ 使用完整 Python 类名。脚本中的测试子类只调用父类 run 并替换输出类型。它在 as_dict 中按 response_mask 的连续助手段将标记写入 rm_scores，保留终局位置。通过注册的自定义估计器收到的 token_level_rewards 和这些值逐 token 相同。测试专用插件路径经 Ray 的 PYTHONPATH 增加 scripts，正式项目模块只需 src。远程管理器的构造函数还要能接收 reward_router_address 与 reward_model_tokenizer 两个关键字参数。

这条路径无需编辑 veRL。仅替换管理器无法在该版 V1 流式路径产生分段奖励。用户已允许 M3 使用项目内的输出适配，须通过单测保护终局 EX、失败排序、空轮、观察梯度和退化等价。M1 只做接线验证，未把测试标记用于训练或 val 诊断。队列中的非张量字段按序列直接索引，当前版本 extra_fields 返回 LinkedList，直接调用 .tolist() 会失败，见 artifacts/m1/queue_type_repro.log。

