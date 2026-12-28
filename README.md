# verl-SQLAgent

用 veRL 与只读 SQLite 训练可多轮探查数据库的 Text-to-SQL 智能体。底座为 Qwen3-4B-Instruct-2507。所有训练和正式评测均限定为单张单卡环境。

## M3 同条件对照

[M1 环境与数据门禁](docs/M1_REPORT.md) · [M2 冻结对照](artifacts/m2/report.md) · [训练条件](docs/TRAINING.md) · [veRL 接口核验](docs/VERL_COMPAT.md) · [M3 同条件验证](artifacts/m3/report.md)

仅根据 val-200 选择每个训练臂的轻量权重。主线全量评测结束后发布综合报告。

## 离线 CPU 验证

```bash
uv run pytest -q
uv run ruff check src scripts tests
uv run python scripts/run_smoke_cpu.py --out artifacts/cpu_smoke
```

CPU 冒烟仅使用合成样例。镜像只提供源码和汇总材料，输入文件、模型、私有路径及原始运行记录按[发布说明](PUBLICATION.md)单独保管。
