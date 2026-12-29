# 本地验收与实验复核

## CPU 测试

从仓库根目录运行。使用 Python 3.12 和 uv。首次安装需联网下载依赖。CPU 测试覆盖 SQLite 工具、执行判分、逐轮优势和评测。合成库和预设回答不产生正式成绩。

```bash
uv sync --locked
uv run ruff check src scripts tests
uv run pytest -q
uv run python scripts/run_smoke_cpu.py --out artifacts/cpu_smoke
python3 scripts/verify_publication.py
```

## 校验文件

`PUBLISH.json` 列出本版本所有公开文件的 SHA-256，清单本身除外。含主线评测的版本还可以在 `artifacts/final` 下执行 `shasum -a 256 -c SHA256SUMS`。表内的运行版本、日志相对路径和图注中的统计指纹指向原始实验，不指向这个公开副本。

## 训练条件

训练通过 veRL 接入多轮工具、终局奖励和逐轮优势。硬件适配脚本含示例路径、站点命令占位符和已失效的资源窗口，默认不放行。部署到新环境需要重新核对依赖、设备和授权。公开仓不分发原始数据、数据库、模型和逐题回答。独立实验应按数据许可取得 BIRD、Spider 和 Spider-Realistic，固定按库切分、题序、提示、工具限制、解码、选点与判分协议。
