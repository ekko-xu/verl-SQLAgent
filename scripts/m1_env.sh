#!/usr/bin/env bash
# Source this file from bash on paired. No installation, download or GPU allocation.
cd /srv/example/verl-SQLAgent || return 1
umask 077
export LC_ALL=C.UTF-8 HOME="$PWD/.cache/home" TMPDIR="$PWD/.runtime"
export PATH="$PWD/.venv/bin:/usr/local/bin:/usr/bin:/bin"
export UV_CACHE_DIR="$PWD/.cache/uv" UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
export HF_HOME="$PWD/.cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID
export WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1
export GIT_OPTIONAL_LOCKS=0
export VERL_CORE_ALGOS_SOURCE="$PWD/.venv-gpu/lib/python3.12/site-packages/verl/trainer/ppo/core_algos.py"
