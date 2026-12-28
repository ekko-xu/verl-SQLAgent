#!/usr/bin/env bash
# Source from bash only on the existing site instance. No allocation or installation.
cd /srv/example/verl-SQLAgent || return 1
umask 077
export VIRTUAL_ENV="$PWD/.venv-single"
export PATH="$PWD/.machine/no-build:$VIRTUAL_ENV/bin:/opt/site_sdk/bin:/opt/site-hal/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONDONTWRITEBYTECODE
export PYTHONPYCACHEPREFIX="$PWD/.runtime/pyc" XDG_CACHE_HOME="$PWD/.machine/cache"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' SQLAGENT_M1_HOST=single
export SQLAGENT_TOKENIZER_PATH="$PWD/.machine/model" HF_HOME="$PWD/.machine/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled DO_NOT_TRACK=1 VLLM_DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0 VERL_PLATFORM=amd
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=1
export PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ONLY_BINARY=:all:
export CC=/bin/false CXX=/bin/false HIPCC=/bin/false CMAKE_CXX_COMPILER=/bin/false
export AITER_REBUILD=0 BUILD_EXTENSIONS=0 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export GPU_ARCHS=SITE_ARCH ROCM_HOME=/opt/site_sdk ROCM_PATH=/opt/site_sdk HIP_PATH=/opt/site_sdk/hip
export TRITON_DEFAULT_FP_FUSION=0 AMDGCN_USE_BUFFER_OPS=0
export VERL_CORE_ALGOS_SOURCE="$VIRTUAL_ENV/lib/python3.10/site-packages/verl/trainer/ppo/core_algos.py"
export NO_PROXY="127.0.0.1,localhost,$(hostname),$(hostname -I | awk '{print $1}')"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
test -x "$VIRTUAL_ENV/bin/python" && test -x "$PWD/.machine/site_sdk_llvm/llvm/bin/clang-18" || return 1
test -r "$PWD/.machine/site_sdk_llvm/amdgcn/bitcode/ockl.bc" || return 1
# runtime.environment() exposes only the project Triton host C allowlist after device checks.
