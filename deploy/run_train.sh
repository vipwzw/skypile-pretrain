#!/bin/bash
# DLC 训练任务的启动入口。
#
# 在 PAI 控制台的「启动命令」里只需要填：
#
#     bash /workspace/deploy/run_train.sh
#
# 需要改参数时在前面加环境变量：
#
#     NAME=exp-rope ITERS=19073 DTYPE=bfloat16 bash /workspace/deploy/run_train.sh
#     ITERS=20 NAME=smoke bash /workspace/deploy/run_train.sh          # 冒烟
#
# 为什么要这个脚本而不是把整条命令写进控制台
# ------------------------------------------
# 1. 多机时要用 $WORLD_SIZE / $RANK / $MASTER_ADDR，控制台是否展开这些变量
#    取决于版本，不可依赖。放进脚本由 bash 自己展开，行为确定。
# 2. GPU 数量用 nvidia-smi 自动探测，不用改命令。
# 3. 参数集中在一处，换实验只改变量，不改命令。

set -euo pipefail

# ── 可通过环境变量覆盖的参数 ────────────────────────────────────
CODE_ROOT="${CODE_ROOT:-/workspace}"          # 代码配置的挂载路径
DATA_ROOT="${DATA_ROOT:-/mnt/data}"           # 数据集的只读挂载路径
OUT_ROOT="${OUT_ROOT:-/mnt/output}"           # 输出数据集的可写挂载路径
DATASET="${DATASET:-skypile}"                 # 数据子目录名
ITERS="${ITERS:-19073}"                       # 19073 × 524288 ≈ 10B token
DTYPE="${DTYPE:-bfloat16}"                    # A100/A800/A10 用 bfloat16；V100 必须 float16
NAME="${NAME:-skypile-$(date +%m%d%H%M)}"     # 作业名，也是输出子目录名
LR="${LR:-6e-4}"
MIN_LR="${MIN_LR:-6e-5}"
WARMUP="${WARMUP:-715}"
EVAL_INTERVAL="${EVAL_INTERVAL:-250}"
EVAL_ITERS="${EVAL_ITERS:-50}"
EXTRA_ARGS="${EXTRA_ARGS:-}"                  # 追加给 train.py 的参数，如 "--n_layer=16"

# ── 固定参数 ────────────────────────────────────────────────────
# nanoGPT 内部会把 grad_accum 除以 world_size，所以这里填单卡等效值，
# tokens_per_iter = 64 × 8 × 1024 = 524288，与卡数无关。
BATCH=8
BLOCK=1024
GRAD_ACCUM=64

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="${OUT_ROOT}/${NAME}"

echo "=============================================="
echo "作业名    : ${NAME}"
echo "退出目录  : ${OUT_DIR}"
echo "精度      : ${DTYPE}"
echo "训练步数  : ${ITERS}"
echo "数据挂载  : ${DATA_ROOT}/${DATASET}"
echo "=============================================="

# ── GPU 探测 ────────────────────────────────────────────────────
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
if [ "${NGPU}" -eq 0 ]; then
  echo "错误: 未检测到 GPU" >&2
  exit 1
fi
echo "检测到 ${NGPU} 张 GPU:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/    /'

# ── 分布式模式判定 ──────────────────────────────────────────────
# DLC 注入的 WORLD_SIZE 是「节点数」，RANK 是「节点序号」。
# 单节点时直接用 --standalone，不依赖任何环境变量。
TORCHRUN_DIST=""
if [ -n "${WORLD_SIZE:-}" ] && [ "${WORLD_SIZE}" != "1" ]; then
  echo "多节点模式: WORLD_SIZE=${WORLD_SIZE} RANK=${RANK}"
  echo "            MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}"
  TORCHRUN_DIST="--nnodes=${WORLD_SIZE} --node_rank=${RANK} \
--master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT}"
else
  echo "单节点模式"
  TORCHRUN_DIST="--standalone"
fi

# ── 预检（硬门槛）─────────────────────────────────────────────
cd "${CODE_ROOT}"
python deploy/preflight_dlc.py \
    --data-root "${DATA_ROOT}" \
    --dataset "${DATASET}" \
    --out-dir "${OUT_DIR}"

# ── 训练 ────────────────────────────────────────────────────────
# train.py 用 exec(open('configurator.py')) 相对路径加载配置，
# 必须在 nanoGPT/ 目录内运行。
cd "${CODE_ROOT}/nanoGPT"

set -x
DATA_ROOT="${DATA_ROOT}" exec torchrun \
  --nproc_per_node="${NGPU}" ${TORCHRUN_DIST} \
  train.py \
    --dataset="${DATASET}" \
    --out_dir="${OUT_DIR}" \
    --dtype="${DTYPE}" \
    --compile=True \
    --batch_size="${BATCH}" \
    --gradient_accumulation_steps="${GRAD_ACCUM}" \
    --block_size="${BLOCK}" \
    --max_iters="${ITERS}" \
    --lr_decay_iters="${ITERS}" \
    --warmup_iters="${WARMUP}" \
    --learning_rate="${LR}" \
    --min_lr="${MIN_LR}" \
    --eval_interval="${EVAL_INTERVAL}" \
    --eval_iters="${EVAL_ITERS}" \
    --log_interval=10 \
    --wandb_log=False \
    ${EXTRA_ARGS}
