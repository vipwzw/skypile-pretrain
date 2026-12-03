#!/bin/bash
# DLC 训练任务的启动入口。
#
# 在 PAI 控制台的「启动命令」里只需要填：
#
#     bash /root/code/deploy/run_train.sh
#
# 需要改参数时在前面加环境变量：
#
#     NAME=exp-rope ITERS=19073 DTYPE=bfloat16 bash /root/code/deploy/run_train.sh
#     ITERS=20 NAME=smoke bash /root/code/deploy/run_train.sh          # 冒烟
#
# 挂载布局（两个挂载）
# --------------------
#   /root/code   代码目录，可写
#   /mnt/data    数据 + 输出挂载，可写；检查点写 /mnt/data/output/<NAME>
#
# 多机
# ----
# DLC 自动注入 WORLD_SIZE（节点数）/ RANK（节点序号）/ MASTER_ADDR / MASTER_PORT，
# 脚本用它们组 torchrun 参数；每节点几卡用 nvidia-smi 自动探测。
# 所以 10 节点 × 1 卡（world_size=10）这类「不能整除 64」的规模也能直接跑：
# grad_accum 自动取 ≤64 且能被 world_size 整除的值（10 卡 → 60，每卡 6）。
#
# 为什么要这个脚本而不是把整条命令写进控制台
# ------------------------------------------
# 1. 多机时要用 $WORLD_SIZE / $RANK / $MASTER_ADDR，控制台是否展开这些变量
#    取决于版本，不可依赖。放进脚本由 bash 自己展开，行为确定。
# 2. GPU 数量用 nvidia-smi 自动探测，不用改命令。
# 3. 参数集中在一处，换实验只改变量，不改命令。

set -euo pipefail

# ── 可通过环境变量覆盖的参数 ────────────────────────────────────
CODE_ROOT="${CODE_ROOT:-/root/code}"          # 代码目录，可写
DATA_ROOT="${DATA_ROOT:-/mnt/data}"           # 数据挂载，可写（检查点也写这里）
OUT_ROOT="${OUT_ROOT:-${DATA_ROOT}/output}"   # 输出目录，默认数据挂载下的 output/
DATASET="${DATASET:-skypile}"                 # 数据子目录名
DTYPE="${DTYPE:-bfloat16}"                    # A100/A800/A10 用 bfloat16；V100 必须 float16
NAME="${NAME:-skypile-$(date +%m%d%H%M)}"     # 作业名，也是输出子目录名
LR="${LR:-6e-4}"
MIN_LR="${MIN_LR:-6e-5}"
WARMUP="${WARMUP:-715}"
EVAL_INTERVAL="${EVAL_INTERVAL:-250}"
EVAL_ITERS="${EVAL_ITERS:-50}"
EXTRA_ARGS="${EXTRA_ARGS:-}"                  # 追加给 train.py 的参数，如 "--n_layer=16"
TOKENS="${TOKENS:-10000000000}"               # token 预算；没显式给 ITERS 时按它推算
GRAD_ACCUM="${GRAD_ACCUM:-}"                  # 留空 = 按 world_size 自动取 ≤64 的整数倍
ITERS="${ITERS:-}"                            # 留空 = 按 TOKENS 推算

# ── 固定参数 ────────────────────────────────────────────────────
# nanoGPT 内部会把 grad_accum 除以 world_size，所以这里填单卡等效值；
# tokens_per_iter = grad_accum × batch × block，与卡数无关。
BATCH=8
BLOCK=1024

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

# ── GPU 探测 ────────────────────────────────────────────────────
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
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
  : "${RANK:?DLC 多机任务应注入 RANK}"
  : "${MASTER_ADDR:?DLC 多机任务应注入 MASTER_ADDR}"
  : "${MASTER_PORT:?DLC 多机任务应注入 MASTER_PORT}"
  echo "多节点模式: WORLD_SIZE=${WORLD_SIZE} RANK=${RANK}"
  echo "            MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}"
  TORCHRUN_DIST="--nnodes=${WORLD_SIZE} --node_rank=${RANK} \
--master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT}"
  NODES="${WORLD_SIZE}"
else
  echo "单节点模式"
  TORCHRUN_DIST="--standalone"
  NODES=1
fi
WORLD=$(( NGPU * NODES ))

# ── grad_accum / ITERS 自动换算 ─────────────────────────────────
# train.py 里是 assert grad_accum % world_size == 0：
# world_size=10、传入 64 会直接断言失败，所以这里自动取「≤64 且能被整除」的值。
if [ -z "${GRAD_ACCUM}" ]; then
  GRAD_ACCUM=$(( (64 / WORLD) * WORLD ))
  if [ "${GRAD_ACCUM}" -lt "${WORLD}" ]; then
    GRAD_ACCUM="${WORLD}"       # world_size > 64 时至少每卡 1 次累积
  fi
fi
if [ $(( GRAD_ACCUM % WORLD )) -ne 0 ]; then
  echo "错误: GRAD_ACCUM=${GRAD_ACCUM} 不能被 world_size=${WORLD} 整除" >&2
  exit 1
fi

TOKENS_PER_ITER=$(( GRAD_ACCUM * BATCH * BLOCK ))
if [ -z "${ITERS}" ]; then
  ITERS=$(( TOKENS / TOKENS_PER_ITER ))
fi

OUT_DIR="${OUT_ROOT}/${NAME}"

echo "=============================================="
echo "作业名    : ${NAME}"
echo "代码目录  : ${CODE_ROOT}"
echo "输出目录  : ${OUT_DIR}"
echo "精度      : ${DTYPE}"
echo "节点×卡   : ${NODES} × ${NGPU} = ${WORLD} 进程"
echo "grad_accum: ${GRAD_ACCUM}（每卡实际 $(( GRAD_ACCUM / WORLD ))）"
echo "每步 token: ${TOKENS_PER_ITER}"
echo "训练步数  : ${ITERS}（约 $(( (ITERS * TOKENS_PER_ITER + 500000000) / 1000000000 ))B token）"
echo "数据挂载  : ${DATA_ROOT}/${DATASET}"
echo "=============================================="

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
