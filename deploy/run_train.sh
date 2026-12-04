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
# 拓扑自动识别
# ------------
# DLC 注入 WORLD_SIZE（节点数）、RANK（节点序号）、NPROC_PER_NODE（每节点卡数）、
# MASTER_ADDR / MASTER_PORT。每节点卡数按 CUDA_VISIBLE_DEVICES > NPROC_PER_NODE >
# nvidia-smi 的顺序探测；没有这些变量的单机场景按 1 节点、可见卡数处理。
#
# 训练任务分配
# ------------
# 每步目标 ≈ 524,288 token（64 × 8 × 1024）。train.py 里是
# assert grad_accum % world_size == 0，所以 grad_accum 取「最接近 64 的
# world_size 倍数」：8 卡 → 64，10 卡 → 60，13 卡 → 65；ITERS 再按
# TOKENS（默认 10B）重算。这样 10×1、11×1 这类规模不会断言失败，token 预算也不变。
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
GRAD_ACCUM="${GRAD_ACCUM:-}"                  # 留空 = 按 world_size 自动取最接近 64 的整数倍
ITERS="${ITERS:-}"                            # 留空 = 按 TOKENS 推算

# ── 固定参数 ────────────────────────────────────────────────────
# nanoGPT 内部会把 grad_accum 除以 world_size，所以这里填单卡等效值；
# tokens_per_iter = grad_accum × batch × block，与卡数无关。
BATCH=8
BLOCK=1024

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

# 注意：这里**故意不设置任何 NCCL_* 变量**。
# 灵骏智算资源上 PAI 已预置了最优的 NCCL 配置
# （NCCL_IB_TC / NCCL_IB_GID_INDEX / NCCL_SOCKET_IFNAME / NCCL_IB_HCA 等），
# 自己覆盖会导致 NCCL 报错或 RDMA 性能暴跌。普通 ECS 资源上不设也没问题。

# ── 拓扑自动识别 ────────────────────────────────────────────────
# 本节点 GPU 数：优先 CUDA_VISIBLE_DEVICES（torch 实际能用的），
# 其次 DLC 注入的 NPROC_PER_NODE，最后 nvidia-smi。
count_local_gpus() {
  local n
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${CUDA_VISIBLE_DEVICES}" != "all" ]; then
    n=$(printf '%s\n' "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c '[0-9]' || true)
  elif [ -n "${NPROC_PER_NODE:-}" ] && [ "${NPROC_PER_NODE}" -gt 0 ] 2>/dev/null; then
    n="${NPROC_PER_NODE}"
  else
    n=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
  fi
  printf '%s' "${n:-0}"
}

NODES="${WORLD_SIZE:-1}"
if ! [ "${NODES}" -ge 1 ] 2>/dev/null; then
  NODES=1
fi
NGPU=$(count_local_gpus)
if [ "${NGPU}" -lt 1 ]; then
  echo "错误: 本节点未检测到 GPU（CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-未设置}, NPROC_PER_NODE=${NPROC_PER_NODE:-未注入}）" >&2
  exit 1
fi
WORLD=$(( NODES * NGPU ))

echo "拓扑识别: 节点数=${NODES}（WORLD_SIZE=${WORLD_SIZE:-未注入}） × 本节点 GPU=${NGPU}" \
     "（NPROC_PER_NODE=${NPROC_PER_NODE:-未注入}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-未设置}）" \
     "= world_size ${WORLD}"
echo "本节点 GPU:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/    /' || true

# ── 分布式模式判定 ──────────────────────────────────────────────
# DLC 注入的 WORLD_SIZE 是「节点数」，RANK 是「节点序号」。
# 单节点时直接用 --standalone，不依赖任何环境变量。
TORCHRUN_DIST=""
if [ "${NODES}" -gt 1 ]; then
  : "${RANK:?DLC 多机任务应注入 RANK}"
  : "${MASTER_ADDR:?DLC 多机任务应注入 MASTER_ADDR}"
  : "${MASTER_PORT:?DLC 多机任务应注入 MASTER_PORT}"
  echo "多节点模式: WORLD_SIZE=${NODES} RANK=${RANK}"
  echo "            MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}"
  TORCHRUN_DIST="--nnodes=${NODES} --node_rank=${RANK} \
--master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT}"
else
  echo "单节点模式"
  TORCHRUN_DIST="--standalone"
fi

# ── 训练任务分配：grad_accum / ITERS ─────────────────────────────
# 目标：每步 ≈ 524,288 token（64 × 8 × 1024）。
# grad_accum 必须能被 world_size 整除，所以取最接近 64 的整数倍（四舍五入），
# 且每卡至少 1 次累积。
TARGET_ACCUM=64
if [ -z "${GRAD_ACCUM}" ]; then
  K=$(( (TARGET_ACCUM + WORLD / 2) / WORLD ))
  if [ "${K}" -lt 1 ]; then
    K=1
  fi
  GRAD_ACCUM=$(( K * WORLD ))
fi
if [ $(( GRAD_ACCUM % WORLD )) -ne 0 ]; then
  echo "错误: GRAD_ACCUM=${GRAD_ACCUM} 不能被 world_size=${WORLD} 整除" >&2
  exit 1
fi
PER_RANK_ACCUM=$(( GRAD_ACCUM / WORLD ))
if [ "${PER_RANK_ACCUM}" -lt 1 ]; then
  echo "错误: GRAD_ACCUM=${GRAD_ACCUM} 小于 world_size=${WORLD}" >&2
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
echo "grad_accum: ${GRAD_ACCUM}（每卡实际 ${PER_RANK_ACCUM}）"
echo "每步 token: ${TOKENS_PER_ITER}（${WORLD} 卡 × ${BATCH} batch × ${BLOCK} block × ${PER_RANK_ACCUM} 累积）"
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
