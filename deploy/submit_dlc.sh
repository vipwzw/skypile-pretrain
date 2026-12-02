#!/bin/bash
# 提交 Skypile 预训练任务到阿里云 PAI-DLC。
#
# 代码来源：PAI 代码配置（Git 仓库 + 分支 + CommitId），任务启动时自动克隆到挂载点
# 数据来源：通用数据集挂载（只读）
# 输出：    独立的可写挂载（不能写进只读的数据挂载）
#
# 用法
# ----
#   # 先冒烟，确认 preflight 全绿
#   WORKER_COUNT=1 GPU=8 ITERS=20 bash deploy/submit_dlc.sh
#
#   # 正式训练
#   WORKER_COUNT=1 GPU=8 ITERS=19073 bash deploy/submit_dlc.sh
#
# 必填环境变量
# ------------
#   IMAGE            训练镜像
#   CODE_SOURCE_ID   PAI 代码配置 ID（控制台：AI资产 > 代码配置 创建）
#   DATA_ID          数据通用数据集 ID，只读挂载到 /mnt/data
#   OUT_ID           输出数据集 ID，可写挂载到 /mnt/output
#
# 可选
# ----
#   WORKER_COUNT  节点数，默认 1
#   GPU           每节点 GPU 数，默认 8
#   ITERS         训练步数，默认 20
#   DTYPE         精度；A100/A800/A10 用 bfloat16，V100 必须 float16
#   NAME          作业名
#
# 注意
# ----
#   脚本里用到的 CLI 参数名（--code-source / --dataset 的只读写法）
#   请用 `pai dlc job submit --help` 核对一遍再跑。
#   DLC 的 CLI 在不同版本之间有调整，控制台界面则是稳定的：
#   控制台里对应「代码配置」「数据集挂载（只读）」「输出挂载（读写）」三项。

set -euo pipefail

WORKER_COUNT="${WORKER_COUNT:-1}"
GPU="${GPU:-8}"
ITERS="${ITERS:-20}"
DTYPE="${DTYPE:-bfloat16}"
NAME="${NAME:-skypile-109m-${WORKER_COUNT}x${GPU}-$(date +%m%d%H%M)}"

: "${IMAGE:?必须设置 IMAGE}"
: "${CODE_SOURCE_ID:?必须设置 CODE_SOURCE_ID（PAI 代码配置 ID）}"
: "${DATA_ID:?必须设置 DATA_ID（数据通用数据集，只读）}"
: "${OUT_ID:?必须设置 OUT_ID（输出数据集，可写）}"

# ── 全局 batch 换算 ───────────────────────────────────────────────
# nanoGPT 内部会把 gradient_accumulation_steps 除以 world_size：
#     assert grad_accum % world_size == 0
#     grad_accum //= world_size
#     tokens_per_iter = grad_accum * world_size * batch_size * block_size
# 因此传入值应始终是"单卡等效值"，与卡数无关。
BATCH=8
BLOCK=1024
GRAD_ACCUM=$(( 524288 / (BATCH * BLOCK) ))     # = 64
WORLD=$(( WORKER_COUNT * GPU ))
if [ $(( GRAD_ACCUM % WORLD )) -ne 0 ]; then
  echo "错误: grad_accum=$GRAD_ACCUM 不能被 world_size=$WORLD 整除" >&2
  echo "      卡数只能取 1/2/4/8/16/32/64（64 的约数）" >&2
  exit 1
fi

CODE_ROOT="/workspace"     # 代码配置的 MountPath
DATA_ROOT="/mnt/data"      # 数据只读挂载点
OUT_ROOT="/mnt/output"     # 输出可写挂载点

echo "=============================================="
echo "作业名    : $NAME"
echo "节点×卡   : ${WORKER_COUNT} × ${GPU} = ${WORLD} 进程"
echo "精度      : $DTYPE"
echo "梯度累积  : $GRAD_ACCUM（每 rank 实际 $(( GRAD_ACCUM / WORLD ))）"
echo "每步 token: $(( GRAD_ACCUM * BATCH * BLOCK ))"
echo "训练步数  : $ITERS"
echo "代码挂载  : $CODE_ROOT"
echo "数据挂载  : $DATA_ROOT (只读)"
echo "输出挂载  : $OUT_ROOT (读写)"
echo "=============================================="

# ── 启动命令 ─────────────────────────────────────────────────────
# 预检是硬门槛：词表/数据/GPU 有问题直接失败，不要浪费卡时。
RUN_CMD="set -e; \
export PYTHONDONTWRITEBYTECODE=1; \
cd ${CODE_ROOT}; \
python deploy/preflight_dlc.py \
    --data-root ${DATA_ROOT} --dataset skypile \
    --out-dir ${OUT_ROOT}/${NAME}; \
cd ${CODE_ROOT}/nanoGPT; \
DATA_ROOT=${DATA_ROOT} torchrun --nproc_per_node=${GPU} \
  --nnodes=\${WORLD_SIZE} --node_rank=\${RANK} \
  --master_addr=\${MASTER_ADDR} --master_port=\${MASTER_PORT} \
  train.py \
    --dataset=skypile \
    --out_dir=${OUT_ROOT}/${NAME} \
    --dtype=${DTYPE} \
    --compile=True \
    --batch_size=${BATCH} \
    --gradient_accumulation_steps=${GRAD_ACCUM} \
    --block_size=${BLOCK} \
    --max_iters=${ITERS} \
    --lr_decay_iters=${ITERS} \
    --warmup_iters=715 \
    --learning_rate=6e-4 \
    --min_lr=6e-5 \
    --eval_interval=250 \
    --eval_iters=50 \
    --log_interval=10 \
    --wandb_log=False"

echo
echo "启动命令："
echo "$RUN_CMD" | sed 's/^/  /'
echo

pai dlc job submit \
  --name "$NAME" \
  --image "$IMAGE" \
  --command "$RUN_CMD" \
  --code-source "$CODE_SOURCE_ID" \
  --code-mount-path "$CODE_ROOT" \
  --dataset "${DATA_ID}:${DATA_ROOT}:ro" \
  --dataset "${OUT_ID}:${OUT_ROOT}:rw" \
  --worker-count "$WORKER_COUNT" \
  --gpu-per-worker "$GPU"

echo
echo "已提交。"
echo "  pai dlc job list                  # 查看任务"
echo "  pai dlc job logs <job-id> -f      # 跟日志"
echo "  pai dlc job stop <job-id>         # 停止"
