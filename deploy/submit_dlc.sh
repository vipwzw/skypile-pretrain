#!/bin/bash
# 提交 Skypile 预训练任务到阿里云 PAI-DLC。
#
# 代码来源：代码挂载到 /root/code（可写）
# 数据来源：数据挂载到 /mnt/data（可写，检查点也写这个挂载）
# 输出：    /mnt/data/output/<NAME>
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
#   DATA_ID          数据数据集 ID，读写挂载到 /mnt/data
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
#   脚本里用到的 CLI 参数名（--code-source / --dataset 的读写写法）
#   请用 `pai dlc job submit --help` 核对一遍再跑。
#   DLC 的 CLI 在不同版本之间有调整，控制台界面则是稳定的：
#   控制台里对应「代码配置」「数据集挂载（读写）」两项。

set -euo pipefail

WORKER_COUNT="${WORKER_COUNT:-1}"
GPU="${GPU:-8}"
ITERS="${ITERS:-20}"
DTYPE="${DTYPE:-bfloat16}"
NAME="${NAME:-skypile-109m-${WORKER_COUNT}x${GPU}-$(date +%m%d%H%M)}"

: "${IMAGE:?必须设置 IMAGE}"
: "${CODE_SOURCE_ID:?必须设置 CODE_SOURCE_ID（PAI 代码配置 ID）}"
: "${DATA_ID:?必须设置 DATA_ID（数据数据集，读写挂载）}"

# ── 全局 batch 换算 ───────────────────────────────────────────────
# nanoGPT 内部会把 gradient_accumulation_steps 除以 world_size：
#     assert grad_accum % world_size == 0
#     grad_accum //= world_size
#     tokens_per_iter = grad_accum * world_size * batch_size * block_size
# 因此传入值应始终是"单卡等效值"，与卡数无关；
# 但又必须能被 world_size 整除（如 10 卡不整除 64），所以自动取 ≤64 的整数倍。
BATCH=8
BLOCK=1024
WORLD=$(( WORKER_COUNT * GPU ))
GRAD_ACCUM="${GRAD_ACCUM:-$(( (64 / WORLD) * WORLD ))}"
if [ "${GRAD_ACCUM}" -lt "${WORLD}" ]; then
  GRAD_ACCUM="${WORLD}"        # world_size > 64 时每卡至少 1 次累积
fi
if [ $(( GRAD_ACCUM % WORLD )) -ne 0 ]; then
  echo "错误: grad_accum=${GRAD_ACCUM} 不能被 world_size=${WORLD} 整除" >&2
  exit 1
fi
TOKENS_PER_ITER=$(( GRAD_ACCUM * BATCH * BLOCK ))

CODE_ROOT="/root/code"        # 代码挂载点，可写
DATA_ROOT="/mnt/data"         # 数据挂载点，可写（检查点也写这里）
OUT_ROOT="${DATA_ROOT}/output" # 输出目录，落在数据挂载下

echo "=============================================="
echo "作业名    : $NAME"
echo "节点×卡   : ${WORKER_COUNT} × ${GPU} = ${WORLD} 进程"
echo "精度      : $DTYPE"
echo "梯度累积  : ${GRAD_ACCUM}（每 rank 实际 $(( GRAD_ACCUM / WORLD ))）"
echo "每步 token: ${TOKENS_PER_ITER}"
echo "训练步数  : $ITERS"
echo "代码挂载  : $CODE_ROOT"
echo "数据挂载  : $DATA_ROOT (读写)"
echo "输出目录  : $OUT_ROOT"
echo "=============================================="

# ── 启动命令 ─────────────────────────────────────────────────────
# 具体逻辑收在 deploy/run_train.sh 里：GPU 数量自动探测、多机环境变量
# 由 bash 展开（不依赖控制台是否展开 $VAR）、预检作为硬门槛。
RUN_CMD="NAME=${NAME} ITERS=${ITERS} DTYPE=${DTYPE} \
CODE_ROOT=${CODE_ROOT} DATA_ROOT=${DATA_ROOT} OUT_ROOT=${OUT_ROOT} \
bash ${CODE_ROOT}/deploy/run_train.sh"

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
  --dataset "${DATA_ID}:${DATA_ROOT}:rw" \
  --worker-count "$WORKER_COUNT" \
  --gpu-per-worker "$GPU"

echo
echo "已提交。"
echo "  pai dlc job list                  # 查看任务"
echo "  pai dlc job logs <job-id> -f      # 跟日志"
echo "  pai dlc job stop <job-id>         # 停止"
