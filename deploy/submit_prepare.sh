#!/bin/bash
# 提交「数据准备」任务到 PAI-DLC（数据方案 B：云端准备）。
#
# 和训练任务的区别
# ----------------
# - 不需要数据挂载（本任务自己从 ModelScope 下载）
# - 只需要一个可写挂载（/mnt/data，产物落 /mnt/data/output）
# - 不需要 GPU，CPU 实例即可（tokenize 是 CPU 密集）
# - 只需跑一次，产物注册成通用数据集后，训练任务复用
#
# 用法
# ----
#   # 先小规模验证链路（1 个分片，约 5 分钟）
#   NUM_SHARDS=1 bash deploy/submit_prepare.sh
#
#   # 全量（42 个分片，约 2 小时，产出约 10.4B token）
#   NUM_SHARDS=42 bash deploy/submit_prepare.sh
#
# 必填环境变量
# ------------
#   IMAGE            镜像（需含 torch/numpy/pyarrow/tokenizers/modelscope）
#   CODE_SOURCE_ID   PAI 代码配置 ID
#   OUT_ID           输出数据集 ID（可写），产物落在这里
#
# 可选
# ----
#   NUM_SHARDS       下载多少个分片，默认 42（全量）
#   TOKENIZER_SAMPLE 训练分词器用的文档数，默认 50000（已验证；20 万篇需 >14GB 且未验证）
#   NAME             作业名
#   CPU / MEMORY     实例规格，默认 8 核 32GB
#   CODE_ROOT        代码挂载点，默认 /root/code
#   OUT_ROOT         产物目录，默认 /mnt/data/output
#
# 说明
# ----
#   镜像里需要 modelscope。若没有，在启动命令前加：
#     pip install -q modelscope -i https://mirrors.aliyun.com/pypi/simple

set -euo pipefail

NUM_SHARDS="${NUM_SHARDS:-42}"
TOKENIZER_SAMPLE="${TOKENIZER_SAMPLE:-50000}"
NAME="${NAME:-skypile-prepare-$(date +%m%d%H%M)}"
CPU="${CPU:-8}"
MEMORY="${MEMORY:-32768}"

: "${IMAGE:?必须设置 IMAGE}"
: "${CODE_SOURCE_ID:?必须设置 CODE_SOURCE_ID}"
: "${OUT_ID:?必须设置 OUT_ID（输出数据集，可写）}"

CODE_ROOT="${CODE_ROOT:-/root/code}"            # 代码挂载点，可写
OUT_ROOT="${OUT_ROOT:-/mnt/data/output}"        # 产物目录，落在可写数据挂载下

echo "=============================================="
echo "作业名      : $NAME"
echo "分片数      : ${NUM_SHARDS} / 42"
echo "分词器样本  : ${TOKENIZER_SAMPLE} 篇"
echo "CPU / 内存  : ${CPU} 核 / ${MEMORY} MB"
echo "代码挂载    : $CODE_ROOT"
echo "输出挂载    : $OUT_ROOT (读写)"
echo "=============================================="
echo
echo "预估：单分片实测 263s（下载 6s + 分词器 100s + tokenize 147s）"
echo "      42 个分片约 1.8 小时（8 核），产出约 10.4B token"
echo

RUN_CMD="set -e; \
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; \
cd ${CODE_ROOT}; \
python -c 'import modelscope' 2>/dev/null || \
  pip install -q modelscope -i https://mirrors.aliyun.com/pypi/simple; \
python deploy/prepare_dataset.py \
    --out-dir ${OUT_ROOT}/${NAME} \
    --num-shards ${NUM_SHARDS} \
    --tokenizer-sample ${TOKENIZER_SAMPLE}; \
echo '--- 产物 ---'; \
ls -la ${OUT_ROOT}/${NAME} ${OUT_ROOT}/${NAME}/skypile"

echo "启动命令："
echo "$RUN_CMD" | sed 's/^/  /'
echo

pai dlc job submit \
  --name "$NAME" \
  --image "$IMAGE" \
  --command "$RUN_CMD" \
  --code-source "$CODE_SOURCE_ID" \
  --code-mount-path "$CODE_ROOT" \
  --dataset "${OUT_ID}:${OUT_ROOT}:rw" \
  --worker-count 1 \
  --cpu "$CPU" \
  --memory "$MEMORY"

echo
echo "已提交。"
echo "  pai dlc job logs <job-id> -f"
echo
echo "完成后（重要）："
echo "  1. 把 ${OUT_ROOT}/${NAME} 这个目录注册成 PAI 通用数据集（训练任务挂到 /mnt/data，读写）"
echo "  2. 训练任务里 DATA_ROOT 指向其父目录，dataset 参数用 'skypile'"
echo "  3. 把 manifest.json 里的 revision 记进实验记录，保证溯源"
