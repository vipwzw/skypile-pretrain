#!/bin/bash
# 把代码快照到 OSS，供无法访问 Git 的环境使用（如灵骏智算、内网 DLC）。
#
# 为什么要代码快照
# ----------------
# 正式训练仍然走 Git 代码配置（可固定 commit）。但有些环境：
#   - 灵骏智算可能访问不了 GitHub
#   - 内网 DLC 没有公网出口
# 这时把代码放 OSS，用数据集挂载的方式提供代码。
#
# 产出两种形态
# ------------
#   <OSS_CODE>/                  最新一份解压好的代码，可直接运行
#   <OSS_CODE>/../code-tar/skypile-pretrain-<commit>.tar.gz
#                                按 commit 命名的不可变快照，便于回溯
#
# 用法
# ----
#   在已挂载 OSS 的机器上（如 DSW）：
#     bash deploy/sync_code_to_oss.sh
#
#   自定义位置：
#     OSS_CODE=/mnt/data/bigmodel/code bash deploy/sync_code_to_oss.sh

set -euo pipefail

OSS_CODE="${OSS_CODE:-/mnt/data/bigmodel/code}"
TAR_DIR="${TAR_DIR:-$(dirname "${OSS_CODE}")/code-tar}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"

if [ ! -d .git ]; then
  echo "错误: ${REPO_ROOT} 不是 git 仓库，无法确定代码版本" >&2
  exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "警告: 工作区有未提交的改动，快照内容会与 commit 不完全一致：" >&2
  git status --short | sed 's/^/    /' >&2
  echo >&2
fi

COMMIT="$(git rev-parse HEAD)"
SHORT="$(git rev-parse --short HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TARBALL="${TAR_DIR}/skypile-pretrain-${SHORT}.tar.gz"

echo "=============================================="
echo "仓库      : ${REPO_ROOT}"
echo "分支      : ${BRANCH}"
echo "commit    : ${COMMIT}"
echo "代码目录  : ${OSS_CODE}"
echo "快照归档  : ${TARBALL}"
echo "=============================================="
echo

# ── 1. 打 tar 包（只含受版本管理的文件）──────────────────────
mkdir -p "${TAR_DIR}"

if [ -f "${TARBALL}" ]; then
  echo "快照已存在，跳过打包: ${TARBALL}"
else
  echo "打包中..."
  # git archive 只导出 git 跟踪的文件，天然排除 __pycache__ / .venv / 大文件
  git archive --format=tar.gz --prefix="skypile-pretrain-${SHORT}/" \
      -o "${TARBALL}.tmp" "${COMMIT}"
  mv "${TARBALL}.tmp" "${TARBALL}"
  echo "  完成: $(du -h "${TARBALL}" | cut -f1)"
fi

# ── 2. 解压最新代码到可直接运行的位置 ────────────────────────
echo "同步代码到 ${OSS_CODE} ..."
rm -rf "${OSS_CODE}.new"
mkdir -p "${OSS_CODE}.new"
tar -xzf "${TARBALL}" -C "${OSS_CODE}.new" --strip-components=1

# 版本标记，方便确认 OSS 上跑的是哪一版
cat > "${OSS_CODE}.new/VERSION" <<EOF
commit=${COMMIT}
short=${SHORT}
branch=${BRANCH}
synced_at=${STAMP}
source=git archive
EOF

rm -rf "${OSS_CODE}"
mv "${OSS_CODE}.new" "${OSS_CODE}"
chmod +x "${OSS_CODE}"/deploy/*.sh 2>/dev/null || true

# ── 3. 校验 ──────────────────────────────────────────────────
echo
echo "校验:"
OK=0; BAD=0
for f in README.md requirements.txt nanoGPT/train.py nanoGPT/model.py \
         deploy/run_train.sh deploy/preflight_dlc.py; do
  if [ -f "${OSS_CODE}/${f}" ]; then
    echo "  OK   ${f}"
    OK=$((OK+1))
  else
    echo "  MISS ${f}"
    BAD=$((BAD+1))
  fi
done

echo
echo "VERSION:"
sed 's/^/    /' "${OSS_CODE}/VERSION"

if [ "${BAD}" -ne 0 ]; then
  echo
  echo "有 ${BAD} 个文件缺失，请检查" >&2
  exit 1
fi

echo
echo "=============================================="
echo "完成（${OK} 个关键文件齐备）"
echo
echo "无法访问 Git 的环境这样用："
echo "  代码挂载点  : ${OSS_CODE}"
echo "  启动命令    : bash ${OSS_CODE}/deploy/run_train.sh"
echo "  或设环境变量: CODE_ROOT=${OSS_CODE}"
echo "=============================================="
