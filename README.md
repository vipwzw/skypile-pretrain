# Skypile 中文 GPT 预训练

从零训练一个中文 GPT-2 结构的小模型（109M），并在单卡 / 阿里云 PAI-DLC 多卡上复现。
配套一套**可证伪**的评测协议：噪声底、配对检验、下游基准。

---

## 为什么需要噪声底

同一个配置、只换随机种子，最终 loss 也会波动。**改动带来的提升必须超过这个波动才算真实信号。**

参考量级：Karpathy GPT-2 复现的公开实验里，3 个种子（1B token）最终 loss 相差 0.018 nats。
所以任何小于 0.016 nats 的"提升"在 3 种子下都不可信。

详见 [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md)。

---

## 关于数据来源

训练语料是 [ModelScope 的 opencsg/chinese-fineweb-edu](https://www.modelscope.cn/datasets/opencsg/chinese-fineweb-edu)。

**PAI 的公共数据集没有预训练语料**（只有 MMLU/CMMLU/GSM8K 等 MB 级评测集），
**ModelScope 也不能直接挂载到 DLC**（挂载来源只有 OSS/NAS/CPFS）。

所以数据要么从本地传 OSS，要么用 `deploy/prepare_dataset.py` 在 DLC 里云端准备。
后者实测下载 131MB/s，全量 30.9GB 约 1.8 小时产出 10.4B token，推荐。

---

## 目录

```
nanoGPT/    训练代码（nanoGPT，已打 DLC 补丁）
eval/       评测脚本（固定窗口 loss / 配对检验 / 多种子消融 / HF 导出）
deploy/     DLC 预检与提交
docs/       评测协议、DLC 方案
```

---

## 数据准备

训练数据是 [Chinese-FineWeb-Edu](https://huggingface.co/datasets/opencsg/chinese-fineweb-edu)
的 Skypile 子集，已 tokenize 成 uint16 二进制。

期望的挂载布局（`DATA_ROOT` 指向父目录）：

```
$DATA_ROOT/skypile/
├── train.bin    # uint16 token 流
├── val.bin
└── meta.pkl     # {"vocab_size": 32000}
```

> **`meta.pkl` 缺失会导致静默错误**：`train.py` 会退回 50304 词表，
> 模型参数从 109.53M 变成 123.59M，不报错但完全不可用。
> 部署前务必跑 `deploy/preflight_dlc.py` 检查。

---

## 本地 / 单卡训练

```bash
export DATA_ROOT=/path/to/data
python deploy/preflight_dlc.py --data-root "$DATA_ROOT" --out-dir /tmp/out

cd nanoGPT
python train.py \
  --dataset=skypile --out_dir=/tmp/out \
  --dtype=float16 --compile=True \
  --batch_size=8 --gradient_accumulation_steps=64 --block_size=1024 \
  --max_iters=19073 --lr_decay_iters=19073 --warmup_iters=715 \
  --learning_rate=6e-4 --min_lr=6e-5 \
  --eval_interval=250 --eval_iters=50
```

**精度选择（必须显式指定，不要依赖默认值）**

| GPU | 架构 | dtype | 原因 |
|---|---|---|---|
| A100 / A800 | sm_80 | `bfloat16` | 原生支持 bf16 |
| A10 | sm_86 | `bfloat16` | 同上 |
| V100 | sm_70 | `float16` | 无 bf16 张量核心，实测 bf16 慢 **6.4 倍** |

> `torch.cuda.is_bf16_supported()` 在 V100 上会**误报 True**，必须人工指定。

---

## 评测

```bash
# 1. 导出成 HuggingFace 格式（ModelEval / vLLM 需要）
python eval/export_hf.py --ckpt nanoGPT/out-skypile/ckpt.pt \
    --tokenizer tokenizer.json --out models/skypile-109m-hf

# 2. 固定窗口 loss + bootstrap CI
python eval/eval_protocol.py --model models/skypile-109m-hf \
    --out eval/runs/baseline.json

# 3. 配对显著性检验
python eval/compare_runs.py --a eval/runs/exp.json --b eval/runs/baseline.json \
    --noise-floor 0.02

# 4. 多种子消融（先测噪声底！）
python eval/run_ablation.py --name baseline --seeds 0,1,2 --iters 4500
```

**基线口径**：skypile-109m @ 4500 步（1.2B token）

| 指标 | 值 |
|---|---|
| 验证集 loss | 3.89434 |
| 困惑度 | 49.12 |
| 95% CI | [3.88194, 3.90659] |

后续所有对比都用这个口径，不要混用训练日志里的估算值。

---

## 在 PAI-DLC 上训练

代码在 `/root/code`，数据与检查点共用可写挂载 `/mnt/data`（检查点写 `/mnt/data/output/<name>`）。

**控制台创建任务怎么填**：见 [docs/CONSOLE.md](docs/CONSOLE.md)
（两条启动命令、两个挂载、四个必须核对数字）

```bash
# 1. 提交代码
git add -A && git commit -m "baseline" && git push

# 2. 在 PAI 创建代码配置（Git 地址 + 分支 + CommitId），挂载到 /root/code

# 3. 提交训练任务
WORKER_COUNT=1 GPU=8 ITERS=19073 \
  IMAGE=... CODE_SOURCE_ID=... DATA_ID=... \
  bash deploy/submit_dlc.sh
```

详见 [docs/DLC_PLAN.md](docs/DLC_PLAN.md)。

---

## 依赖

```
torch>=2.4
numpy
transformers>=4.40
tokenizers
pyarrow
# 可选：HF 导出校验 / vLLM 推理
# vllm>=0.6
```
