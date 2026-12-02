# 模型评测协议（EVAL_PROTOCOL）

> 目的：让"我改了结构/算法，质量提升了"这个判断**可被证伪**。
> 没有噪声底和 token 对齐的对比，绝大多数"提升"只是随机种子抖动。

---

## 一、核心结论

评测要分两层，**不能混用**：

| 层级 | 手段 | 用途 | 成本 | 频率 |
|---|---|---|---|---|
| **L1 验证集 loss** | 固定窗口 + bootstrap CI | 架构/算法消融、超参搜索 | 分钟级 | 每次改动 |
| **L2 下游基准** | PAI ModelEval（CMMLU / C-Eval / HellaSwag） | 对外汇报、和公开模型对比 | 小时级 + 云资源 | 里程碑 |

**L1 是决策工具，L2 是验收工具。** 如果只做 L2，成本太高且噪声大（1000 道题上的准确率标准误约 ±1.5%，小模型提升看不出来）；如果只做 L1，容易过拟合验证集且无法和外部模型比较。

---

## 二、L1：验证集 loss 消融

### 2.1 固定窗口，配对比较

验证集 `val.bin` 共 5,928,709 token，按 `block_size=1024` 切成 **5,789 个无重叠窗口**。

关键：任何两个模型都在**完全相同的窗口**上评测，做的是配对差，而不是两组独立均值。因为同一段文本的 loss 高度相关，配对能把方差压掉一个数量级，检出能力显著提升。

```bash
# 评测单个模型
python eval/eval_protocol.py \
  --model models/skypile-109m-hf \
  --out eval/runs/skypile-109m-4500.json

# 配对比较
python eval/compare_runs.py \
  --a eval/runs/exp-rope.json \
  --b eval/runs/exp-baseline.json \
  --noise-floor 0.020
```

### 2.2 必须先用多种子测出噪声底

**这是整个协议里最重要的一步，也是 90% 的人跳过的一步。**

同一个配置、只换随机种子，最终 loss 也会有波动。这个波动就是噪声底。改动带来的提升必须**明显超过**它。

```bash
# 同一配置跑 3 个种子
python eval/run_ablation.py --name baseline --seeds 0,1,2 --iters 4500
```

输出示例（小规模冒烟，实际数字按你的规模测）：

```
experiment : baseline
val losses : [3.8931, 3.9012, 3.8867]
mean ± std : 3.89367 ± 0.00725
噪声底(2σ) : 0.01450 nats
=> 后续任何改动的提升必须超过噪声底才算真实信号
```

**判读规则**：

| 改动前后 loss 差 | 结论 |
|---|---|
| < 噪声底 | 无法区分，不要下结论 |
| 噪声底 ~ 2×噪声底 | 有倾向，建议补种子 |
| > 2×噪声底 | 可认为真实信号 |

> 参考量级：Karpathy GPT-2 复现的公开实验里，3 个种子（1B token）最终 loss 相差 0.018 nats，标准差 0.010。所以**任何小于 0.016 nats 的"提升"在 3 种子下都不可信**。

### 2.3 token 对齐，不是 wall-clock 对齐

对比时必须**看到同样多的 token**（或同样的 FLOPs），不能比"训了同样长的时间"。
新的优化器/结构往往只是更快，token 效率未必提升。两种对比要分开报告：

- **等 token 对比**：衡量学习效率（质量）
- **等时间对比**：衡量吞吐（工程）

### 2.4 结果判读

`compare_runs.py` 输出三件事，三者要同时满足才算提升：

1. `p_value < 0.05`
2. 95% CI 不跨 0
3. `|delta| > noise_floor`

### 2.5 已验证的基线

| 模型 | 验证集 loss | 困惑度 | 95% CI |
|---|---|---|---|
| skypile-109m @ 4500 步（1.2B token） | **3.89434** | 49.12 | [3.88194, 3.90659] |

> 注意：这个数字比训练日志里的 3.8786 略高。原因是训练日志用 50 个随机 batch 估算，
> 这里是**全验证集无重叠窗口**的精确值，且 HF fp16 与训练时的 bf16 有微小数值差异。
> **后续所有对比都必须用 3.89434 这个口径**，不要混用。

---

## 三、L2：下游基准（PAI ModelEval）

### 3.1 ModelEval 能做什么

[模型评测 ModelEval](https://help.aliyun.com/zh/pai/modeleval/) 是 PAI 提供的评测服务，支持：

- **公开数据集**：CMMLU、C-Eval（中文），MMLU、HellaSwag、GSM8K、TruthfulQA、Math500、AIME24/25、LiveCodeBench
- **自定义数据集**：JSONL 格式，`question` / `answer` 字段，支持 ROUGE/BLEU 或裁判员模型打分
- **双模型竞技**：同一批问题上两模型对战，量化比较
- 评测跑在 DLC 计算资源上，结果存 OSS

### 3.2 接入前提（必须先解决）

ModelEval 对**自定义模型**的要求：

1. 模型注册在 **AI资产管理 > 模型**
2. 兼容 HuggingFace **`AutoModelForCausalLM`** 架构
3. **vLLM 框架可加载**

我们原来的 nanoGPT 检查点是原生格式，**不满足**。已解决：

```bash
python eval/export_hf.py \
  --ckpt nanoGPT/out-skypile/ckpt.pt \
  --tokenizer tokenizer.json \
  --out models/skypile-109m-hf
```

导出时处理了三个坑（都有实测依据）：

| 坑 | 表现 | 处理 |
|---|---|---|
| **Conv1D 转置** | `c_attn` 形状 `(2304,768)` vs `(768,2304)` | 按 key 名转置；注意 `attn.c_proj` 是方阵，形状对但语义反，必须显式处理 |
| **bias 不匹配** | nanoGPT 无 bias（76 个张量），HF 固定 73 个 bias | 全部置零；零 bias 的 Linear/LayerNorm 与无 bias 数学等价 |
| **GELU 版本** | nanoGPT 精确 GELU vs HF 默认 `gelu_new` | 设 `activation_function="gelu"` |

导出后自动做数值校验，实测 `max |logit diff| = 0.0078`（fp16 精度噪声量级），通过。

导出产物已用 vLLM 0.11.0 实机验证可加载并生成。

### 3.3 导出后的一致性核对

HF 模型的 val loss 必须和 nanoGPT 口径对得上：

```
nanoGPT (bf16, 子集)   : 3.8675
HF 导出   (fp16, 子集) : 3.8438   ← 不同子集，量级一致
HF 导出   (fp16, 全量) : 3.89434  ← 这是正式基线
```

### 3.4 重要提醒：base model 的坑

我们现在训的是 **base model（只做预训练）**，不是 instruct 模型：

- 生成式评测（回答开放式问题）会得到很差的结果，因为 base model 不会遵循指令
- CMMLU / C-Eval 是**选择题**，标准做法是用 **log-likelihood 打分**而不是生成
- 需要确认 ModelEval 对这两个数据集用的是 logprob 还是生成。如果是生成，base model 分数会偏低，**不能直接和 instruct 模型比**

**建议**：
- 架构消融阶段只看 L1，不要碰 L2
- L2 只在两个时机做：① 训练出完整可用模型后 ② 做 SFT 之后

### 3.5 自定义数据集：最能反映业务效果

公开基准和你的实际场景往往无关。ModelEval 支持自定义 JSONL：

```jsonl
{"question": "什么是机器学习？", "answer": "机器学习是……"}
```

用 ROUGE/BLEU 评标准答案明确的场景，用裁判员模型评开放式场景。
**建一个 200~500 条的领域评测集，比刷 10 个公开榜单有用。**

---

## 四、完整工作流

```
改结构/算法
    │
    ├─ 快速筛查：小模型（~10M）+ 少 token（~100M）+ 3 种子
    │             若提升 < 噪声底 → 直接放弃，不浪费大卡
    │
    ├─ 中等验证：目标规模 50% + 3 种子 + 等 token 对比
    │
    └─ 完整验证：目标规模 + 3 种子 + 全量验证集 + 配对检验
                     │
                     └─ 通过 → 导出 HF → ModelEval L2 验收
```

**分层筛查能省下大量算力**：90% 的"想法"在小规模就死了，没必要上 DLC。

---

## 五、常见陷阱

| 陷阱 | 后果 | 正确做法 |
|---|---|---|
| 不测噪声底 | 把种子抖动当成提升 | 先跑 3 种子同配置 |
| 比 wall-clock 不比 token | 把"更快"误判成"更好" | 等 token 对比 |
| 用训练日志的 loss 对比 | 口径不同（随机 batch vs 全量） | 统一用 `eval_protocol.py` |
| 只做 L2 | 小模型信号被噪声淹没 | L1 为主，L2 为辅 |
| 验证集和训练集同源且打过乱 | 无法反映泛化 | 划分独立验证集；考虑交叉验证 |
| 改多个东西一起测 | 无法归因 | 一次只改一个变量 |
| 学习率没跟着调 | 新结构被旧 lr 拖累 | 每个改动重扫一次最优 lr |

---

## 六、脚本清单

| 脚本 | 作用 |
|---|---|
| `eval/export_hf.py` | nanoGPT → HF `AutoModelForCausalLM`，含数值校验 |
| `eval/eval_protocol.py` | 固定窗口 loss + bootstrap CI |
| `eval/compare_runs.py` | 配对显著性检验 + 噪声底判定 |
| `eval/run_ablation.py` | 多种子消融，自动测噪声底 |

远程路径：`/mnt/workspace/pretrain/eval/`
