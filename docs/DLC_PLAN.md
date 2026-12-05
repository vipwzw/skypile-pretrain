# PAI-DLC 分布式训练方案

> 代码在 `/root/code`（可写），数据与检查点共用 `/mnt/data`（可写），检查点写 `/mnt/data/output/<name>`。
> 单卡机（V100 16GB）只做概念验证与消融筛查，正式训练上 DLC。

---

## 一、为什么这么设计

| 内容 | 来源 | 为什么 |
|---|---|---|
| **代码** | `/root/code`（代码挂载或镜像内置，可写） | **每个实验结果都能追溯到具体 commit**。这是评测协议的前提——如果你不知道某个 loss 是哪个版本的代码跑出来的，噪声底和消融都失去意义 |
| **数据** | `/mnt/data`（可写挂载，如 NAS/CPFS 或读写数据集） | 数据集中放在一个挂载里，训练任务同时往同盘写检查点，少配一个挂载 |
| **输出** | `/mnt/data/output/<name>` | 与数据同盘；需要分开时用 `OUT_ROOT` 指到其它可写挂载 |

**关键约束**：如果数据挂载是**只读**的（例如只读数据集），`--out_dir` 绝不能落在 `/mnt/data` 下面，必须另挂可写挂载。`preflight_dlc.py` 不靠路径猜——它直接实测输出目录能不能写，写不进去就 FAIL。

---

## 二、整体架构

```
代码 ──(代码挂载 / 镜像内置)──> /root/code        可写，启动命令用这个路径
数据集 ─(数据集挂载)─────────> /mnt/data          读写（数据 + 检查点同盘）

DLC 启动:
  cd /root/code
  python deploy/preflight_dlc.py --data-root /mnt/data --out-dir /mnt/data/output/<name>
  cd /root/code/nanoGPT && torchrun --nproc_per_node=8 train.py --out_dir=/mnt/data/output/<name>
```

---

## 三、前置准备

### 3.1 代码推送到 Git

```bash
cd skypile-pretrain
git init
git add -A
git commit -m "baseline: 109M GPT on Skypile, fp16 + compile"
git remote add origin <你的仓库地址>
git push -u origin main
```

**仓库可访问性**：DLC 需要能从公网克隆。
- 国内建议用 **Codeup / Gitee**，或阿里云内的镜像仓库
- GitHub 在国内可能很慢或不通
- 私有仓库需要配置访问 Token（代码配置里填）

### 3.2 创建 PAI 代码配置

控制台：**AI资产 > 代码配置 > 新建**

| 字段 | 填什么 |
|---|---|
| 代码仓库 | 仓库 HTTPS 地址 |
| 代码分支 | `main` |
| **CodeCommit** | **填具体 commit hash，不要用分支头** |
| 访问 Token | 私有仓库才需要 |
| MountPath | `/root/code` |

> **必须固定 commit**。用分支头的话，今天和下周同样的命令跑出来是不同的代码，
> 实验无法复现，也违反评测协议的要求。
> 建议：每个实验一个 commit，把 commit hash 记进结果表。

### 3.3 注册通用数据集

控制台：**AI资产 > 数据集 > 创建**

- 数据源类型：OSS（或 NAS / CPFS）
- 把 tokenize 好的数据传上去，目录结构：

```
<数据集根>/skypile/
├── train.bin        # uint16 token 流，约 2.4GB
├── val.bin
└── meta.pkl         # {"vocab_size": 32000}
```

- 注册为**通用数据集**，记下数据集 ID（`d-xxxxxxxx`）

训练任务里把它读写挂载到 `/mnt/data`（权限选读写），检查点写 `/mnt/data/output/<name>`。

### 3.3.5 关于 ModelScope 数据源（重要）

**PAI 的公共数据集没有预训练语料。** [官方文档](https://www.alibabacloud.com/help/zh/pai/user-guide/create-and-manage-datasets)
里「公共数据集」页签内置的是 MMLU / CMMLU / GSM8K / C-Eval / HellaSwag / TruthfulQA 等
**评测基准**，大小都在 MB 级（CMMLU 1.08MB、GSM8K 4.17MB、MMLU 166MB）。
没有 Chinese-FineWeb-Edu / Skypile 这类 GB～TB 级训练语料。

**ModelScope 数据集也不能直接挂载到 DLC。** DLC 的挂载来源只有
OSS / NAS / CPFS 三种（[使用云存储](https://help.aliyun.com/zh/pai/use-cloud-storage-for-a-dlc-job)），
ModelScope 是数据集托管平台，不是存储后端。

**所以有两条路**：

| 方案 | 流程 | 适用 |
|---|---|---|
| A. 本地上传 | 单卡机下载 → tokenize → 传 OSS → 注册数据集 | 数据量小（几 GB） |
| **B. 云端准备**（推荐） | DLC 准备任务内 `modelscope download` → tokenize → 写可写挂载 → 注册数据集 | 数据量大 |

方案 B 的好处：`modelscope download` 在容器内可用，实测 **131MB/s**；
30.9GB 全量下载只要 4 分钟，比从笔记本上传快得多。且准备只做一次，训练任务反复复用。

提交准备任务（不要用训练用的 `submit_dlc.sh`）：

```bash
NUM_SHARDS=42 \
  IMAGE=... CODE_SOURCE_ID=... OUT_ID=... \
  bash deploy/submit_prepare.sh
```

与训练任务的差异：不需要数据挂载（自己从 ModelScope 下）、不需要 GPU、
只要一个可写输出挂载、跑一次即可。

**实测耗时（不同机器差异明显，以下为 A10 8 核实例）**

单分片（`--num-shards 1`）：**235 s**

| 阶段 | 耗时 | 是否一次性 |
|---|---|---|
| 下载（0.78GB） | 5 s（157–227 MB/s） | 每分片 |
| 训练分词器（5 万篇） | 161 s | **仅首次** |
| tokenize（30 万篇 → 245M token） | 67 s（约 4478 篇/秒） | 每分片 |

全量 42 分片实测：

| 阶段 | 耗时 |
|---|---|
| 下载 30.88 GB | 约 4 分钟（~130 MB/s） |
| 训练分词器 | 约 3 分钟 |
| tokenize 1260 万篇 | 约 42 分钟（1 分钟/分片） |
| **合计** | **50 分钟** |

实际产出（日志确认）：

| 文件 | 大小 | token 数 |
|---|---|---|
| `train.bin` | 19.5 GB | **9,732,113,445** |
| `val.bin` | 97 MB | 48,658,239 |
| `meta.pkl` | 31 B | — |
| `tokenizer.json` | 2.7 MB | 词表 32000 |

平均每分片 232M token（不是 245M），因为各分片文档长度不同。

> 早先在 V100 机器上测到 429.7 s/分片（tokenize 147 s），这台 A10 快一倍多。
> tokenize 是纯 CPU 工作，核数与主频影响很大，估算时按自己机器实测为准。

**资源需求（实测内存）**：

| 分词器样本 | 峰值内存 | 状态 |
|---|---|---|
| 5,000 篇 | 2.75 GB | 已验证通过 |
| 50,000 篇 | ~3 GB | 已验证通过（脚本默认） |
| 200,000 篇 | >14.7 GB | **未跑完**（两次均被 SIGTERM 终止，非 OOM） |

内存主要花在 `tokenizers` 构建词表时的去重哈希表上，随词表大小饱和（词表固定 32K）。

**默认取 50,000 篇**：约 6,700 万字符，对 32K BPE 是足够充分的样本。
调大 `TOKENIZER_SAMPLE` 前请确保实例内存余量充足——20 万篇在 32GB 机器上
仍未跑完，建议直接留在 5 万，收益本来就递减。

**CPU 数量影响 tokenize 速度**：单分片 147s 是在 8 核上测的，核数翻倍大致线性加速。

**可复现性**：脚本默认固定数据集 revision
`abc67b4404574981724d6f934739d41dda74089c`，不跟 master，并把
revision / 分片清单 / token 数写进 `manifest.json`。
这样「代码 git commit + 数据 revision」构成完整溯源。

### 3.4 上传数据（方案 A）

用 `deploy/upload_oss.py`（基于已装的 `oss2`，支持分片续传和上传后校验）：

```bash
export OSS_AK_ID=...          # RAM 子账号 AccessKey
export OSS_AK_SECRET=...
export OSS_ENDPOINT=https://oss-cn-hangzhou.aliyuncs.com
export OSS_BUCKET=...

python deploy/upload_oss.py --src /mnt/workspace/pretrain/data \
    --prefix bigmodel/data --dry-run      # 先看清单
python deploy/upload_oss.py --src /mnt/workspace/pretrain/data \
    --prefix bigmodel/data                # 真传
```

上传后的布局：

```
oss://<bucket>/bigmodel/data/skypile/train.bin
                            /val.bin
                            /meta.pkl
```

数据集在控制台选 `bigmodel/data` 这一级，挂载到 `/mnt/data`（权限选读写），
训练时 `DATA_ROOT=/mnt/data`，检查点写 `/mnt/data/output/<name>`。

**RAM 最小权限策略**（只允许往这一个 bucket 写）：

```json
{
  "Version": "1",
  "Statement": [{
    "Effect": "Allow",
    "Action": [
      "oss:PutObject", "oss:GetObject", "oss:ListObjects",
      "oss:InitiateMultipartUpload", "oss:UploadPart",
      "oss:CompleteMultipartUpload", "oss:AbortMultipartUpload", "oss:ListParts"
    ],
    "Resource": ["acs:oss:*:*:<bucket>", "acs:oss:*:*:<bucket>/*"]
  }]
}
```

分片上传必须带 `InitiateMultipartUpload` / `UploadPart` / `CompleteMultipartUpload`
这几个权限，只给 `PutObject` 会在大文件上失败。

### 3.4.1 以下为方案 A 的旧说明

```bash
# 数据还在单卡机上，先传到 OSS
export OSS_AK_ID=... OSS_AK_SECRET=...
export OSS_ENDPOINT=https://oss-cn-hangzhou.aliyuncs.com
export OSS_BUCKET=...

python deploy/prepare_oss.py --dry-run    # 先看清单
python deploy/prepare_oss.py              # 真传
```

传完后在控制台把 OSS 路径注册成通用数据集。

### 3.5 镜像

需要 `torch>=2.4`。如果镜像缺 `transformers` / `pyarrow`，在启动命令前加：

```bash
pip install -q -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

---

## 四、训练脚本的关键改动

`nanoGPT/train.py` 已打好补丁（`deploy/patch_train_py.py`，原文件备份为 `train.py.bak`）：

| 改动 | 原因 |
|---|---|
| `DATA_ROOT` 环境变量 | 数据路径不再硬编码 `./data` |
| `estimate_loss` 所有 rank 参与 + allreduce | 消除 buffer 广播死锁隐患（见第七节） |
| 检查点原子写（`.tmp` + `os.replace`） | DLC 机器随时可能被回收，避免写到一半产生损坏文件 |
| 启动打印 `RANK / LOCAL_RANK / WORLD_SIZE` | 多机调试第一件事就是核对这个 |

> **必须在 `nanoGPT/` 目录内运行 `train.py`**：它用
> `exec(open('configurator.py').read())` 相对路径加载配置，
> 在仓库根目录直接跑会报 `FileNotFoundError: configurator.py`。
> `submit_dlc.sh` 里已经是 `cd ${CODE_ROOT}/nanoGPT`。
>
> 启动命令里同时设了 `PYTHONDONTWRITEBYTECODE=1`：
> 否则 Python 会往代码目录里写 `__pycache__`，污染挂载（代码目录只读时会直接报错）。

### 批量大小换算（实测更正）

nanoGPT 的 DDP **自己在内部除以 world_size**：

```python
assert gradient_accumulation_steps % ddp_world_size == 0
gradient_accumulation_steps //= ddp_world_size          # 注意这一行
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
```

展开后 `tokens_per_iter = 传入值 × batch_size × block_size`，**与卡数无关**。

**所以 `gradient_accumulation_steps` 填"单卡等效值"，不要按卡数手工除。**
但它必须能被 world_size 整除；`run_train.sh` 自动取「最接近 64 的 world_size 倍数」
（四舍五入，每卡至少 1 次累积）：

| 卡数 | 传入 grad_accum | 每 rank 实际 | tokens/iter |
|---|---|---|---|
| 1 | 64 | 64 | 524,288 |
| 8 | 64 | 8 | 524,288 |
| 10（10 worker × 1 卡） | 60（自动） | 6 | 491,520 |
| 13 | 65（自动） | 5 | 532,480 |
| 24（3 worker × 8 卡） | 72（自动） | 3 | 589,824 |
| 32 | 64 | 2 | 524,288 |
| 64 | 64 | 1 | 524,288 |

约束：`grad_accum % world_size == 0`。10 卡时 64 不整除，若显式传 64 会直接触发
`assert gradient_accumulation_steps % ddp_world_size == 0` 退出；
脚本自动降为 60，并按 `TOKENS=10B` 把 ITERS 从 19073 调到 20345（token 预算不变）。

已实测：`torchrun --nproc_per_node=1 --gradient_accumulation_steps=4`
→ 输出 `tokens per iteration will be: 32,768`（= 4×8×1024），推导成立。

---

## 五、提交任务

```bash
export IMAGE=<训练镜像>
export CODE_SOURCE_ID=<代码配置 ID>
export DATA_ID=<数据数据集 ID>            # 读写挂载到 /mnt/data

# 冒烟：先确认 preflight 全绿
WORKER_COUNT=1 GPU=8 ITERS=20 bash deploy/submit_dlc.sh

# 正式：10B token
WORKER_COUNT=1 GPU=8 ITERS=19073 bash deploy/submit_dlc.sh

# 多机：4 节点 × 8 卡
WORKER_COUNT=4 GPU=8 ITERS=19073 bash deploy/submit_dlc.sh

# 10 worker × 1 卡（每节点 1 张 A10 24GB）
WORKER_COUNT=10 GPU=1 ITERS=20345 bash deploy/submit_dlc.sh
```

> 10 × 1 卡是跨节点 DDP：109M 模型每 6 个 micro-step 做一次全参数 allreduce，
> 受节点间网络限制，实际吞吐通常不如 1 节点 8 卡。验证链路用 1 个 worker 就够。

> 控制台点选创建的完整对照表见 **[CONSOLE.md](CONSOLE.md)**。
>
> ⚠️ CLI 参数名（`--code-source`、`--dataset` 的读写写法）请用
> `pai dlc job submit --help` 核对。DLC CLI 不同版本有调整，
> 控制台界面则稳定——控制台里对应「代码配置」「数据集挂载」两项。

### 多机的环境变量语义

DLC 注入的 `WORLD_SIZE` 是**节点数**，`RANK` 是**节点序号**，
`NPROC_PER_NODE` 是**每节点 GPU 数**；
而 `torchrun` 给子进程设的 `WORLD_SIZE` 是**总进程数**。同名不同义。

`run_train.sh` 的识别顺序：

| 项 | 来源（按优先级） |
|---|---|
| 节点数 | `WORLD_SIZE`（未注入按 1） |
| 每节点 GPU 数 | `CUDA_VISIBLE_DEVICES` → `NPROC_PER_NODE` → `nvidia-smi` |

world_size = 节点数 × 每节点 GPU 数，grad_accum 和 ITERS 都按它换算后再调用
`torchrun --nnodes=$WORLD_SIZE --node_rank=$RANK` 显式传递，避免混淆。
**多机这条只能在云上验证**：先跑 1 节点确认，再上 2 节点，
看 `[ddp]` 打印的 RANK 是否分别是 0 和 1。

### 监控

```bash
pai dlc job list
pai dlc job logs <job-id> -f
pai dlc job stop <job-id>
```

---

## 六、规模与成本

| 阶段 | 模型 | token | 卡数 | 预计时长 |
|---|---|---|---|---|
| 消融筛查 | 10~50M | 100M | 1×8 | 10 分钟 |
| 中等验证 | 109M | 1.2B | 1×8 | 30 分钟 |
| 正式训练 | 109M | 10B | 1×8 | 约 5 小时 |
| 正式训练 | 500M | 20B | 4×8 | 约 12 小时 |

单卡 V100 实测 70.9 ktok/s（grad_accum=64、compile、fp16，7.39 s/iter）。

成本控制：
- **永远先 `ITERS=20` 冒烟**，别一上来提交几天任务
- 抢占式实例便宜很多，但必须假设随时被回收 → 原子写 + 频繁存点
- 每个实验记录 commit hash + 配置 + 结果，否则数据白跑

---

## 七、已在单卡机验证的内容

分布式环境还没上云，但最易出错的逻辑已经在 CPU + gloo 多进程上验证过。

### 已验证 PASS

| 项目 | 方法 | 结果 |
|---|---|---|
| DDP 梯度同步 | 2 进程 gloo，比较两 rank 梯度 | `max|Δ| = 0.0` |
| torchrun 启动路径 | `--nproc_per_node=1` | loss 与普通 `python train.py` 逐位相同 |
| 完整 DLC 配置冒烟 | grad_accum=64 + compile + fp16 | `tokens/iter=524288`，MFU 17.5%，7.39s/iter |
| 数据路径改造 | `DATA_ROOT` | 正确读到 vocab_size=32000 |
| 检查点原子写 | `os.replace` | 正常落盘 |
| 环境预检 | `preflight_dlc.py` | 6 PASS / 3 WARN / 0 FAIL |
| 输出不可写检测 | 输出目录不可写 | 正确 FAIL |
| **DLC 多挂载布局模拟**（旧布局） | 代码只读 + 数据只读 + 独立输出可写，跑完整启动命令 | 预检通过，训练正常，检查点 1.32GB 写入输出挂载 |
| 挂载不被污染 | `PYTHONDONTWRITEBYTECODE=1` | 未生成 `__pycache__` |

> 上面两条「布局模拟 / 只读」记录来自旧布局（代码、数据只读 + 独立输出挂载）。
> 现在改为代码 `/root/code`、数据与输出共用可写挂载 `/mnt/data`，启动逻辑没变；
> `preflight_dlc.py` 的输出检查也从「位于数据挂载下就 FAIL」改成「实测可写才 PASS」，
> 所以数据与输出同盘时同样能通过。

### 排查出的潜伏死锁

原版 `estimate_loss()` 只在 `master_process` 上跑，而 DDP 默认 `broadcast_buffers=True`。
模型若有注册的 buffer，只有 rank 0 前向时 rank 0 会卡在 buffer 广播的集合通信上，
**永久死锁**（已用带 buffer 的模型复现，20 秒超时）。

**当前侥幸没触发**：nanoGPT 的 causal mask buffer 只在
`hasattr(F, 'scaled_dot_product_attention')` 为 False 时才注册。
PyTorch 2.x 都有 SDPA，所以 buffer 数为 0。

**但这是定时炸弹**：一旦加 RoPE（需要位置缓存 buffer）、加自定义 mask，
或镜像的 PyTorch 缺 SDPA，死锁立刻出现。已改成所有 rank 参与 + allreduce。

### 排查出的静默错误

改 `DATA_ROOT` 时发现：新目录下缺 `meta.pkl` 时 `train.py` **不报错**，
静默退回 50304 词表，模型从 109.53M 变成 123.59M。日志一切正常，模型完全不可用。

`preflight_dlc.py` 专门拦这一项，并作为启动命令的第一道关卡。

---

## 七·八、OSS 挂载的性能实测（重要）

训练时数据从 OSS 挂载读取，还是先拷到本地盘？**实测没有差异，不用拷。**

条件：A10 单卡，109M 模型，`batch_size=8 × grad_accum=4`，bf16 + compile，各 25 步。

**四种组合（代码位置 × 数据位置）全部实测**：

| 代码 | 数据 | ms/iter | MFU |
|---|---|---|---|
| 本地盘 | 本地盘 | 517–520 | 15.6% |
| 本地盘 | OSS | 505–512 | 16.0% |
| OSS | 本地盘 | 511–513 | 15.8% |
| OSS | OSS | 505–511 | 16.0% |

**没有差异**，loss 逐位相同（`8.5132` / `8.4576`）。

> **冷启动注意**：pod 刚重建后第一次跑，可能看到 1100–1200 ms/iter（MFU 6–7%）。
> 这是 ossfs 冷缓存，跑一轮预热后就回到 510 ms 左右。
> 判断性能时不要在刚启动的 pod 上测第一次。

原因：训练每步只读 `8 × 1024 × 2 字节 × 8 样本 ≈ 128 KB`，
ossfs 的预读 + 云内带宽完全够用；这个规模的训练是**算力受限，不是 IO 受限**。

**所以 DLC 启动命令里不需要加"先把数据拷到本地"这一步**，直接挂载即可。

> 注意：之前有一次测到 OSS 只有 33 ktok/s，那是因为后台在跑 tokenize
> 抢占了 CPU，不是 ossfs 的问题。测性能时要确保机器没有其他重负载。

---

## 七·九、灵骏智算资源的适配

灵骏（AI 计算资源）和大规模集群和普通 ECS GPU 有几个关键差异。

### 1. NCCL / RDMA —— 不要自己设变量

PAI 在灵骏上**已预置最优 NCCL 变量**，覆盖会导致报错或性能暴跌：

```bash
NCCL_IB_TC=136              # 匹配阿里云网络映射规则
NCCL_IB_SL=5
NCCL_IB_GID_INDEX=3         # 配错直接 NCCL 报错
NCCL_SOCKET_IFNAME=eth       # 配错建连失败
NCCL_IB_HCA=mlx5
NCCL_IB_TIMEOUT=22
NCCL_IB_QPS_PER_CONNECTION=8
NCCL_NET_PLUGIN=none
NCCL_DEBUG=INFO
```

`run_train.sh` 里**故意不设任何 `NCCL_*`**，保持平台默认。

### 2. 镜像 —— 主要兼容风险

灵骏官方镜像（文档列出的三种）：

| 镜像 | 内容 |
|---|---|
| `deepspeed-training:23.06-gpu-py310-cu121-ubuntu22.04` | PyTorch **2.1** / CUDA 12.1 / Python 3.10 |
| `megatron-training:23.06-...` | 同上 |
| `nemo-training:23.06-...` | 同上 |

地区：华北6（乌兰察布）。

**我们的代码能否在 PyTorch 2.1 上跑**——按依赖的 API 逐条核对：

| API | 最低版本 | 2.1 可用 |
|---|---|---|
| `torch.compile` | 2.0 | ✓ |
| `F.scaled_dot_product_attention` | 2.0 | ✓ |
| `torch.amp.autocast(device_type=...)` | 2.0 | ✓ |
| `torch.cuda.amp.GradScaler` | 1.6 | ✓ |
| `torch.distributed` DDP | 长期稳定 | ✓ |

`requirements.txt` 已从 `torch>=2.4` 放宽到 `torch>=2.1`。
**但尚未在 2.1 上实测**，上灵骏前要先跑一次冒烟。

**自定义镜像的坑**：必须自己装 **ACCL**（阿里云自研集合通信库，
基于 NCCL 开发）。用灵骏官方镜像则自带，不用装。

### 3. 存储 —— 需要确认

灵骏节点**通常没有本地盘**，用 **CPFS 智算版（BMCPFS）**。
CPFS 的可用区和集群编号（HPNZone）必须与灵骏 GPU 资源一致。

我们的数据目前在 **OSS** 上（`bigmodel/data/`）。灵骏上能否直接挂 OSS，
文档没有明确说明——这是上灵骏前**最需要确认的一点**。

如果 OSS 不可用，需要把 19.5GB 数据复制到 CPFS。

### 4. 规模 —— 109M 模型用不上灵骏

灵骏的价值在**多机 RDMA 大规模训练**。我们现在的 109M 模型：

| 规模 | 单机 8 卡耗时 |
|---|---|
| 109M × 10B token | 约 5 小时 |
| 500M × 20B token | 需要多机才有意义 |

**合理的上灵骏时机**：模型扩到 500M+ 或数据扩到 100B+。
现在用普通 GPU 资源即可。

---

## 八、检查清单

已完成（本地验证）：

- [x] `train.py` 数据路径改 `DATA_ROOT`
- [x] `estimate_loss` 所有 rank 参与，消除死锁隐患
- [x] 检查点原子写
- [x] 启动打印分布式身份
- [x] torchrun 启动路径验证
- [x] DDP 梯度同步验证
- [x] 环境预检（含输出可写性检测）
- [x] 代码仓库结构 + `.gitignore` + `requirements.txt`

待你在云上完成：

- [ ] 仓库推到 Codeup/Gitee，确认 DLC 能克隆
- [ ] 创建代码配置，**固定 commit hash**
- [ ] 数据方案二选一：
  - A) 传 OSS，注册成通用数据集（训练时挂到 /mnt/data，读写）
  - B) 跑 `prepare_dataset.py` 云端准备，再把输出目录注册成通用数据集
- [ ] 确认数据挂载是读写（检查点与数据同盘）
- [ ] 确认镜像有 `torch>=2.4`
- [ ] `ITERS=20` 单机 8 卡冒烟，**先看 preflight 全绿**
- [ ] 核对 8 卡 20 步 loss 与单卡 20 步 loss 一致
- [ ] 2 节点冒烟，确认 `[ddp]` 的 RANK 是 0/1
- [ ] 正式训练，确认检查点写回 `/mnt/data/output`
- [ ] 拉回 checkpoint 跑 `eval/eval_protocol.py` 核对口径

---

## 九、和评测体系的衔接

DLC 训完的检查点：

1. **L1 快速评测**：拉回本地，`eval/eval_protocol.py` 算固定窗口 loss
2. **L2 对外评测**：`eval/export_hf.py` 导出 HF 格式 → 注册到 PAI 模型资产 → ModelEval

两条路共用同一份导出产物，保证口径一致。

**每个实验请记录三元组**：`commit hash` + `配置` + `val_loss`。
没有这个，消融结果无法回溯，噪声底也就白测了。
