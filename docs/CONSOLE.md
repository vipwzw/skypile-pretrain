# PAI 控制台：创建 DLC 任务怎么填

> 面向「控制台点选创建任务」，不是 CLI。两份任务：**数据准备**和**训练**。
> CLI 方式见 `deploy/submit_prepare.sh` / `deploy/submit_dlc.sh`。

---

## 零、两条命令（可直接粘贴）

### 数据准备任务（CPU，跑一次）

```
cd /workspace && python deploy/prepare_dataset.py --out-dir /mnt/output/skypile-data --num-shards 42
```

### 训练任务（GPU）

```
bash /workspace/deploy/run_train.sh
```

需要改参数就在前面加环境变量：

```
NAME=smoke ITERS=20 bash /workspace/deploy/run_train.sh
NAME=exp-rope ITERS=19073 DTYPE=bfloat16 bash /workspace/deploy/run_train.sh
```

> 训练为什么用脚本而不是把长命令贴进控制台：
> 多机需要 `$WORLD_SIZE` / `$RANK` / `$MASTER_ADDR`，控制台是否展开这些变量
> 取决于版本、不可依赖；放进脚本由 bash 自己展开，行为确定。
> 同时 GPU 数量用 `nvidia-smi` 自动探测，预检作为硬门槛。

---

## 一、数据准备任务

### 存储挂载

| 挂载项 | 选择 | 挂载路径 | 权限 |
|---|---|---|---|
| 代码配置 | 你创建的 Git 代码配置 | `/workspace` | 只读 |
| 数据集 | **输出数据集**（可写） | `/mnt/output` | 读写 |

**不需要挂数据数据集**——准备任务自己从 ModelScope 下载。

### 资源

| 项 | 值 |
|---|---|
| 资源类型 | CPU（通用计算） |
| 规格 | 8 核 32GB |
| Worker 数量 | 1 |

### 环境信息 → 启动命令

```
cd /workspace && python deploy/prepare_dataset.py --out-dir /mnt/output/skypile-data --num-shards 42
```

先验证链路可以用 `--num-shards 1 --tokenizer-sample 5000`，约 5 分钟出结果。

### 镜像要求

需要 `torch / numpy / pyarrow / tokenizers / modelscope`。
缺 `modelscope` 的话命令前加：

```
pip install -q modelscope -i https://mirrors.aliyun.com/pypi/simple && cd /workspace && python deploy/prepare_dataset.py ...
```

---

## 二、训练任务

### 存储挂载

| 挂载项 | 选择 | 挂载路径 | 权限 |
|---|---|---|---|
| 代码配置 | 同一份 Git 代码配置 | `/workspace` | 只读 |
| 数据集 | **数据通用数据集**（准备任务的产物注册而来） | `/mnt/data` | 只读 |
| 数据集 | **输出数据集** | `/mnt/output` | 读写 |

**三个挂载缺一不可**。只读的数据挂载下写不了检查点，输出必须单独挂。

### 资源

| 项 | 值 |
|---|---|
| 资源类型 | GPU |
| 规格 | 8 卡（如 ecs.gn7i / gn7e） |
| Worker 数量 | 先填 1，验证通过后再加 |

### 环境信息 → 启动命令

冒烟（20 步，确认环境）：

```
NAME=smoke ITERS=20 bash /workspace/deploy/run_train.sh
```

正式训练：

```
NAME=skypile-109m ITERS=19073 bash /workspace/deploy/run_train.sh
```

多机（Worker 数量填 N 后，命令不变）：

```
NAME=skypile-109m-4x8 ITERS=19073 bash /workspace/deploy/run_train.sh
```

脚本会自己读 `WORLD_SIZE` / `RANK` / `MASTER_ADDR` / `MASTER_PORT` 判断单机还是多机。

### 精度：必须按卡型选

| GPU | DTYPE 填 | 说明 |
|---|---|---|
| A100 / A800 | `bfloat16`（默认） | 原生支持 |
| A10 | `bfloat16`（默认） | 原生支持 |
| **V100** | **`float16`** | sm_70 无 bf16 张量核心，实测 bf16 慢 6.4 倍 |

V100 上要写：

```
NAME=skypile-109m DTYPE=float16 ITERS=19073 bash /workspace/deploy/run_train.sh
```

> `torch.cuda.is_bf16_supported()` 在 V100 上会误报 True，
> 但脚本里是显式传参，不会被自动判断带偏。

---

## 三、`run_train.sh` 支持的环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `NAME` | `skypile-<时间>` | 作业名，也是输出子目录名 |
| `ITERS` | 19073 | 19073 × 524288 ≈ 10B token |
| `DTYPE` | `bfloat16` | V100 必须改 `float16` |
| `LR` | `6e-4` | 峰值学习率 |
| `MIN_LR` | `6e-5` | 余弦衰减终点 |
| `WARMUP` | 715 | 预热步数（GPT-3 配方） |
| `EVAL_INTERVAL` | 250 | 每多少步评估+存点 |
| `EVAL_ITERS` | 50 | 评估用多少 batch |
| `EXTRA_ARGS` | 空 | 追加给 train.py，如 `--n_layer=16` |
| `CODE_ROOT` | `/workspace` | 代码挂载点 |
| `DATA_ROOT` | `/mnt/data` | 数据挂载点 |
| `OUT_ROOT` | `/mnt/output` | 输出挂载点 |

批量大小是固定的：`batch_size=8 × block_size=1024 × grad_accum=64 = 524288 token/步`。
`grad_accum` 不要按卡数手工除——nanoGPT 内部会自己除 world_size。

---

## 四、提交后先看这几行

日志开头应该出现：

```
==============================================
作业名    : smoke
检测到 8 张 GPU:
    0, NVIDIA A100-SXM4-80GB, 81920 MiB
    ...
单节点模式
==============================================
DLC 环境预检
[✓] 词表大小: PASS  vocab_size=32000（与预期一致）
...
结果: N PASS / N WARN / 0 FAIL
预检通过，可以开始训练。
[ddp] RANK=0 LOCAL_RANK=0 WORLD_SIZE=8 device=cuda:0 master=True
tokens per iteration will be: 524,288
found vocab_size = 32000
number of parameters: 109.53M
```

### 四个必须核对的数字

| 看到什么 | 说明 |
|---|---|
| `vocab_size = 32000` | 如果是 50304，说明 `meta.pkl` 没挂上，模型参数会变成 123.59M |
| `number of parameters: 109.53M` | 对不上就是词表错了 |
| `tokens per iteration: 524,288` | 对不上说明 `grad_accum` 被手工除过 |
| `WORLD_SIZE=8`（8 卡时） | `[ddp]` 打印的应该是总进程数，不是节点数 |

任何一项不对，**立刻停任务**，别等它跑完。

---

## 五、常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `FileNotFoundError: configurator.py` | 在仓库根目录跑了 `train.py` | 用 `run_train.sh`，它会 `cd nanoGPT` |
| `number of parameters: 123.59M` | 缺 `meta.pkl` | 检查数据挂载路径和 `dataset` 名字 |
| 预检 `输出目录: FAIL` | 输出路径落在只读数据挂载下 | 改成 `/mnt/output/...` |
| 任务卡住不动 | 多机 rendezvous 没配好 | 先只跑 1 个 worker |
| `NCCL error` / 显存不足 | batch 太大或不匹配卡型 | `batch_size` 固定 8，先别动 |
| 训练慢 6 倍 | V100 上用了 bf16 | `DTYPE=float16` |
