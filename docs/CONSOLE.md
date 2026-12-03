# PAI 控制台：创建 DLC 任务怎么填

> 面向「控制台点选创建任务」，不是 CLI。两份任务：**数据准备**和**训练**。
> CLI 方式见 `deploy/submit_prepare.sh` / `deploy/submit_dlc.sh`。

---

## 零、两条命令（可直接粘贴）

### 数据准备任务（CPU，跑一次）

```
cd /root/code && python deploy/prepare_dataset.py --out-dir /mnt/data/output/skypile-data --num-shards 42
```

### 训练任务（GPU）

```
bash /root/code/deploy/run_train.sh
```

需要改参数就在前面加环境变量：

```
NAME=smoke ITERS=20 bash /root/code/deploy/run_train.sh
NAME=exp-rope ITERS=19073 DTYPE=bfloat16 bash /root/code/deploy/run_train.sh
# 10 worker × 1 卡（每节点 1 张 A10 24G）：grad_accum 自动降到 60，ITERS 自动按 10B token 推算
NAME=skypile-109m-10x1 bash /root/code/deploy/run_train.sh
```

> 训练为什么用脚本而不是把长命令贴进控制台：
> 多机需要 `$WORLD_SIZE` / `$RANK` / `$MASTER_ADDR`，控制台是否展开这些变量
> 取决于版本、不可依赖；放进脚本由 bash 自己展开，行为确定。
> 同时 GPU 数量用 `nvidia-smi` 自动探测，预检作为硬门槛。

---

## 零·五、「机器上没有脚本」是怎么回事

**DLC 容器是无状态的。** 每次启动都是全新容器，只有基础镜像里的东西。
脚本不会「留在机器上」——必须每次从外部注入。

PAI 提供三种注入方式：

| 方式 | 机制 | 适用 |
|---|---|---|
| **代码配置**（推荐） | 任务启动时 PAI 自动从 Git 克隆到挂载点 | 正式训练，可固定 commit |
| 镜像内置 | 自己构建 Dockerfile 把代码 COPY 进去 | 代码极少变动、追求启动速度 |
| 命令里 clone | 启动命令第一句 `git clone` | 临时调试、没有代码配置时 |

**如果任务已经启动了但没脚本**：运行中的 DLC 任务没有交互终端，**不能追加代码**，
只能改配置重新提交。DSW（交互式建模）例外，见下。

### 情况 A：DLC 训练任务没脚本

改任务配置补上「代码配置」再提交，或者用下面这条自包含命令（已验证可跑通）：

```
git clone https://github.com/vipwzw/skypile-pretrain.git /root/code && cd /root/code && git checkout ea609bcc8a44569529279164b242d1bf7accc49e && NAME=smoke ITERS=20 bash deploy/run_train.sh
```

**必须 checkout 到具体 commit**，否则每次跑到的是分支头，实验无法复现。

缺点：每个任务都要克隆一次，多机时每个节点都克隆，浪费时间且依赖网络。

### 情况 B：DSW 实例没脚本

DSW 有终端，工作目录可持久化。克隆一次即可：

```bash
cd /mnt/workspace
git clone https://github.com/vipwzw/skypile-pretrain.git code
cd code && git checkout ea609bcc8a44569529279164b242d1bf7accc49e
```

之后这个 DSW 里一直能用，改代码就 `git pull`。

### 如果 DLC 访问不了 GitHub

国内 DLC 访问 GitHub 经常很慢或超时。三个备选：

1. **换国内托管**：把仓库导入 Gitee / 阿里云 Codeup，代码配置填新地址
2. **代码打进镜像**：Dockerfile 里 `COPY . /root/code`，推到 ACR
3. **OSS 中转**：代码打包成 tar 放 OSS，当数据集挂载，启动命令里解压

```bash
# 方案 3 的启动命令形态
mkdir -p /root/code && tar -xf /mnt/data/code.tar -C /root/code && bash /root/code/deploy/run_train.sh
```

**判断方法**：先用一个最短任务测连通——启动命令填
`timeout 20 git ls-remote https://github.com/vipwzw/skypile-pretrain.git`
能看到 commit hash 就通，超时就换托管。

---

## 一、数据准备任务

### 存储挂载

| 挂载项 | 选择 | 挂载路径 | 权限 |
|---|---|---|---|
| 代码配置 | 你创建的 Git 代码配置 | `/root/code` | 可写 |
| 数据集 | **可写数据集**（产物落这里） | `/mnt/data` | 读写 |

**不需要挂数据数据集**——准备任务自己从 ModelScope 下载。
产物在 `/mnt/data/output/skypile-data/`，完成后把这个目录注册成通用数据集。

### 资源

| 项 | 值 |
|---|---|
| 资源类型 | CPU（通用计算） |
| 规格 | 8 核 32GB |
| Worker 数量 | 1 |

### 环境信息 → 启动命令

```
cd /root/code && python deploy/prepare_dataset.py --out-dir /mnt/data/output/skypile-data --num-shards 42
```

先验证链路可以用 `--num-shards 1 --tokenizer-sample 5000`，约 5 分钟出结果。

### 镜像要求

需要 `torch / numpy / pyarrow / tokenizers / modelscope`。
缺 `modelscope` 的话命令前加：

```
pip install -q modelscope -i https://mirrors.aliyun.com/pypi/simple && cd /root/code && python deploy/prepare_dataset.py ...
```

---

## 二、训练任务

### 存储挂载

| 挂载项 | 选择 | 挂载路径 | 权限 |
|---|---|---|---|
| 代码配置 | 同一份 Git 代码配置 | `/root/code` | 可写 |
| 数据集 | **数据通用数据集**（准备任务的产物注册而来） | `/mnt/data` | 读写 |

**两个挂载就够**。数据挂载本身可写，检查点直接写 `/mnt/data/output/<NAME>`；
如果以后把数据挂载改成只读，就必须另挂一个可写挂载并用 `OUT_ROOT` 指过去。

### 资源

| 项 | 值 |
|---|---|
| 资源类型 | GPU |
| 规格 | 8 卡（如 ecs.gn7i / gn7e） |
| Worker 数量 | 先填 1，验证通过后再加 |

### 环境信息 → 启动命令

冒烟（20 步，确认环境）：

```
NAME=smoke ITERS=20 bash /root/code/deploy/run_train.sh
```

正式训练：

```
NAME=skypile-109m ITERS=19073 bash /root/code/deploy/run_train.sh
```

多机（Worker 数量填 N 后，命令不变）：

```
NAME=skypile-109m-4x8 ITERS=19073 bash /root/code/deploy/run_train.sh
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
NAME=skypile-109m DTYPE=float16 ITERS=19073 bash /root/code/deploy/run_train.sh
```

> `torch.cuda.is_bf16_supported()` 在 V100 上会误报 True，
> 但脚本里是显式传参，不会被自动判断带偏。

---

## 三、`run_train.sh` 支持的环境变量

拓扑不用在命令里写死，脚本自己识别：

| 项 | 来源（按优先级） |
|---|---|
| 节点数 | DLC 注入的 `WORLD_SIZE`；未注入按 1（单机） |
| 每节点 GPU 数 | `CUDA_VISIBLE_DEVICES` → `NPROC_PER_NODE` → `nvidia-smi` |
| world_size | 节点数 × 每节点 GPU 数 |

`grad_accum` 自动取「最接近 64 的 world_size 倍数」，`ITERS` 没显式给时按
`TOKENS`（默认 10B）推算，所以 10 worker × 1 卡这类不能整除 64 的规模也能直接跑。

| 变量 | 默认 | 说明 |
|---|---|---|
| `NAME` | `skypile-<时间>` | 作业名，也是输出子目录名 |
| `ITERS` | 按 `TOKENS` 推算 | 例：8 卡 19073 步、10 卡 20345 步，都约 10B token |
| `TOKENS` | `10000000000` | token 预算，只在没给 `ITERS` 时用来推算步数 |
| `GRAD_ACCUM` | 自动 | 最接近 64 的 world_size 倍数：8 卡 → 64，10 卡 → 60，13 卡 → 65 |
| `DTYPE` | `bfloat16` | V100 必须改 `float16` |
| `LR` | `6e-4` | 峰值学习率 |
| `MIN_LR` | `6e-5` | 余弦衰减终点 |
| `WARMUP` | 715 | 预热步数（GPT-3 配方） |
| `EVAL_INTERVAL` | 250 | 每多少步评估+存点 |
| `EVAL_ITERS` | 50 | 评估用多少 batch |
| `EXTRA_ARGS` | 空 | 追加给 train.py，如 `--n_layer=16` |
| `CODE_ROOT` | `/root/code` | 代码挂载点 |
| `DATA_ROOT` | `/mnt/data` | 数据挂载点（可写） |
| `OUT_ROOT` | `${DATA_ROOT}/output` | 输出目录，默认 `/mnt/data/output` |

批量大小是固定的：`batch_size=8 × block_size=1024 × grad_accum`，与卡数无关。
`grad_accum` 不要按卡数手工除——nanoGPT 内部会自己除 world_size；
但传入值必须能被 world_size 整除，所以脚本自动取整：

| 卡数 | 传入 grad_accum | 每卡实际 | tokens/步 |
|---|---|---|---|
| 1 / 8 / 64 | 64 | 64 / 8 / 1 | 524,288 |
| 10（本方案 10 worker × 1 A10） | 60 | 6 | 491,520 |
| 13 | 65 | 5 | 532,480 |
| 24（3 worker × 8 卡） | 72 | 3 | 589,824 |
| 80（10 worker × 8 卡） | 80 | 1 | 655,360 |

---

## 四、提交后先看这几行

日志开头应该出现：

```
==============================================
作业名    : smoke
拓扑识别: 节点数=1（WORLD_SIZE=未注入） × 本节点 GPU=8（NPROC_PER_NODE=未注入, CUDA_VISIBLE_DEVICES=未设置） = world_size 8
本节点 GPU:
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
| `tokens per iteration: 491,520` | 10 卡时自动 `grad_accum=60` 的预期值；8 卡是 524,288。对不上说明 `grad_accum` 被手工除过 |
| `WORLD_SIZE=10`（10 个 1 卡 worker） | `[ddp]` 打印的应该是总进程数（节点数 × 每节点卡数），不是节点数 |

任何一项不对，**立刻停任务**，别等它跑完。

---

## 五、常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `FileNotFoundError: configurator.py` | 在仓库根目录跑了 `train.py` | 用 `run_train.sh`，它会 `cd nanoGPT` |
| `number of parameters: 123.59M` | 缺 `meta.pkl` | 检查数据挂载路径和 `dataset` 名字 |
| 预检 `输出目录: FAIL` | 输出目录不可写 | 确认 `/mnt/data` 是读写挂载，或把 `OUT_ROOT` 指到其它可写挂载 |
| 任务卡住不动 | 多机 rendezvous 没配好 | 先只跑 1 个 worker |
| `NCCL error` / 显存不足 | batch 太大或不匹配卡型 | `batch_size` 固定 8，先别动 |
| 训练慢 6 倍 | V100 上用了 bf16 | `DTYPE=float16` |
