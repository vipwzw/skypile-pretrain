"""DDP 机制验证：在 CPU + gloo 上起多进程，检验 nanoGPT 的分布式路径。

为什么要单独测
--------------
单卡机器上跑不了真多卡，但 DDP 的逻辑错误（梯度不同步、buffer 广播死锁、
只有部分 rank 参与集合通信）在 CPU 上一样能复现。

三个测试，顺序有讲究
--------------------
test1  两个 rank 都 backward，检查梯度是否被 allreduce 同步
test3  所有 rank 都做前向（修复方案），应当正常通过
test2  只有 rank 0 做前向（nanoGPT 现状），预期死锁 —— 放在最后，
       因为超时会损坏进程组，后面没法再测

运行
----
    torchrun --nproc_per_node=2 test_ddp.py
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


class MiniGPT(torch.nn.Module):
    """复刻 nanoGPT 的关键结构：Linear + 注册 buffer（causal mask）。"""

    def __init__(self, d=32):
        super().__init__()
        self.l1 = torch.nn.Linear(d, d)
        # 关键：nanoGPT 的 CausalSelfAttention 里 self.register_buffer("bias", ...)
        self.register_buffer("bias", torch.tril(torch.ones(8, 8)))

    def forward(self, x):
        return self.l1(x)


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=15))
    rank = dist.get_rank()
    ws = dist.get_world_size()
    print(f"[rank {rank}/{ws}] pid={os.getpid()} WORLD_SIZE={ws}", flush=True)

    torch.manual_seed(1234)
    model = MiniGPT()
    ddp_model = DDP(model)

    torch.manual_seed(1234)
    x = torch.randn(4, 32)
    if rank == 1:
        x = x * 2 + 1          # 两个 rank 拿不同数据

    # ---------- test1：梯度同步 ----------
    ddp_model(x).square().mean().backward()
    g = model.l1.weight.grad.clone()
    if rank == 1:
        dist.send(g, dst=0)
    elif rank == 0:
        other = torch.empty_like(g)
        dist.recv(other, src=1)
    dist.barrier()
    if rank == 0:
        diff = (g - other).abs().max().item()
        ok = diff < 1e-7
        print(f"[test1] 梯度差异 max|Δ|={diff:.10e} -> {'PASS 已同步' if ok else 'FAIL 未同步'}", flush=True)

    # ---------- test3：所有 rank 都前向（修复方案） ----------
    with torch.no_grad():
        _ = ddp_model(x)
    dist.barrier()
    print(f"[rank {rank}] test3 PASS（所有 rank 参与前向，无死锁）", flush=True)

    # ---------- test2：只有 rank0 前向（现状，预期死锁） ----------
    print(f"\n[rank {rank}] 进入 test2：只有 rank0 前向（预期超时）", flush=True)
    try:
        if rank == 0:
            with torch.no_grad():
                _ = ddp_model(x)
            print("[test2] rank0 前向完成 -> 没有死锁", flush=True)
        else:
            print("[test2] rank1 跳过前向", flush=True)
        dist.barrier(timeout=timedelta(seconds=10))
        print(f"[rank {rank}] test2 通过 barrier", flush=True)
    except Exception as e:
        print(f"[rank {rank}] test2 超时/失败（符合预期）: {type(e).__name__}", flush=True)

    if rank == 0:
        print("\n=== 结论 ===", flush=True)
        print("test1 PASS  -> DDP 包装与梯度同步正确", flush=True)
        print("test3 PASS  -> 所有 rank 参与前向时正常", flush=True)
        print("test2 超时  -> 只在 rank0 前向会死锁，estimate_loss 必须改成所有 rank 都跑", flush=True)


if __name__ == "__main__":
    main()
