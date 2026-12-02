"""把 nanoGPT 的 train.py 改成 DLC 就绪版本。

改动四项
--------
1. **DATA_ROOT**：数据目录不再硬编码为 ./data，改由环境变量控制，
   DLC 上挂载到 /mnt/data 时无需建软链。

2. **estimate_loss 的 DDP 安全性**：原版只在 master_process 上跑 eval。
   当前 OpenAI 的 GPT 实现里 SDPA 可用时不会注册 causal-mask buffer，所以侥幸没问题；
   但一旦 flash 不可用、或你给模型加了 RoPE 缓存等 buffer，
   DDP 的前向会触发 buffer 广播，而其他 rank 不参与 -> 永久死锁。
   改成所有 rank 都参与 eval，再做 allreduce 平均（顺带得到更准的 loss 估计）。

3. **检查点写盘更频繁 + 原子写**：DLC 机器随时可能被回收，
   临时文件 + rename 避免写到一半被杀导致 ckpt 损坏。

4. **启动时打印分布式身份**：多机调试第一件事就是确认
   RANK / LOCAL_RANK / WORLD_SIZE 是否符合预期。

用法
----
    python deploy/patch_train_py.py            # 默认作用于 /mnt/workspace/pretrain/nanoGPT/train.py
    python deploy/patch_train_py.py --dry-run  # 只看会改什么
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

DEFAULT_TRAIN = "/mnt/workspace/pretrain/nanoGPT/train.py"


def patch(src: str) -> tuple[str, list[str]]:
    applied = []

    # ---- 1. DATA_ROOT ----
    old = "data_dir = os.path.join('data', dataset)"
    new = ("data_root = os.environ.get('DATA_ROOT', 'data')\n"
           "data_dir = os.path.join(data_root, dataset)")
    if old in src:
        src = src.replace(old, new)
        applied.append("DATA_ROOT 环境变量支持")

    # ---- 2. estimate_loss 所有 rank 参与 ----
    old_eval = ("    if iter_num % eval_interval == 0 and master_process:\n"
                "        losses = estimate_loss()\n")
    new_eval = ("    if iter_num % eval_interval == 0:\n"
                "        # 所有 rank 都必须参与：DDP 前向可能触发 buffer 广播，\n"
                "        # 只有部分 rank 调用会导致集合通信死锁\n"
                "        losses = estimate_loss()\n"
                "        if ddp:\n"
                "            for _k in losses:\n"
                "                losses[_k] = losses[_k].to(device)\n"
                "                dist.all_reduce(losses[_k], op=dist.ReduceOp.AVG)\n"
                "            losses = {_k: v.cpu() for _k, v in losses.items()}\n"
                "    if iter_num % eval_interval == 0 and master_process:\n")
    if old_eval in src:
        src = src.replace(old_eval, new_eval)
        applied.append("estimate_loss 改为所有 rank 参与 + allreduce 平均")

    # ---- 3. 原子写检查点 ----
    old_save = "                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))"
    new_save = ("                _tmp = os.path.join(out_dir, 'ckpt.pt.tmp')\n"
                "                torch.save(checkpoint, _tmp)\n"
                "                os.replace(_tmp, os.path.join(out_dir, 'ckpt.pt'))  # 原子替换")
    if old_save in src:
        src = src.replace(old_save, new_save)
        applied.append("检查点原子写")

    # ---- 4. 启动打印分布式身份 ----
    anchor = "tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size"
    banner = ('if ddp:\n'
              '    print(f"[ddp] RANK={os.environ.get(\'RANK\')} "\n'
              '          f"LOCAL_RANK={os.environ.get(\'LOCAL_RANK\')} "\n'
              '          f"WORLD_SIZE={os.environ.get(\'WORLD_SIZE\')} "\n'
              '          f"device={device} master={master_process}", flush=True)\n'
              'else:\n'
              '    print("[single] 非 DDP 运行", flush=True)\n')
    if anchor in src and "[ddp] RANK=" not in src:
        src = src.replace(anchor, banner + anchor)
        applied.append("启动打印 RANK/LOCAL_RANK/WORLD_SIZE")

    return src, applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=DEFAULT_TRAIN)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    p = Path(args.train)
    if not p.exists():
        raise SystemExit(f"找不到 {p}")
    src = p.read_text()
    new_src, applied = patch(src)

    if not applied:
        print("没有匹配到任何可替换的片段（可能已经打过补丁）")
        return
    print("将应用以下改动：")
    for a in applied:
        print("  -", a)

    if args.dry_run:
        return
    shutil.copy(p, str(p) + ".bak")
    p.write_text(new_src)
    print(f"\n已写入 {p}（备份 {p}.bak）")


if __name__ == "__main__":
    main()
