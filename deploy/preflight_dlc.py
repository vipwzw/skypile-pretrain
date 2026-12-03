"""DLC 容器内启动前的环境预检。

在 DLC 任务的最开始跑一次，把所有会导致"跑了几个小时才发现错了"的问题提前暴露。

检查项
------
1. 分布式环境变量（多机最容易配错的地方）
2. GPU 可见性与型号
3. 数据文件是否可读、大小是否合理
4. **词表大小是否与 meta.pkl 一致** —— 这一项最阴险：
   meta.pkl 缺失时 train.py 会静默退回 50404 词表，模型参数从 109M 变成 123M，
   不报错，但训出来的模型完全不可用。
5. 精度支持（bf16 在 V100 上会误报）
6. 可写性（checkpoint 目录）

用法
----
    python deploy/preflight_dlc.py --data-root /mnt/data --out-dir /mnt/data/runs/exp1
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import tempfile
from pathlib import Path

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
results: list[tuple[str, str, str]] = []


def probe_writable(d: Path) -> None:
    """在目录里建一个临时文件再删掉，验证真的可写。

    文件名用 mkstemp 生成，多机（多个节点同时跑预检、共享同一个 NAS）时
    不会互相覆盖/删掉对方的探测文件；写死 .write_probe 会偶发 FileNotFoundError。
    """
    fd, name = tempfile.mkstemp(prefix=".write_probe_", dir=str(d))
    os.close(fd)
    os.unlink(name)


def check(name, status, detail=""):
    results.append((name, status, detail))
    icon = {PASS: "✓", FAIL: "✗", WARN: "!"}[status]
    print(f"[{icon}] {name}: {status}  {detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/mnt/data"))
    ap.add_argument("--dataset", default="skypile")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--expect-vocab", type=int, default=32000)
    args = ap.parse_args()

    print("=" * 70)
    print("DLC 环境预检")
    print("=" * 70)

    # ---- 1. 分布式环境 ----
    env = {k: os.environ.get(k) for k in
           ["RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
            "NPROC_PER_NODE"]}
    print("\n[1] 分布式环境变量")
    for k, v in env.items():
        print(f"    {k} = {v}")
    if env["RANK"] is None:
        check("分布式变量", WARN, "未检测到 RANK，当前是单进程运行")
    elif env["WORLD_SIZE"] == "1":
        check("分布式变量", PASS, "单节点单进程")
    else:
        check("分布式变量", PASS, f"RANK={env['RANK']} / WORLD_SIZE={env['WORLD_SIZE']}")

    # ---- 2. GPU ----
    print("\n[2] GPU")
    try:
        import torch
        n = torch.cuda.device_count()
        if n == 0:
            check("GPU", FAIL, "torch.cuda.device_count() == 0")
        else:
            names = [torch.cuda.get_device_name(i) for i in range(n)]
            check("GPU", PASS, f"{n} 张: {names[0]}")
            expect = os.environ.get("NPROC_PER_NODE", "")
            if expect.isdigit() and int(expect) != n:
                check("GPU 数量", WARN,
                      f"torch 可见 {n} 张，但 NPROC_PER_NODE={expect}，"
                      f"多机 world_size 会按 {n} 算，请核对控制台的每节点 GPU 数")
            cap = torch.cuda.get_device_capability(0)
            print(f"    计算能力 sm_{cap[0]}{cap[1]}")
            if cap[0] < 8:
                print(f"    ! sm_{cap[0]}{cap[1]} 无 FlashAttention、无原生 bf16，必须用 fp16")
    except Exception as e:
        check("GPU", FAIL, f"{type(e).__name__}: {e}")

    # ---- 3. 数据 ----
    print("\n[3] 数据")
    data_dir = Path(args.data_root) / args.dataset
    for fn in ["train.bin", "val.bin", "meta.pkl"]:
        p = data_dir / fn
        if p.exists():
            size = p.stat().st_size
            check(f"数据 {fn}", PASS, f"{size/1e9:.2f} GB" if fn.endswith(".bin") else f"{size} B")
        else:
            check(f"数据 {fn}", FAIL, f"不存在: {p}")

    # ---- 4. 词表一致性（最关键的静默错误） ----
    print("\n[4] 词表一致性")
    meta_path = data_dir / "meta.pkl"
    if meta_path.exists():
        try:
            meta = pickle.load(open(meta_path, "rb"))
            vs = meta.get("vocab_size")
            if vs == args.expect_vocab:
                check("词表大小", PASS, f"vocab_size={vs}（与预期一致）")
            else:
                check("词表大小", WARN, f"vocab_size={vs}，预期 {args.expect_vocab}")
        except Exception as e:
            check("词表大小", FAIL, f"读取 meta.pkl 失败: {e}")
    else:
        check("词表大小", FAIL, "meta.pkl 缺失 -> train.py 会静默使用 50304 词表，模型参数错误！")

    # ---- 5. 精度 ----
    print("\n[5] 精度支持")
    try:
        import torch
        bf16 = torch.cuda.is_bf16_supported()
        if bf16:
            check("bf16", WARN,
                  "报告支持 bf16；注意 V100 上是软件模拟（实测慢 6.4 倍），sm<80 请用 fp16")
        else:
            check("bf16", PASS, "不支持 bf16 -> 应使用 fp16")
    except Exception as e:
        check("bf16", FAIL, str(e))

    # ---- 6. 输出目录可写 ----
    # 不看路径"长在哪儿"，直接实测能不能写：输出可以放在数据挂载下，
    # 前提是那个挂载本身可写（本方案就是数据与输出同一个可写挂载）。
    print("\n[6] 输出可写性")
    if args.out_dir:
        od = Path(args.out_dir)
        under_data = od.resolve().is_relative_to(Path(args.data_root).resolve())
        try:
            od.mkdir(parents=True, exist_ok=True)
            probe_writable(od)
            note = "（位于数据挂载下，已实测可写）" if under_data else ""
            check("输出目录", PASS, f"{od}{note}")
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            if under_data:
                detail += f"；输出在数据挂载 {args.data_root} 下但不可写，请把 OUT_ROOT 改到可写挂载"
            check("输出目录", FAIL, detail)

    # ---- 7. 数据挂载权限 ----
    print("\n[7] 数据挂载权限")
    try:
        probe_writable(Path(args.data_root))
        check("数据挂载", PASS, "可写（本方案数据与输出共用这个挂载）")
    except (PermissionError, OSError):
        check("数据挂载", WARN, "只读；输出不能放在数据挂载下，OUT_ROOT 需指向其它可写挂载")
    except Exception as e:
        check("数据挂载", WARN, f"{type(e).__name__}: {e}")

    # ---- 汇总 ----
    print("\n" + "=" * 70)
    fails = [r for r in results if r[1] == FAIL]
    warns = [r for r in results if r[1] == WARN]
    print(f"结果: {len(results)-len(fails)-len(warns)} PASS / {len(warns)} WARN / {len(fails)} FAIL")
    if fails:
        print("\n失败项：")
        for n, _, d in fails:
            print(f"  ✗ {n}: {d}")
        print("\n预检未通过，终止。")
        sys.exit(1)
    print("预检通过，可以开始训练。")


if __name__ == "__main__":
    main()
