"""确定性验证集评测：固定窗口 loss + bootstrap 置信区间。

设计要点
--------
1. **固定无重叠窗口**：整个验证集按 block_size 切成互不重叠的窗口，
   任何两个模型都在完全相同的 token 上评测，后续可做配对比较。
2. **bootstrap 置信区间**：量化"评测本身"的采样噪声，区分真实差异和评估抖动。
3. **输出逐窗口 loss**：供 compare_runs.py 做配对显著性检验。

基于 HuggingFace 格式的模型目录（由 export_hf.py 生成），
与 PAI ModelEval / vLLM 使用的是同一份权重。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


@torch.no_grad()
def evaluate(model, data_path, block_size=1024, batch_size=16, max_windows=None,
             device="cuda", dtype=torch.float16):
    """在整个验证集上，用无重叠窗口计算逐窗口 loss。"""
    data = np.memmap(data_path, dtype=np.uint16, mode="r")
    n_tokens = len(data)
    n_windows = (n_tokens - 1) // block_size
    if max_windows:
        n_windows = min(n_windows, max_windows)

    losses = []
    for start in range(0, n_windows, batch_size):
        idxs = np.arange(start, min(start + batch_size, n_windows)) * block_size
        x = np.stack([data[i:i + block_size] for i in idxs]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + block_size] for i in idxs]).astype(np.int64)
        xb = torch.from_numpy(x).to(device)
        yb = torch.from_numpy(y).to(device)
        with torch.autocast(device_type="cuda", dtype=dtype):
            logits = model(input_ids=xb).logits.float()
        per_token = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none"
        ).view(xb.size(0), -1)
        losses.extend(per_token.mean(dim=1).cpu().tolist())

    return np.asarray(losses, dtype=np.float64), n_windows, n_tokens


def bootstrap_ci(losses, n_boot=2000, alpha=0.05, seed=0):
    """对窗口 loss 做 bootstrap，估计均值的置信区间。"""
    rng = np.random.default_rng(seed)
    n = len(losses)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = losses[rng.integers(0, n, n)].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(losses.mean()), float(lo), float(hi), float(means.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 格式模型目录")
    ap.add_argument("--val", default="/mnt/workspace/pretrain/data/bin/val.bin")
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="cuda"
    ).eval()

    losses, n_win, n_tok = evaluate(
        model, args.val, args.block_size, args.batch_size, args.max_windows
    )
    mean, lo, hi, boot_sd = bootstrap_ci(losses)

    result = {
        "model": str(args.model),
        "val_tokens": n_tok,
        "windows": n_win,
        "block_size": args.block_size,
        "val_loss": mean,
        "perplexity": math.exp(mean),
        "ci95": [lo, hi],
        "bootstrap_sd": boot_sd,
        "window_losses": [round(x, 6) for x in losses],
    }

    print(f"model      : {args.model}")
    print(f"windows    : {n_win}  ({n_tok:,} tokens)")
    print(f"val loss   : {mean:.5f}   [95% CI {lo:.5f}, {hi:.5f}]")
    print(f"perplexity : {math.exp(mean):.3f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False))
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
