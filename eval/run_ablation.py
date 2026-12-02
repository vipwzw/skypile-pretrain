"""多种子消融运行器：量化"同配置不同种子"的自然波动（噪声底）。

用法
----
    python eval/run_ablation.py --name baseline --seeds 0,1,2 --iters 4500
    python eval/run_ablation.py --name rope     --seeds 0,1,2 --iters 4500 --block_size 1024

流程（每个种子）
----------------
1. 用 train.py 训练，输出到 abl/<name>/seed<S>
2. export_hf.py 导出成 HF 目录
3. eval_protocol.py 在固定窗口上评测

汇总输出 mean / std / 噪声底。噪声底 = 2 * std（约 95% 覆盖），
任何单次改动的提升必须超过它才算真实信号。
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/workspace/pretrain")
NANO = ROOT / "nanoGPT"
EVAL = ROOT / "eval"


def run(cmd, log_path, cwd=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}), see {log_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--iters", type=int, default=4500)
    ap.add_argument("--extra", default="",
                    help='传给 train.py 的额外参数，如 --extra="--n_layer 12 --n_embd 768"')
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    exp_dir = ROOT / "abl" / args.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = exp_dir / "run.log"

    results = []
    for s in seeds:
        run_dir = exp_dir / f"seed{s}"
        hf_dir = exp_dir / f"seed{s}-hf"
        out_json = EVAL / "runs" / f"abl-{args.name}-seed{s}.json"

        print(f"\n=== seed {s} : train ===", flush=True)
        train_cmd = [
            sys.executable, "train.py",
            "--dataset=skypile",
            f"--out_dir={run_dir}",
            "--dtype=float16", "--compile=True",
            "--batch_size=8", "--gradient_accumulation_steps=32",
            "--block_size=1024",
            f"--max_iters={args.iters}", f"--lr_decay_iters={args.iters}",
            f"--warmup_iters={max(1, min(200, args.iters // 10))}", "--learning_rate=6e-4", "--min_lr=6e-5",
            f"--eval_interval={max(args.iters, 1)}", "--eval_iters=20",
            "--log_interval=100", "--wandb_log=False",
            f"--seed={s}",
        ] + shlex.split(args.extra)
        run(train_cmd, log, cwd=NANO)

        print(f"=== seed {s} : export ===", flush=True)
        run([sys.executable, str(EVAL / "export_hf.py"),
             f"--ckpt={run_dir}/ckpt.pt", f"--out={hf_dir}",
             "--skip-verify"], log)

        print(f"=== seed {s} : eval ===", flush=True)
        run([sys.executable, str(EVAL / "eval_protocol.py"),
             f"--model={hf_dir}", f"--out={out_json}"], log)

        results.append(json.loads(out_json.read_text())["val_loss"])
        print(f"seed {s}: val_loss={results[-1]:.5f}", flush=True)

    arr = np.asarray(results)
    summary = {
        "experiment": args.name,
        "seeds": seeds,
        "iters": args.iters,
        "val_losses": [float(x) for x in arr],
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "noise_floor_2sigma": float(2 * arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "range": [float(arr.min()), float(arr.max())],
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n" + "=" * 60)
    print(f"experiment : {args.name}")
    print(f"val losses : {[round(x, 5) for x in results]}")
    print(f"mean ± std : {summary['mean']:.5f} ± {summary['std']:.5f}")
    print(f"噪声底(2σ) : {summary['noise_floor_2sigma']:.5f} nats")
    print(f"极差       : {summary['range'][0]:.5f} ~ {summary['range'][1]:.5f}")
    print("=> 后续任何改动的提升必须超过噪声底才算真实信号")


if __name__ == "__main__":
    main()
