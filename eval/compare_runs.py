"""配对显著性检验：判断两个模型的验证集 loss 差异是否真实。

为什么必须配对
--------------
同一窗口上的两个模型 loss 高度相关（都来自同一段文本），
配对差的方差远小于两组独立均值的方差，能显著提高检出能力。

判读规则
--------
- p < 0.05 且 |delta| 超过噪声底 -> 差异可信
- 噪声底应由多种子实验测得（见 docs/EVAL_PROTOCOL.md），
  单次训练之间的自然波动通常远大于评测采样误差。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def paired_test(a, b, n_boot=10000, seed=0):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) != len(b):
        raise SystemExit(f"窗口数不一致: {len(a)} vs {len(b)}，两者必须在同一窗口集上评测")

    diff = a - b                      # 负值表示 a 更好（loss 更低）
    n = len(diff)
    obs = diff.mean()

    rng = np.random.default_rng(seed)
    boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boot, [0.025, 0.975])

    # 双尾 bootstrap p 值：差值分布跨过 0 的概率
    p = float(min((boot <= 0).mean(), (boot >= 0).mean()) * 2)

    # 配对 t 统计量
    sd = diff.std(ddof=1)
    t = obs / (sd / np.sqrt(n)) if sd > 0 else float("inf")

    return {
        "n_windows": n,
        "delta": float(obs),
        "ci95": [float(lo), float(hi)],
        "p_value": p,
        "t_stat": float(t),
        "std_of_diff": float(sd),
        "significant": bool(p < 0.05 and (lo > 0 or hi < 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="实验组的结果 JSON")
    ap.add_argument("--b", required=True, help="对照组的结果 JSON")
    ap.add_argument("--noise-floor", type=float, default=None,
                    help="多种子测得的噪声底（nats）；给出则额外判断 delta 是否超过它")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ra = json.loads(Path(args.a).read_text())
    rb = json.loads(Path(args.b).read_text())

    print(f"A: {ra['model']}  loss={ra['val_loss']:.5f}")
    print(f"B: {rb['model']}  loss={rb['val_loss']:.5f}")

    r = paired_test(ra["window_losses"], rb["window_losses"])
    r["a"] = ra["model"]
    r["b"] = rb["model"]
    r["loss_a"] = ra["val_loss"]
    r["loss_b"] = rb["val_loss"]

    print(f"\n配对差 (A-B): {r['delta']:+.5f} nats  95% CI [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]")
    print(f"bootstrap p  : {r['p_value']:.4f}   t={r['t_stat']:+.2f}")
    print(f"统计显著     : {'YES' if r['significant'] else 'NO'}")

    if args.noise_floor is not None:
        beats = abs(r["delta"]) > args.noise_floor
        r["noise_floor"] = args.noise_floor
        r["beats_noise_floor"] = bool(beats)
        print(f"噪声底       : {args.noise_floor:.5f}  -> "
              f"{'超过噪声底，可认为真实提升' if beats else '未超过噪声底，可能只是种子抖动'}")

    verdict = r["significant"] and (args.noise_floor is None or r["beats_noise_floor"])
    print(f"\n结论: {'A 显著优于 B' if verdict and r['delta'] < 0 else 'B 显著优于 A' if verdict and r['delta'] > 0 else '无显著差异'}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(r, ensure_ascii=False, indent=2))
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
