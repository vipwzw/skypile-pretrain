"""在 DLC 容器内准备训练数据：从 ModelScope 下载 → 训练分词器 → tokenize。

为什么在云端做
--------------
PAI 的挂载来源只有 OSS/NAS/CPFS，ModelScope 数据集不能直接挂。
但容器内 `modelscope download` 可用，所以让准备任务在云上下载并落到可写挂载，
再把该目录注册成通用数据集，供所有训练任务复用。
比从本地机器上传 30GB 快得多（实测云内 131MB/s）。

可复现性
--------
- `--revision` 固定数据集 commit，不跟 master
- 产物目录写 `manifest.json`，记录 revision / 分片清单 / token 数 / 分词器词表
- 与代码的 git commit 一起，构成「哪个 commit 的代码 + 哪版数据 + 什么配置」的完整溯源

幂等
----
各阶段产物已存在则跳过，中断后可重跑续做。

用法
----
    python deploy/prepare_dataset.py \
        --out-dir /mnt/data/output/skypile-data \
        --num-shards 42
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DATASET = "opencsg/chinese-fineweb-edu"
# 2026-07 的 master commit；固定它，避免数据集被更新后复现不了
DEFAULT_REVISION = "abc67b4404574981724d6f934739d41dda74089c"
SUBDIR = "Skypile"
VOCAB_SIZE = 32000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_download(raw_dir: Path, num_shards: int, revision: str):
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(raw_dir.glob("*.parquet"))
    if len(existing) >= num_shards:
        log(f"下载阶段跳过：已有 {len(existing)} 个分片")
        return sorted(existing)[:num_shards]

    includes = [f"{SUBDIR}/{i:05d}.parquet" for i in range(num_shards)]
    log(f"从 ModelScope 下载 {num_shards} 个分片（revision={revision[:8]}）")
    cmd = [
        "modelscope", "download",
        "--dataset", DATASET,
        "--revision", revision,
        "--local_dir", str(raw_dir.parent / "_ms"),
        "--include", *includes,
    ]
    log(" ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"modelscope download 失败，退出码 {r.returncode}")

    # modelscope 会下载到 <local_dir>/<SUBDIR>/xxx.parquet，整理成平铺结构
    src = raw_dir.parent / "_ms" / SUBDIR
    for p in sorted(src.glob("*.parquet")):
        dst = raw_dir / p.name
        if not dst.exists():
            p.rename(dst)
    files = sorted(raw_dir.glob("*.parquet"))
    log(f"下载完成：{len(files)} 个分片，{sum(f.stat().st_size for f in files)/1e9:.2f} GB")
    return files


def stage_tokenizer(files, tok_path: Path, sample_docs: int):
    if tok_path.exists():
        log(f"分词器阶段跳过：{tok_path} 已存在")
        return
    log(f"训练 BPE 分词器，词表 {VOCAB_SIZE}，样本 {sample_docs} 篇")
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    def texts():
        n = 0
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
                for t in batch.column(0).to_pylist():
                    yield t
                    n += 1
                    if n >= sample_docs:
                        return

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts(), trainer)
    tok.save(str(tok_path))
    log(f"分词器已保存，词表 {tok.get_vocab_size()}")


def stage_tokenize(files, tok_path: Path, bin_dir: Path, val_ratio: int = 200):
    train_bin, val_bin = bin_dir / "train.bin", bin_dir / "val.bin"
    if train_bin.exists() and val_bin.exists():
        log(f"tokenize 阶段跳过：{train_bin} / {val_bin} 已存在")
        return

    log("开始 tokenize")
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    bin_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tok_path))
    out = {"train": open(train_bin, "wb"), "val": open(val_bin, "wb")}
    cnt = {"train": 0, "val": 0}
    n = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=5000, columns=["text"]):
            for e in tok.encode_batch(b.column(0).to_pylist()):
                ids = e.ids + [0]              # 0 = <|endoftext|> 文档分隔
                k = "val" if n % val_ratio == 0 else "train"
                np.array(ids, dtype=np.uint16).tofile(out[k])
                cnt[k] += len(ids)
                n += 1
        log(f"  {f.name}: 累计 {n} 篇, train={cnt['train']/1e6:.0f}M tok")
    for v in out.values():
        v.close()
    log(f"tokenize 完成: {n} 篇, {cnt}")

    # meta.pkl 缺失会让 train.py 静默用 50304 词表
    import pickle
    with open(bin_dir / "meta.pkl", "wb") as fh:
        pickle.dump({"vocab_size": VOCAB_SIZE}, fh)
    log("meta.pkl 已写入")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="可写挂载下的输出目录")
    ap.add_argument("--num-shards", type=int, default=42, help="下载多少个分片（共 42 个）")
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--tokenizer-sample", type=int, default=50000,
                    help="训练分词器用的文档数。5 万篇约 6700 万字符，足够训 32K BPE；\n                          >=20 万篇实测内存超 14GB 且未跑完，需大内存实例")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = out / "raw"
    bin_dir = out / SUBDIR.lower()
    tok_path = out / "tokenizer.json"

    t0 = time.time()
    files = stage_download(raw_dir, args.num_shards, args.revision)
    stage_tokenizer(files, tok_path, args.tokenizer_sample)
    stage_tokenize(files, tok_path, bin_dir)

    # 溯源清单
    manifest = {
        "dataset": DATASET,
        "revision": args.revision,
        "subdir": SUBDIR,
        "num_shards": len(files),
        "shards": [f.name for f in files],
        "raw_bytes": sum(f.stat().st_size for f in files),
        "vocab_size": VOCAB_SIZE,
        "files": {
            "tokenizer": str(tok_path),
            "train_bin": str(bin_dir / "train.bin"),
            "val_bin": str(bin_dir / "val.bin"),
        },
        "sizes": {
            "train_bin": (bin_dir / "train.bin").stat().st_size if (bin_dir / "train.bin").exists() else 0,
            "val_bin": (bin_dir / "val.bin").stat().st_size if (bin_dir / "val.bin").exists() else 0,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    log("=" * 60)
    log(f"完成，用时 {manifest['elapsed_sec']}s")
    log(f"数据目录: {bin_dir}")
    log(f"溯源清单: {out / 'manifest.json'}")
    log("")
    log("下一步：把这个目录注册成 PAI 通用数据集（训练任务里挂到 /mnt/data，权限选读写），")
    log(f"挂载后 DATA_ROOT 指向其父目录，dataset 参数为 '{SUBDIR.lower()}'")


if __name__ == "__main__":
    main()
