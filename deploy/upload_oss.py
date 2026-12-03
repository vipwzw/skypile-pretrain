"""把 tokenized 数据上传到 OSS，供 PAI 数据集挂载使用。

为什么不用 ossutil
------------------
ossutil 需要另外安装；这台机器已经装了 oss2（阿里云 OSS Python SDK）。
用 oss2 的 resumable_upload，中断后能续传，2.4GB 文件分片上传也更稳。

凭证
----
从环境变量读取，**不写进脚本、不落盘、不提交到 git**：

    export OSS_AK_ID=...
    export OSS_AK_SECRET=...
    export OSS_ENDPOINT=https://oss-cn-hangzhou.aliyuncs.com
    export OSS_BUCKET=...

建议用 RAM 子账号，只给这个 bucket 的 PutObject/GetObject/ListObjects 权限，
不要用主账号 AccessKey。

用法
----
    # 先看会传什么
    python deploy/upload_oss.py --src /mnt/workspace/pretrain/data --prefix bigmodel/data --dry-run

    # 真传
    python deploy/upload_oss.py --src /mnt/workspace/pretrain/data --prefix bigmodel/data

    # 只校验已上传内容
    python deploy/upload_oss.py --src /mnt/workspace/pretrain/data --prefix bigmodel/data --verify-only

上传后的 OSS 布局（prefix=bigmodel/data）：

    oss://<bucket>/bigmodel/data/skypile/train.bin
    oss://<bucket>/bigmodel/data/skypile/val.bin
    oss://<bucket>/bigmodel/data/skypile/meta.pkl

在 PAI 数据集里选 `bigmodel/data` 这一级，挂载到 /mnt/data，
训练时 DATA_ROOT=/mnt/data，代码就能找到 /mnt/data/skypile/train.bin。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

# 要上传的内容：(本地路径, OSS 相对 key)
FILES = [
    ("skypile/train.bin", "skypile/train.bin"),
    ("skypile/val.bin", "skypile/val.bin"),
    ("skypile/meta.pkl", "skypile/meta.pkl"),
]


def human(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


class Progress:
    """oss2 的分片上传进度回调。"""

    def __init__(self, total: int, label: str):
        self.total = total
        self.label = label
        self.t0 = time.time()
        self.last = 0.0

    def __call__(self, consumed, total):
        now = time.time()
        if now - self.last < 2:      # 每 2 秒刷一次，避免刷屏
            return
        self.last = now
        pct = consumed / total * 100 if total else 0
        speed = consumed / (now - self.t0) if now > self.t0 else 0
        print(f"  {self.label}: {pct:5.1f}%  {human(consumed)}/{human(total)}  "
              f"{human(speed)}/s", flush=True)


def local_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bucket():
    ak = os.environ.get("OSS_AK_ID")
    sk = os.environ.get("OSS_AK_SECRET")
    endpoint = os.environ.get("OSS_ENDPOINT")
    bucket_name = os.environ.get("OSS_BUCKET")
    missing = [k for k, v in [
        ("OSS_AK_ID", ak), ("OSS_AK_SECRET", sk),
        ("OSS_ENDPOINT", endpoint), ("OSS_BUCKET", bucket_name),
    ] if not v]
    if missing:
        print("缺少环境变量：" + ", ".join(missing), file=sys.stderr)
        print("\n设置方式：")
        print("  export OSS_AK_ID=...        # RAM 子账号的 AccessKey ID")
        print("  export OSS_AK_SECRET=...    # AccessKey Secret")
        print("  export OSS_ENDPOINT=https://oss-cn-hangzhou.aliyuncs.com")
        print("  export OSS_BUCKET=...")
        sys.exit(1)

    import oss2
    auth = oss2.Auth(ak, sk)
    return oss2.Bucket(auth, endpoint, bucket_name), bucket_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/workspace/pretrain/data",
                    help="本地数据根目录（其下有 skypile/）")
    ap.add_argument("--prefix", default="bigmodel/data",
                    help="OSS key 前缀，数据集要指向这一级")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="分片上传并发数")
    ap.add_argument("--checkpoint-dir", default="/tmp/oss2-upload",
                    help="断点续传的 checkpoint 目录")
    args = ap.parse_args()

    src_root = Path(args.src)
    plan = []
    for local_rel, oss_rel in FILES:
        local = src_root / local_rel
        if local.exists():
            plan.append((local, f"{args.prefix}/{oss_rel}".lstrip("/"), local.stat().st_size))
        else:
            print(f"! 缺失: {local}", file=sys.stderr)

    if not plan:
        print("没有可上传的文件", file=sys.stderr)
        sys.exit(1)

    total = sum(s for _, _, s in plan)
    print(f"数据源: {src_root}")
    print(f"OSS 前缀: {args.prefix}/")
    print(f"共 {len(plan)} 个文件，{human(total)}")
    print()
    for _, key, size in plan:
        print(f"  {human(size):>9}  ->  oss://<bucket>/{key}")
    print()

    if args.dry_run:
        print("--dry-run，未实际上传")
        return

    bucket, bucket_name = build_bucket()

    if args.verify_only:
        print("校验模式：比对 OSS 与本地大小")
    else:
        try:
            import oss2
        except ImportError:
            print("需要 oss2: pip install oss2", file=sys.stderr)
            sys.exit(1)

        Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        import oss2

        for local, key, size in plan:
            print(f"上传 {local.name} ({human(size)}) -> {key}", flush=True)
            store = oss2.ResumableStore(root=args.checkpoint_dir)
            t0 = time.time()
            oss2.resumable_upload(
                bucket, key, str(local),
                store=store,
                multipart_threshold=100 * 1024 * 1024,
                part_size=10 * 1024 * 1024,
                num_threads=args.threads,
                progress_callback=Progress(size, local.name),
            )
            dt = time.time() - t0
            print(f"  完成，{dt:.1f}s，{human(size / dt if dt else 0)}/s", flush=True)

    # ---- 校验 ----
    print("\n校验：")
    ok = True
    for local, key, size in plan:
        try:
            meta = bucket.head_object(key)
            remote_size = meta.content_length
            match = remote_size == size
            mark = "OK " if match else "MISMATCH"
            print(f"  [{mark}] {key}  本地 {human(size)} / 远程 {human(remote_size)}")
            if not match:
                ok = False
        except Exception as e:
            print(f"  [FAIL] {key}  {type(e).__name__}: {e}")
            ok = False

    print()
    if ok:
        print("全部校验通过。")
        print()
        print("下一步：在 PAI 控制台创建数据集")
        print(f"  存储类型   : 对象存储（OSS）")
        print(f"  OSS 路径   : <bucket>/{args.prefix}/")
        print(f"  导入格式   : 文件夹")
        print(f"  数据类型   : 通用")
        print(f"  默认挂载   : /mnt/data")
        print(f"  训练时     : DATA_ROOT=/mnt/data，dataset=skypile")
    else:
        print("校验未通过，请检查上面的项。")
        sys.exit(1)


if __name__ == "__main__":
    main()
