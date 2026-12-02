"""把训练数据上传到 OSS，之后在 PAI 控制台注册成通用数据集。

代码走 Git（PAI 代码配置），不在这里上传。

用 oss2（已安装在训练机上），不依赖 ossutil。
AccessKey 从环境变量读取，**不写进脚本、不落盘**。

用法
----
    export OSS_AK_ID=...
    export OSS_AK_SECRET=...
    export OSS_ENDPOINT=https://oss-cn-hangzhou.aliyuncs.com
    export OSS_BUCKET=my-bucket

    # 只打印计划，不真传
    python deploy/prepare_oss.py --dry-run

    # 真传
    python deploy/prepare_oss.py --prefix bigmodel
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path("/mnt/workspace/pretrain")

# 要上传的东西：(本地路径, OSS 相对路径)
# 只传数据。代码走 Git，检查点由 DLC 写到可写输出数据集。
PLAN = [
    (ROOT / "data/bin/train.bin", "skypile/train.bin"),
    (ROOT / "data/bin/val.bin", "skypile/val.bin"),
    (ROOT / "data/skypile/meta.pkl", "skypile/meta.pkl"),
    (ROOT / "tokenizer.json", "tokenizer.json"),
]


def human(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="bigmodel", help="OSS 上的根前缀")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    missing = [(p, k) for p, k in PLAN if not p.exists()]
    total = sum(p.stat().st_size for p, _ in PLAN if p.exists())

    print(f"计划上传 {len(PLAN) - len(missing)} 个文件，共 {human(total)}")
    for p, key in PLAN:
        if p.exists():
            print(f"  {human(p.stat().st_size):>9}  {p}  ->  oss://<bucket>/{args.prefix}/{key}")
        else:
            print(f"  {'MISSING':>9}  {p}  (跳过)")

    if missing:
        print(f"\n! {len(missing)} 个文件缺失，请先确认路径")
    if args.dry_run:
        print("\n--dry-run，未实际上传")
        return

    ak = os.environ.get("OSS_AK_ID")
    sk = os.environ.get("OSS_AK_SECRET")
    endpoint = os.environ.get("OSS_ENDPOINT")
    bucket_name = os.environ.get("OSS_BUCKET")
    if not all([ak, sk, endpoint, bucket_name]):
        print("\n缺少 OSS 凭证。请设置：")
        print("  export OSS_AK_ID=...")
        print("  export OSS_AK_SECRET=...")
        print("  export OSS_ENDPOINT=https://oss-cn-hangzhou.aliyuncs.com")
        print("  export OSS_BUCKET=...")
        sys.exit(1)

    try:
        import oss2
    except ImportError:
        print("需要 oss2：pip install oss2")
        sys.exit(1)

    auth = oss2.Auth(ak, sk)
    bucket = oss2.Bucket(auth, endpoint, bucket_name)

    for p, key in PLAN:
        if not p.exists():
            continue
        oss_key = f"{args.prefix}/{key}"
        size = p.stat().st_size
        print(f"\n上传 {p.name} ({human(size)}) -> {oss_key}", flush=True)
        bucket.put_object_from_file(oss_key, str(p))
        print("  完成", flush=True)

    print("\n全部上传完成。")
    print(f"数据在 OSS 上的位置: oss://{bucket_name}/{args.prefix}/skypile/")
    print()
    print("下一步：在 PAI 控制台把它注册成通用数据集")
    print("  AI资产 > 数据集 > 创建 > 数据源选 OSS > 路径填上面的前缀")
    print("  记下数据集 ID（d-xxxxxxxx），提交任务时用 DATA_ID 传入")


if __name__ == "__main__":
    main()
