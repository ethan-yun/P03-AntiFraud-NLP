"""把 distilbert 的必需文件直接下载到本地目录，绕开 HF 的缓存/软链接机制。

    python get_hf_model.py                     # 下载到 ./DistilBERT/base_model/distilbert-base-uncased
    python get_hf_model.py --name bert-base-uncased --out local_model/bert-base-uncased

下载完把 --model-name 指向这个本地目录即可：
    python train.py --model distilbert --model-name DistilBERT/base_model/distilbert-base-uncased ...
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIRROR = os.environ.get("HF_MIRROR", "https://hf-mirror.com")
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "model.safetensors",
]
OPTIONAL = {"special_tokens_map.json", "vocab.txt"}


def fetch(name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for fn in FILES:
        url = f"{MIRROR}/{name}/resolve/main/{fn}"
        dest = out / fn
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {fn} ({dest.stat().st_size/1e6:.1f} MB)")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r[..] {fn} {done/1e6:6.1f}/{total/1e6:.1f} MB", end="", flush=True)
        except urllib.error.HTTPError as e:
            if fn in OPTIONAL:
                print(f"\n[skip] {fn} 该仓库没有这个文件（{e.code}）")
                continue
            raise
        print(f"\n[ok] {fn} ({dest.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="distilbert-base-uncased")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "DistilBERT" / "base_model" / a.name
    print(f"[..] 从 {MIRROR} 下载 {a.name} -> {out}")
    try:
        fetch(a.name, out)
    except Exception as e:  # noqa: BLE001
        print(f"\n[x] 下载失败: {e}")
        sys.exit(1)
    print(f"[ok] 完成：{out}")


if __name__ == "__main__":
    main()
