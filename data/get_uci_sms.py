"""下载公开的 SMS Spam Collection 数据集（5,574 条），转成项目用的 CSV。

    python data/get_uci_sms.py                 # 自动尝试多个镜像
    python data/get_uci_sms.py --out data/my.csv

成功后得到 `data/SMSSpamCollection.csv`（列：text,label；label ∈ {spam, ham}），
直接喂给 `data/preprocess.py --input data/SMSSpamCollection.csv` 即可。

如果三个镜像全部失败（通常是网络限制），就手动下载 Kaggle 的 spam.csv，
再用 --from-file 转换：
    python data/get_uci_sms.py --from-file spam.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = Path(__file__).resolve().parent

# (说明, URL, 类型)  类型: zip / tsv / kaggle_csv
SOURCES = [
    ("UCI 官方（新版站点）",
     "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", "zip"),
    ("GitHub 镜像 justmarkham/sms.tsv",
     "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv", "tsv"),
    ("GitHub 镜像 mohitgupta/spam.csv",
     "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv",
     "kaggle_csv"),
]


def _fetch(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (p03-research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_tsv(text: str):
    """标准 SMSSpamCollection：每行 label\\ttext。"""
    rows = []
    for line in text.splitlines():
        if "\t" not in line:
            continue
        label, msg = line.split("\t", 1)
        label = label.strip().lower()
        if label in ("ham", "spam") and msg.strip():
            rows.append((msg.strip(), label))
    return rows


def parse_kaggle_csv(text: str):
    """Kaggle spam.csv：列 v1(label), v2(text)，无表头标记也可能存在。"""
    rows = []
    reader = csv.reader(io.StringIO(text))
    for rec in reader:
        if len(rec) < 2:
            continue
        a, b = rec[0].strip(), rec[1].strip()
        if a.lower() in ("ham", "spam"):
            rows.append((b, a.lower()))
        elif b.lower() in ("ham", "spam"):
            rows.append((a, b.lower()))
    return rows


def parse_zip(raw: bytes):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        target = next((n for n in names if "SMSSpamCollection" in n), None) \
            or next((n for n in names if n.lower().endswith((".txt", ".tsv"))), None)
        if target is None:
            raise ValueError(f"zip 里没找到数据文件，内容：{names}")
        text = _decode(z.read(target))
    return parse_tsv(text)


def load_local(path: Path):
    text = _decode(path.read_bytes())
    rows = parse_tsv(text)
    if not rows:
        rows = parse_kaggle_csv(text)
    return rows


def save(rows, out: Path):
    seen, uniq = set(), []
    for msg, label in rows:
        key = (msg, label)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((msg, label))

    out.parent.mkdir(parents=True, exist_ok=True)
    # 用 utf-8-sig，Excel 打开中文不乱码
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        for msg, label in uniq:
            w.writerow([msg, label])

    n_spam = sum(1 for _, l in uniq if l == "spam")
    print(f"\n[ok] {len(uniq)} 条（去重后） -> {out}")
    print(f"     spam {n_spam} 条 / ham {len(uniq) - n_spam} 条"
          f"（诈骗占比 {n_spam / len(uniq):.1%}）")
    print(f"\n下一步： python data/preprocess.py --input {out.as_posix()}")
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA_DIR / "SMSSpamCollection.csv"))
    ap.add_argument("--from-file", default=None, help="本地已下载的 spam.csv / SMSSpamCollection")
    args = ap.parse_args()
    out = Path(args.out)

    if args.from_file:
        rows = load_local(Path(args.from_file))
        if not rows:
            sys.exit(f"[x] 没法从 {args.from_file} 解析出数据，检查文件格式")
        save(rows, out)
        return

    for name, url, kind in SOURCES:
        print(f"[..] 尝试 {name} ...", flush=True)
        try:
            raw = _fetch(url)
            if kind == "zip":
                rows = parse_zip(raw)
            elif kind == "tsv":
                rows = parse_tsv(_decode(raw))
            else:
                rows = parse_kaggle_csv(_decode(raw))
        except Exception as e:  # noqa: BLE001 - 网络来源不可控，逐个降级
            print(f"[--] 失败：{type(e).__name__}: {e}")
            continue
        if len(rows) < 1000:
            print(f"[--] 只解析到 {len(rows)} 条，不像完整数据集，跳过")
            continue
        print(f"[ok] 解析到 {len(rows)} 条")
        save(rows, out)
        return

    sys.exit("[x] 所有镜像都失败了。请在浏览器下载 Kaggle 'SMS Spam Collection Dataset' 的 spam.csv，"
             "上传后运行： python data/get_uci_sms.py --from-file spam.csv")


if __name__ == "__main__":
    main()
