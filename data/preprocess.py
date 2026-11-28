"""数据清洗 + 分层划分 -> data/train.jsonl / val.jsonl / test_clean.jsonl

    python data/preprocess.py --input data/sample_sms.csv
    python data/preprocess.py --input data/SMSSpamCollection.csv --text-col message --label-col label
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, LABEL_MAP, SEED  # noqa: E402

CTRL_RE = re.compile(r"[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e]")
WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = CTRL_RE.sub(" ", text)          # 去掉零宽字符/控制符
    text = WS_RE.sub(" ", text).strip()
    return text


def to_label(raw) -> int | None:
    key = str(raw).strip().lower()
    return LABEL_MAP.get(key)


def load_rows(path: Path, text_col: str | None, label_col: str | None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        tcol = text_col or next((c for c in ("text", "message", "content", "sms") if c in fields), fields[0])
        lcol = label_col or next((c for c in ("label", "class", "target", "category") if c in fields), fields[1])
        rows = []
        for i, r in enumerate(reader):
            label = to_label(r.get(lcol, ""))
            text = normalize(r.get(tcol, ""))
            if label is None or len(text) < 5:
                continue
            rows.append({"id": f"{path.stem}-{i}", "text": text, "label": label})
    return rows


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        key = r["text"].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def stratified_split(rows, ratios=(0.70, 0.15, 0.15), seed=SEED):
    rng = random.Random(seed)
    by_label: dict[int, list] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    splits = {"train": [], "val": [], "test_clean": []}
    for label, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        splits["train"] += items[:n_train]
        splits["val"] += items[n_train:n_train + n_val]
        splits["test_clean"] += items[n_train + n_val:]
    for k in splits:
        rng.shuffle(splits[k])
    return splits


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    args = ap.parse_args()

    rows = dedupe(load_rows(Path(args.input), args.text_col, args.label_col))
    if not rows:
        raise SystemExit("[error] 没有解析出任何样本，请检查 --text-col / --label-col")

    splits = stratified_split(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", rs)

    total = len(rows)
    fraud = sum(r["label"] for r in rows)
    print(f"[ok] 去重后 {total} 条 | fraud={fraud} ({fraud/total:.1%}) benign={total-fraud}")
    for name, rs in splits.items():
        f = sum(r["label"] for r in rs)
        print(f"     {name:<11} {len(rs):>5} 条 (fraud={f}, benign={len(rs)-f})")
    print(f"[ok] 写入 {out_dir}")


if __name__ == "__main__":
    main()
