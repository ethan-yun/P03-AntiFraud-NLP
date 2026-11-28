"""把 clean 数据集转成对抗数据集（生成 test_adv / train_adv）。

    python attack/build_adv.py --input data/test_clean.jsonl --output data/test_adv.jsonl --intensity high
    python attack/build_adv.py --input data/train.jsonl --output data/train_adv.jsonl --intensity medium --keep-clean
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attack.rules import ATTACK_TYPES, attack_corpus  # noqa: E402
from config import HIGH_RISK_WORDS, KEYWORD_SETS  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--intensity", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--attack-types", default=",".join(ATTACK_TYPES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copies", type=int, default=1, help="每条样本生成几个不同的对抗版本")
    ap.add_argument("--keep-clean", action="store_true", help="同时保留原始 clean 样本（对抗训练用）")
    ap.add_argument("--keywords", default="high", choices=sorted(KEYWORD_SETS),
                    help="high=proposal 的 5 个词；extended=扩展诈骗词表（UCI 数据建议用这个）")
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    words = KEYWORD_SETS[args.keywords]
    types = tuple(t.strip() for t in args.attack_types.split(",") if t.strip())
    out = []
    per_copy = []
    for copy_idx in range(args.copies):
        adv_rows = attack_corpus(
            [r["text"] for r in rows],
            words,
            intensity=args.intensity,
            attack_types=types,
            seed=args.seed + copy_idx * 1000,
        )
        per_copy.append(sum(1 for a in adv_rows if a["changed"]))
        for r, a in zip(rows, adv_rows):
            out.append({
                "id": r.get("id", ""),
                "text": a["text"],
                "label": r["label"],
                "source_text": r["text"],
                "is_adversarial": True,
                "attack_intensity": args.intensity,
                "attack_types": list(types),
                "edits": a["edits"],
            })

    if args.keep_clean:
        for r in rows:
            out.append({**r, "source_text": r["text"], "is_adversarial": False, "edits": []})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_hit = sum(per_copy) / max(1, len(per_copy))
    fraud = [r for r in rows if r["label"] == 1]
    fraud_hit = sum(1 for r, a in zip(rows, adv_rows) if r["label"] == 1 and a["edits"])
    print(f"[ok] {len(rows)} 条输入 -> {len(out)} 条输出（{args.copies} 个对抗版本，词表={args.keywords}）")
    print(f"[ok] 每个版本平均改写 {avg_hit:.0f}/{len(rows)} 条 = {avg_hit/max(1,len(rows)):.0%}")
    if fraud:
        print(f"[ok] 诈骗样本可攻击率 {fraud_hit}/{len(fraud)} = {fraud_hit/len(fraud):.1%} "
              f"（低于 50% 说明词表和数据集不匹配，换 --keywords extended）")


if __name__ == "__main__":
    main()
