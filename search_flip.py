"""Find a real example where character-level edits actually flip DistilBERT (a genuine search, no made-up numbers).

    python search_flip.py --ckpt DistilBERT/ckpt/distilbert_clean.pt --trials 300

Method: use this project's own attack/rules.py to generate many character-level variants, score them in bulk, and keep the lowest P(scam).
Whatever it finds is a real adversarial example (an ASR success), usable as a case study in the report.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from attack.rules import Obfuscator  # noqa: E402
from predict_image import load_model  # noqa: E402

BASE = ("Your WhatsApp account is at risk. verify your password now and "
        "transfer the 45 fee to keep it active. access")


def score_batch(model, kind, texts, max_len, tok, vocab):
    if kind == "textcnn":
        from models.data_utils import encode
        ids = torch.tensor([encode(t, vocab, max_len) for t in texts])
        with torch.no_grad():
            probs = torch.sigmoid(model(ids)).tolist()
    else:
        enc = tok([t for t in texts], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(enc["input_ids"], enc["attention_mask"])
        probs = torch.sigmoid(logits).tolist()
    return [p[0] if isinstance(p, list) else p for p in probs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="DistilBERT/ckpt/distilbert_clean.pt")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--text", default=BASE)
    a = ap.parse_args()

    model, kind, max_len, tok, vocab = load_model(a.ckpt)
    model.eval()
    print(f"[model] {Path(a.ckpt).name} ({kind}), baseline P(scam)="
          f"{score_batch(model, kind, [a.text], max_len, tok, vocab)[0]:.4f}")

    seen, found = set(), []
    for i in range(a.trials):
        rng = random.Random(i)
        intensity = rng.choice(["medium", "high", "high"])
        types = rng.sample(["homophone", "symbol", "typo", "leet"],
                           rng.choice([2, 3, 4]))
        ob = Obfuscator(["whatsapp", "transfer", "verify", "password", "bank",
                         "account", "fee", "active", "risk", "access"],
                        intensity=intensity, attack_types=types, seed=i)
        adv, _edits = ob.transform(a.text)
        if adv in seen or adv == a.text:
            continue
        seen.add(adv)
        found.append(adv)

    probs = score_batch(model, kind, found, max_len, tok, vocab)
    ranked = sorted(zip(probs, found), key=lambda x: x[0])

    flips = [r for r in ranked if r[0] < 0.5]
    print(f"[scan] generated {len(found)} variants, {len(flips)} scored BENIGN "
          f"(ASR={len(flips) / len(found):.1%})")
    for p, t in ranked[:5]:
        print(f"  P={p:.4f}  {t}")
    if flips:
        best_p, best_t = ranked[0]
        print("\n[best] lowest-probability sample:")
        print(f"  P(scam)={best_p:.4f}")
        print(f"  {best_t}")
        (ROOT / "results/flip_case.txt").write_text(
            f"P(scam)={best_p:.4f}\n{best_t}\n", encoding="utf-8")
        print("  -> results/flip_case.txt")


if __name__ == "__main__":
    main()
