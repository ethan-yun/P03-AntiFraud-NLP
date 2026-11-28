"""Score a screenshot (OCR) or plain text as scam / benign with the trained P03 model.

    # plain text
    python predict_image.py --text "Your WhatsApp account is at risk. verify your password now"

    # image (needs OCR)
    python predict_image.py --images shot1.jpg shot2.png --trials 10

    # text only, no OCR (manual fallback when the image is unreadable)
    python predict_image.py --images a.png --ocr none

Behaviour
--------
Inference is deterministic: same model, same text, same answer every time.
So "10 trials" here means **MC-Dropout**: dropout stays on at inference and we sample 10 times,
which shows how confident the call really is: 10/10 scam = stable, 6-4 = it is wavering.
Pass --deterministic for plain single-pass inference (all 10 passes identical).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.data_utils import encode, tokenize  # noqa: E402
from TextCNN.model import TextCNN  # noqa: E402

LABEL_NAME = {1: "SCAM", 0: "BENIGN"}

# these OCR lines are phone-UI chrome, not message content
NOISE_PATTERNS = [
    re.compile(r"^\s*信息\s*[·•]\s*短信\s*$"),
    re.compile(r"^\s*今天\s*\d{1,2}:\d{2}\s*$"),
    re.compile(r"^\s*\d{1,3}\s*$"),
]


def clean_ocr_text(raw: str) -> str:
    """Strip screenshot UI noise and collapse the OCR output into one line."""
    kept = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or any(p.match(line) for p in NOISE_PATTERNS):
            continue
        kept.append(line)
    text = " ".join(kept)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", text).strip()


def ocr_image(path: Path, lang: str = "eng") -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise SystemExit(
            "[x] OCR dependencies are missing.\n"
            "    pip install pytesseract pillow\n"
            "    You also need the tesseract binary: on Windows install\n"
            "    https://github.com/UB-Mannheim/tesseract/wiki and add it to PATH.\n"
            f"    (original error: {e})"
        )
    img = Image.open(path)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    # upscale a little: small screenshot text is read much more reliably
    w, h = img.size
    if max(w, h) < 1600:
        img = img.resize((int(w * 1.8), int(h * 1.8)), Image.LANCZOS)
    return clean_ocr_text(pytesseract.image_to_string(img, lang=lang))


def load_model(ckpt_path: Path, device: str = "cpu"):
    """Return (model, kind, max_len, tokenizer, vocab). TextCNN uses vocab, BERT uses tokenizer."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    kind = ckpt.get("model", "textcnn")
    vocab, tok = None, None
    if kind == "textcnn":
        vocab = ckpt["vocab"]
        model = TextCNN(len(vocab))
        model.load_state_dict(ckpt["state_dict"])
    else:
        from transformers import AutoTokenizer

        from DistilBERT.model import BertClassifier

        name = ckpt.get("model_name", "distilbert-base-uncased")
        # the checkpoint may store a project-relative path (local_model/...); resolve it
        # against this script's folder, then against DistilBERT/base_model/, then the hub id.
        if not os.path.isdir(name):
            candidates = [ROOT / name,
                          ROOT / "DistilBERT" / "base_model" / Path(name).name,
                          ROOT / "DistilBERT" / "base_model" / "distilbert-base-uncased"]
            found = next((c for c in candidates if c.is_dir()), None)
            if found:
                name = str(found)
            else:
                fallback = "distilbert-base-uncased"
                print(f"[warn] {name} not found next to this script; "
                      f"falling back to {fallback} (needs internet / HF cache)")
                name = fallback
        model = BertClassifier(name)
        model.load_state_dict(ckpt["state_dict"])
        tok = AutoTokenizer.from_pretrained(name)
    model.to(device).eval()
    return model, kind, ckpt.get("max_len", 64), tok, vocab


def _enable_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


@torch.no_grad()
def score_once(model, kind, text, max_len, tok, vocab, device="cpu"):
    if kind == "textcnn":
        ids = torch.tensor([encode(text, vocab, max_len)], dtype=torch.long, device=device)
        logit = model(ids).squeeze()
    else:
        enc = tok(text, truncation=True, max_length=max_len, padding="max_length",
                  return_tensors="pt")
        logit = model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).squeeze()
    return torch.sigmoid(logit).item()


def find_flip(model, kind, text, max_len, tok, vocab, scans=200, intensity="high",
              device="cpu", seed=0):
    """Search full-text obfuscations for one that really flips the model to BENIGN (a real adversarial search).

    Returns (variant, P, hits, scans). Each round picks 2-4 of the four edit families from the paper,
    but applies them to every word instead of only the five high-risk keywords.
    """
    from attack.rules import Obfuscator

    words = sorted({w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)})
    hits, best = 0, (text, 1.0)
    seen = {text}
    for i in range(scans):
        rng = random.Random(seed + i)
        types = rng.sample(["homophone", "symbol", "typo", "leet"], rng.choice([2, 3, 4]))
        ob = Obfuscator(words, intensity=intensity, attack_types=types, seed=seed + i)
        adv, _ = ob.transform(text)
        if adv in seen:
            continue
        seen.add(adv)
        p = score_once(model, kind, adv, max_len, tok, vocab, device)
        hits += p < 0.5
        if p < best[1]:
            best = (adv, p)
    return best[0], best[1], hits, len(seen)


def run_trials(model, kind, text, max_len, tok, vocab, trials=10, deterministic=False, device="cpu"):
    probs = []
    model.eval()
    if deterministic:
        probs = [score_once(model, kind, text, max_len, tok, vocab, device)] * trials
    else:
        _enable_dropout(model)   # switch only dropout on; BatchNorm etc. stay in eval
        for _ in range(trials):
            probs.append(score_once(model, kind, text, max_len, tok, vocab, device))
        model.eval()
    return probs


def report(name, text, probs, threshold):
    votes = [p >= threshold for p in probs]
    n_scam = sum(votes)
    mean = sum(probs) / len(probs)
    spread = max(probs) - min(probs)
    verdict = "SCAM" if n_scam * 2 >= len(probs) else "BENIGN"
    tag = "consistent" if n_scam in (0, len(probs)) else "split vote, the model is hesitating"
    short = text if len(text) <= 72 else text[:69].rstrip() + "..."
    trials = "  ".join(f"{i+1}. {p:.3f}{'●' if p >= threshold else '○'}" for i, p in enumerate(probs))
    lines = [
        f"=== {name} ===  {short}",
        f" {trials}",
        f"scam votes {n_scam}/{len(probs)}   mean P(scam)={mean:.3f}   spread={spread:.3f}   "
        f">> {verdict} ({tag})",
    ]
    print("\n".join(lines))
    return {
        "name": name, "text": text, "trials": len(probs), "threshold": threshold,
        "probs": probs, "n_scam": n_scam, "mean_prob": mean,
        "spread": spread, "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser(description="Score a screenshot or text as scam / benign")
    ap.add_argument("--ckpt", default="TextCNN/TextCNN/ckpt/textcnn_clean.pt")
    ap.add_argument("--images", nargs="*", default=[], help="image paths (jpg/png)")
    ap.add_argument("--text", nargs="*", default=[], help="pass the text directly, skip OCR")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--ocr", default="auto", choices=["auto", "none"],
                    help="none = only read --text, ignore images")
    ap.add_argument("--lang", default="eng", help="tesseract language pack")
    ap.add_argument("--deterministic", action="store_true", help="turn MC-Dropout off; the 10 trials become identical")
    ap.add_argument("--obfuscate", default="none", choices=["none", "keywords", "all"],
                    help="obfuscate before scoring: keywords = high-risk words only; all = every word of >=4 letters")
    ap.add_argument("--intensity", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--seed", type=int, default=0, help="obfuscation seed (a different seed gives a different rewrite)")
    ap.add_argument("--both", action="store_true", help="score the original and the obfuscated version side by side")
    ap.add_argument("--find-flip", type=int, default=0, metavar="N",
                    help="search N full-text variants, keep the most benign-looking one, then run the 10 trials")
    ap.add_argument("--out", default="results/predict_report.json")
    ap.add_argument("--torch-seed", type=int, default=None,
                    help="fix the dropout randomness so the 10 trials are reproducible")
    args = ap.parse_args()

    if args.torch_seed is not None:
        torch.manual_seed(args.torch_seed)

    ckpt_path = ROOT / args.ckpt
    if not ckpt_path.exists():
        raise SystemExit(f"[x] model not found: {ckpt_path} -- run train.py or run_pipeline.py first")

    model, kind, max_len, tok, vocab = load_model(ckpt_path)

    items = []
    for i, t in enumerate(args.text):
        items.append((f"text {i+1}", t))
    if args.images and args.ocr != "none":
        for p in args.images:
            path = Path(p)
            if not path.is_absolute():
                path = (Path.cwd() / path) if (Path.cwd() / path).exists() else (ROOT / path)
            if not path.exists():
                raise SystemExit(f"[x] image not found: {path}")
            print(f"[ocr] {path.name} …", flush=True)
            items.append((path.name, ocr_image(path, args.lang)))

    if not items:
        raise SystemExit("[x] neither --images nor --text given. See the module docstring for usage.")

    if args.obfuscate != "none":
        from attack.rules import Obfuscator
        from config import EXTENDED_WORDS, HIGH_RISK_WORDS

        attacked = []
        for name, text in items:
            if args.obfuscate == "all":
                words = sorted({w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)})
            else:
                words = sorted(set(HIGH_RISK_WORDS + EXTENDED_WORDS))
            ob = Obfuscator(words, intensity=args.intensity, seed=args.seed)
            adv, edits = ob.transform(text)
            print(f"[obf] {name}: {len(edits)} edits, seed={args.seed} -> {adv[:120]}...")
            if args.both:
                attacked.append((name, text))
            attacked.append((f"{name} (obfuscated)", adv))
        items = attacked

    if args.find_flip:
        flipped = []
        for name, text in items:
            adv, p, hits, n = find_flip(model, kind, text, max_len, tok, vocab,
                                        scans=args.find_flip, intensity=args.intensity,
                                        seed=args.seed)
            print(f"[flip] {name}: scanned {n} variants, {hits} scored BENIGN; best P={p:.4f}")
            print(f"       variant: {adv}")
            if args.both:
                flipped.append((name, text))
            flipped.append((f"{name} (strongest variant)", adv))
        items = flipped

    reports = []
    for name, text in items:
        probs = run_trials(model, kind, text, max_len, tok, vocab,
                           trials=args.trials, deterministic=args.deterministic)
        reports.append(report(name, text, probs, args.threshold))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ok] details written to {out}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
