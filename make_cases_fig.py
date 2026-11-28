"""Render the two DistilBERT result blocks side by side (for slides).

Reads results/two_cases.json (written by predict_image.py --out) and draws the
same layout as the screenshot: one panel per case, monospace, dots for verdicts.

    python make_cases_fig.py
    python make_cases_fig.py --out results/cases_fig.png --title "DistilBERT, 10 trials each"
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(RESULTS / ".mplcache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#f7f6f2"
INK = "#1c1a18"
MUTED = "#6b625a"
ACCENT = "#c1440e"
MONO = "DejaVu Sans Mono"


def wrap(text: str, width: int):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def panel(fig, x, y_top, width, title, row, max_w=46):
    fig.text(x, y_top, title, fontsize=15, color=ACCENT, family=MONO, weight="bold", va="top")
    y = y_top - 0.075
    for line in wrap(row["text"], max_w):
        fig.text(x, y, line, fontsize=13, color=INK, family=MONO, va="top")
        y -= 0.042

    y -= 0.020
    probs = row["probs"]
    per_line = 4
    for i in range(0, len(probs), per_line):
        chunk = probs[i:i + per_line]
        pieces = []
        for j, p in enumerate(chunk):
            idx = i + j + 1
            pieces.append(f"{idx:2d}. {p:.3f} {'●' if p >= row['threshold'] else '○'}")
        fig.text(x, y, "   ".join(pieces), fontsize=13, color=INK, family=MONO, va="top")
        y -= 0.042

    y -= 0.022
    stats = [
        f"scam votes {row['n_scam']}/{len(probs)}    mean P(scam)={row['mean_prob']:.3f}",
        f"spread {row['spread']:.3f}    >> {row['verdict']}",
    ]
    for line in stats:
        fig.text(x, y, line, fontsize=13, color=MUTED, family=MONO, va="top")
        y -= 0.042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ROOT / "DistilBERT" / "results" / "two_cases.json"))
    ap.add_argument("--out", default=str(RESULTS / "cases_two_panel.png"))
    ap.add_argument("--title", default=None)
    ap.add_argument("--labels", nargs=2, default=["=== text 1 ===  clean",
                                                  "=== text 2 ===  keyword-obfuscated"])
    a = ap.parse_args()

    rows = json.loads(Path(a.report).read_text(encoding="utf-8"))
    if len(rows) != 2:
        raise SystemExit(f"[x] expected 2 rows in {a.report}, got {len(rows)}")

    fig = plt.figure(figsize=(13.33, 4.9), dpi=200)
    fig.patch.set_facecolor(BG)
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.10, 0.92], color="#ded8cd", lw=1.2))

    if a.title:
        fig.text(0.055, 0.955, a.title, fontsize=18, color=INK, family=MONO,
                 weight="bold", va="top")
        top = 0.87
    else:
        top = 0.93

    panel(fig, 0.055, top, 0.42, a.labels[0], rows[0])
    panel(fig, 0.535, top, 0.42, a.labels[1], rows[1])

    out = Path(a.out)
    fig.savefig(out, facecolor=BG, dpi=200, bbox_inches="tight", pad_inches=0.35)
    fig.savefig(out.with_suffix(".pdf"), facecolor=BG, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
