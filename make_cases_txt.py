"""Write the two-case report as plain text, straight from results/two_cases.json.

Both blocks come from the same JSON, so the table and the console output can never
drift apart (that is what happened before: the table was left over from an older run).

    python make_cases_txt.py
    python make_cases_txt.py --report results/two_cases.json --out results/distilbert_two_cases.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def verdict_of(row):
    n, total = row["n_scam"], len(row["probs"])
    return "SCAM" if n * 2 >= total else "BENIGN", ("consistent" if n in (0, total) else "split vote, the model is hesitating")


def table(rows, labels, width=52):
    a, b = rows
    out = []
    out.append(f"{'#':>2}  {'P(scam)':>7}  {'verdict':<8}   {'P(scam)':>7}  {'verdict':<8}")
    note = {}
    for i, (pa, pb) in enumerate(zip(a["probs"], b["probs"])):
        va = "SCAM" if pa >= a["threshold"] else "BENIGN"
        vb = "SCAM" if pb >= b["threshold"] else "BENIGN"
        line = f"{i+1:>2}  {pa:>7.3f}  {va:<8}   {pb:>7.3f}  {vb:<8}"
        if vb == "BENIGN":
            note[i] = line
            line += " * one draw flipped"
        out.append(line)

    out.append("")
    sa, taga = verdict_of(a)
    sb, tagb = verdict_of(b)
    out.append(f"{'scam votes':<13}{a['n_scam']}/{len(a['probs']):<12}   {b['n_scam']}/{len(b['probs'])}")
    out.append(f"{'mean P(scam)':<13}{a['mean_prob']:<15.3f}{b['mean_prob']:.3f}")
    mult = b["spread"] / a["spread"] if a["spread"] else 0
    out.append(f"{'spread':<13}{a['spread']:<15.3f}{b['spread']:.3f}"
               + (f"          ({mult:.0f}x wider)" if mult >= 1.5 else ""))
    out.append(f"{'verdict':<13}{sa} ({taga})".ljust(width) + f"   {sb} ({tagb})")
    return "\n".join(out)


def console_block(row, name):
    probs, thr = row["probs"], row["threshold"]
    v, tag = verdict_of(row)
    trials = "  ".join(f"{i+1}. {p:.3f}{'●' if p >= thr else '○'}" for i, p in enumerate(probs))
    short = row["text"] if len(row["text"]) <= 72 else row["text"][:69].rstrip() + "..."
    return (
        f"=== {name} ===  {short}\n"
        f" {trials}\n"
        f"scam votes {row['n_scam']}/{len(probs)}   mean P(scam)={row['mean_prob']:.3f}   "
        f"spread={row['spread']:.3f}   >> {v} ({tag})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ROOT / "DistilBERT" / "results" / "two_cases.json"))
    ap.add_argument("--out", default=str(ROOT / "DistilBERT" / "results" / "distilbert_two_cases.txt"))
    ap.add_argument("--labels", nargs=2, default=["A. clean", "B. keyword-obfuscated"])
    a = ap.parse_args()

    rows = json.loads(Path(a.report).read_text(encoding="utf-8"))
    if len(rows) != 2:
        raise SystemExit(f"[x] expected 2 rows, got {len(rows)}")

    t1, t2 = rows[0]["text"], rows[1]["text"]
    cut = 0
    while cut < min(len(t1), len(t2)) and t1[cut] == t2[cut]:
        cut += 1
    cut = max(0, cut - 12)
    s1 = ("..." if cut else "") + t1[cut:cut + 40].replace("\n", " ")
    s2 = ("..." if cut else "") + t2[cut:cut + 40].replace("\n", " ")

    body = "\n\n".join([
        f"{a.labels[0]:<34}{a.labels[1]}\n{s1:<34}{s2}",
        table(rows, a.labels),
        console_block(rows[0], "text 1"),
        console_block(rows[1], "text 2"),
        "● = P(scam) >= 0.5 (scam),  ○ = below threshold (benign)\n"
        "Both blocks read results/two_cases.json, so they always agree.",
    ])
    Path(a.out).write_text(body + "\n", encoding="utf-8")
    print(f"[ok] {a.out}")


if __name__ == "__main__":
    main()
