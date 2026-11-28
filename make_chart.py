"""把 results/*.json 画成"clean test vs adversarial test"分组柱状图（对齐幻灯片风格）。

    python make_chart.py                                # 攻击：准确率 clean vs adv（high 强度）
    python make_chart.py --metric recall                # 攻击：诈骗召回率
    python make_chart.py --metric defense               # 防御：ASR 对抗训练前 vs 后
    python make_chart.py --metric defense --intensity medium

输出：results/chart_<metric>.png（200dpi）与同名 .pdf（矢量，插 PPT 用）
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
from matplotlib.patches import Patch

BG = "#f6f3ef"
INK = "#1c1a18"
MUTED = "#6b625a"
GRID = "#d9d2c8"
CLEAN = "#b9b2a7"
ADV = "#c1440e"

MODELS = [("textcnn", "TextCNN"), ("distilbert", "DistilBERT")]
LABELS = {
    "acc": ("ACCURACY (%)", "clean test", "adversarial test"),
    "recall": ("FRAUD RECALL (%)", "clean test", "adversarial test"),
    "f1": ("F1 SCORE", "clean test", "adversarial test"),
    "asr": ("ATTACK SUCCESS RATE (%)", "clean-trained", "adversarially trained"),
}


def load(model: str, intensity: str, train: str = "clean"):
    """返回 (clean 指标, 对抗测试指标, asr 字典)；文件不存在返回 None。"""
    p = RESULTS / f"{model}_{train}_{intensity}.json"
    if not p.exists():
        p = ROOT / ("TextCNN" if model == "textcnn" else "DistilBERT") / "results" / f"{model}_{train}_{intensity}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    clean = d.get("clean_metrics") or d["metrics"]
    return clean, d["metrics"], d.get("asr") or {}


def get(m, metric):
    if metric == "acc":
        return m["accuracy"] * 100
    if metric == "recall":
        return m["recall"] * 100
    return m["f1"] * 100


def _chrome(fig, ax, labels, values_a, values_b, metric, title, eyebrow, ymax, bare=False):
    xs = list(range(len(labels)))
    w = 0.30
    b1 = ax.bar([x - w / 2 - 0.015 for x in xs], values_a, w, color=CLEAN, zorder=3)
    b2 = ax.bar([x + w / 2 + 0.015 for x in xs], values_b, w, color=ADV, zorder=3)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.1f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=21, color=INK)

    step = 25 if metric != "f1" else 0.25
    ticks = [i * step for i in range(int(ymax / step) + 1)] if metric != "f1" else [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks)
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#3a342e")
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="y", length=0, labelsize=11, colors=MUTED)
    ax.tick_params(axis="x", length=0, labelsize=17, colors=INK, pad=12)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.62, len(labels) - 0.38)

    if bare:  # 只出图，不带标题栏（幻灯片自己有标题/图例）
        fig.subplots_adjust(left=0.055, right=0.98, top=0.95, bottom=0.14)
        return

    unit, lab_a, lab_b = LABELS[metric]
    fig.text(0.075, 0.872, unit, fontsize=10.5, color=MUTED, fontfamily="monospace", va="center")
    handles = [Patch(color=CLEAN, label=lab_a), Patch(color=ADV, label=lab_b)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.893),
               ncol=2, frameon=False, fontsize=12, handlelength=1.0, handleheight=1.0,
               columnspacing=2.2, labelcolor=MUTED)
    fig.add_artist(plt.Line2D([0.075, 0.94], [0.915, 0.915], color=GRID, lw=1.0))
    if eyebrow:
        fig.text(0.075, 0.985, eyebrow, fontsize=10.5, color=ADV,
                 fontfamily="monospace", va="top", weight="bold")
    if title:
        fig.text(0.075, 0.952, title, fontsize=20, color=INK, va="top", weight="bold")
    fig.subplots_adjust(left=0.075, right=0.94, top=0.79 if title else 0.85, bottom=0.16)


def _save(fig, out, rows):
    out = Path(out) if out else RESULTS / "chart.png"
    fig.savefig(out, facecolor=BG, dpi=200)
    fig.savefig(out.with_suffix(".pdf"), facecolor=BG)
    plt.close(fig)
    print(f"[ok] {out}  ({', '.join(f'{lab} {a:.1f}->{b:.1f}' for lab, a, b in rows)})")
    return out


def plot(metric="acc", intensity="high", train="clean", title=None, eyebrow=None, out=None, bare=False):
    """攻击曲线：同一个模型在 clean test 与 adversarial test 上的分数。"""
    rows, missing = [], []
    for key, label in MODELS:
        r = load(key, intensity, train)
        if r:
            rows.append((label, get(r[0], metric), get(r[1], metric)))
        else:
            missing.append(label)
    if not rows:
        raise SystemExit("[x] results/ 里没有对应 json，先跑 run_pipeline.py")

    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    _chrome(fig, ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
            metric, title, eyebrow, 100 if metric != "f1" else 1.05, bare=bare)
    out = out or RESULTS / f"chart_{metric}{'' if train == 'clean' else '_advmodel'}.png"
    res = _save(fig, out, rows)
    if missing:
        print(f"[warn] 还缺: {', '.join(missing)}（先跑 run_pipeline.py --model <name>）")
    return res


def plot_defense(intensity="high", title=None, eyebrow=None, out=None, bare=False, size=(11, 5.4), ymax_override=None):
    """防御效果：ASR 在对抗训练前后的对比（每个模型一对柱子）。"""
    rows, missing = [], []
    for key, label in MODELS:
        a, b = load(key, intensity, "clean"), load(key, intensity, "adv")
        if not (a and b):
            missing.append(label)
            continue
        rows.append((label, a[2].get("asr", 0.0) * 100, b[2].get("asr", 0.0) * 100))
    if not rows:
        raise SystemExit("[x] 还没有 *_adv_*.json，先跑对抗训练")

    fig, ax = plt.subplots(figsize=size, dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    top = max(max(r[1], r[2]) for r in rows)
    ymax = ymax_override or max(10.0, float(int(top * 1.45 / 10) * 10 + 10))
    _chrome(fig, ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
            "asr", title, eyebrow, ymax, bare=bare)
    res = _save(fig, out or RESULTS / "chart_defense.png", rows)
    if missing:
        print(f"[warn] 还缺对抗训练结果: {', '.join(missing)}")
    return res


def plot_sweep(train="clean", title=None, eyebrow=None, out=None):
    """强度扫描：横轴 low/medium/high，纵轴 ASR，两条线（每个模型一条）。"""
    import numpy as np

    levels = ["low", "medium", "high"]
    series = []
    for key, label in MODELS:
        vals = []
        for it in levels:
            r = load(key, it, train)
            vals.append(None if not r else r[2].get("asr", 0.0) * 100)
        if all(v is not None for v in vals):
            series.append((label, vals))
    if not series:
        raise SystemExit("[x] 还没有 *_clean_{low,medium,high}.json")

    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    colors = [ADV, "#3f3a35"]
    x = np.arange(len(levels))
    for (label, vals), c in zip(series, colors):
        ax.plot(x, vals, color=c, lw=2.6, marker="o", ms=9, zorder=4, label=label)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 12), textcoords="offset points",
                        ha="center", va="bottom", fontsize=15, color=c)

    top = max(max(v) for _, v in series)
    ymax = float(int(top * 1.45 / 10) * 10 + 10)
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, int(ymax) + 1, 10))
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#3a342e")
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="y", length=0, labelsize=11, colors=MUTED)
    ax.tick_params(axis="x", length=0, labelsize=15, colors=INK, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(["low", "medium", "high"])
    ax.set_xlim(-0.35, len(levels) - 0.65)

    fig.text(0.075, 0.872, "ATTACK SUCCESS RATE (%)", fontsize=10.5, color=MUTED,
             fontfamily="monospace", va="center")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=2.6, marker="o", ms=8, label=lab)
               for (lab, _), c in zip(series, colors)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.893),
               ncol=2, frameon=False, fontsize=12, columnspacing=2.2, labelcolor=MUTED)
    fig.add_artist(plt.Line2D([0.075, 0.94], [0.915, 0.915], color=GRID, lw=1.0))
    if eyebrow:
        fig.text(0.075, 0.985, eyebrow, fontsize=10.5, color=ADV,
                 fontfamily="monospace", va="top", weight="bold")
    if title:
        fig.text(0.075, 0.952, title, fontsize=20, color=INK, va="top", weight="bold")
    fig.subplots_adjust(left=0.075, right=0.94, top=0.79, bottom=0.16)

    res = _save(fig, out or RESULTS / "chart_sweep.png", [(lab, v[0], v[-1]) for lab, v in series])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="acc", choices=["acc", "recall", "f1", "defense", "sweep"])
    ap.add_argument("--intensity", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--train", default="clean", choices=["clean", "adv"],
                    help="画攻击图时用哪版模型（adv=对抗训练后的模型）")
    ap.add_argument("--title", default=None)
    ap.add_argument("--eyebrow", default=None)
    ap.add_argument("--no-title", action="store_true")
    ap.add_argument("--out", default=None, help="自定义输出名，如 results/chart_defense.png")
    ap.add_argument("--bare", action="store_true", help="只画柱子，不要标题栏/图例（插进已有版式的幻灯片）")
    ap.add_argument("--size", default=None, help="画布尺寸，如 14x4.6（英寸）")
    ap.add_argument("--ymax", type=float, default=None, help="纵轴上限（defense 图默认自动）")
    ap.add_argument("--bg", default=None, help="背景色，如 F7F6F2（要和幻灯片底色一致）")
    a = ap.parse_args()

    size = tuple(float(v) for v in a.size.lower().split("x")) if a.size else (11, 5.4)
    if a.bg:
        globals()["BG"] = "#" + a.bg.lstrip("#")

    if a.metric == "defense":
        plot_defense(a.intensity,
                     None if a.no_title else (a.title or "Adversarial training closes most of the gap."),
                     None if a.no_title else (a.eyebrow or "08 — RESULT 2 · DEFENCE"),
                     a.out, bare=a.bare, size=size, ymax_override=a.ymax)
    elif a.metric == "sweep":
        plot_sweep(a.train,
                   None if a.no_title else (a.title or "Stronger edits only hurt the fragile model."),
                   None if a.no_title else (a.eyebrow or "07b — RESULT 1 · INTENSITY SWEEP"),
                   a.out)
    else:
        default_title = {
            "acc": "Character edits alone gut fraud recall.",
            "recall": "Recall collapses for TextCNN, not DistilBERT",
            "f1": "F1 hides how badly TextCNN fails on scams",
        }[a.metric]
        plot(a.metric, a.intensity, a.train,
             None if a.no_title else (a.title or default_title),
             None if a.no_title else (a.eyebrow or "07 — RESULT 1 · ATTACK"),
             a.out, bare=a.bare)
