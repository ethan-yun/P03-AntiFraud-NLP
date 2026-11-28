"""一键跑完整实验流程。

    python run_pipeline.py --model textcnn --epochs 8
    python run_pipeline.py --model distilbert --epochs 3 --csv data/sample_sms.csv

流程：清洗划分 -> 训练 clean 基线 -> 生成 low/medium/high 对抗集并评估 ->
      对抗训练 -> 再评估 -> 打印对比表（同时写 results/summary.md）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CKPT = ROOT / "ckpt"  # 每个模型写进自己的文件夹，见 ckpt_dir()
INTENSITIES = ("low", "medium", "high")
DRY_RUN = False


def run(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    if DRY_RUN:
        return
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if r.returncode != 0:
        print(f"[warn] 命令返回 {r.returncode}，继续执行后续步骤")


def ensure_data(csv_path):
    if (ROOT / "data/train.jsonl").exists() and not csv_path:
        print("[skip] data/train.jsonl 已存在，跳过预处理（想重跑请加 --csv）")
        return
    csv_path = csv_path or "data/sample_sms.csv"
    run([sys.executable, "data/preprocess.py", "--input", csv_path])


def ckpt_dir(model: str) -> Path:
    """TextCNN 的权重放 TextCNN/ckpt/，DistilBERT 的放 DistilBERT/ckpt/。"""
    return ROOT / ("TextCNN" if model == "textcnn" else "DistilBERT") / "ckpt"


def train_clean(model, epochs, extra=None, mode="clean", model_name=None):
    out = ckpt_dir(model) / f"{model}_{mode}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "train.py", "--model", model, "--epochs", epochs,
           "--train", "data/train.jsonl", "--val", "data/val.jsonl", "--out", out]
    if model_name:
        cmd += ["--model-name", model_name]
    if extra:
        cmd += ["--extra-train", extra]
    run(cmd)
    return out


def build_adv_test(intensity, keywords="extended"):
    out = ROOT / f"data/test_adv_{intensity}.jsonl"
    run([sys.executable, "attack/build_adv.py", "--input", "data/test_clean.jsonl",
         "--output", out, "--intensity", intensity, "--keywords", keywords])
    return out


def evaluate(ckpt, intensity, tag):
    run([sys.executable, "evaluate.py", "--ckpt", ckpt, "--data", f"data/test_adv_{intensity}.jsonl",
         "--clean-data", "data/test_clean.jsonl", "--asr", "--tag", tag])


def summarize(*models):
    rows = []
    for model in models:
        for train_mode in ("clean", "adv"):
            for intensity in INTENSITIES:
                p = RESULTS / f"{model}_{train_mode}_{intensity}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                m, asr = d["metrics"], d.get("asr", {})
                clean = d.get("clean_metrics") or m
                rows.append({
                    "model": model, "train": train_mode, "intensity": intensity,
                    "acc": m["accuracy"], "acc_clean": clean["accuracy"],
                    "f1": m["f1"], "recall": m["recall"], "asr": asr.get("asr", 0.0),
                    "rdr": d.get("rdr", 0.0),
                })

    lines = ["| 模型 | 训练方式 | 强度 | Acc(clean→adv) | F1 | Recall | ASR | RDR |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['train']} | {r['intensity']} | "
                     f"{r['acc_clean']:.2%} → {r['acc']:.2%} | {r['f1']:.4f} | "
                     f"{r['recall']:.4f} | {r['asr']:.2%} | {r['rdr']:.4f} |")
    table = "\n".join(lines)
    print("\n" + table)
    (RESULTS / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(f"\n[ok] 汇总表已写入 {RESULTS / 'summary.md'}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="textcnn", choices=["textcnn", "distilbert"])
    ap.add_argument("--model-name", default=None,
                    help="HF 模型名或本地目录（如 DistilBERT/base_model/distilbert-base-uncased）")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--csv", default=None, help="原始 CSV；不传则用 data/sample_sms.csv")
    ap.add_argument("--keywords", default="extended", choices=["high", "extended"],
                    help="攻击词表：high=proposal 的 5 个词，extended=扩展诈骗词（UCI 数据必须用这个）")
    ap.add_argument("--skip-adv-train", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令，不真正跑")
    args = ap.parse_args()

    global DRY_RUN
    DRY_RUN = args.dry_run

    RESULTS.mkdir(exist_ok=True)
    CKPT.mkdir(exist_ok=True)

    # DistilBERT: prefer the copy that ships with the project, so no download is needed
    if args.model == "distilbert" and not args.model_name:
        local = ROOT / "DistilBERT" / "base_model" / "distilbert-base-uncased"
        if local.is_dir():
            args.model_name = str(local)

    ensure_data(args.csv)

    clean_ckpt = train_clean(args.model, args.epochs, model_name=args.model_name)
    for it in INTENSITIES:
        build_adv_test(it, args.keywords)
        evaluate(clean_ckpt, it, f"{args.model}_clean_{it}")

    if not args.skip_adv_train:
        adv_train = ROOT / "data/train_adv.jsonl"
        run([sys.executable, "attack/build_adv.py", "--input", "data/train.jsonl",
             "--output", adv_train, "--intensity", "medium", "--copies", "2", "--keep-clean",
             "--keywords", args.keywords])
        adv_ckpt = train_clean(args.model, args.epochs, extra=adv_train, mode="adv",
                               model_name=args.model_name)
        for it in INTENSITIES:
            evaluate(adv_ckpt, it, f"{args.model}_adv_{it}")

    summarize(args.model)


if __name__ == "__main__":
    main()
