"""评估：Accuracy / Precision / Recall / F1 / ASR / RDR。

    # clean 测试集
    python evaluate.py --ckpt TextCNN/ckpt/textcnn_clean.pt --data data/test_clean.jsonl

    # 对抗测试集 + ASR
    python evaluate.py --ckpt TextCNN/ckpt/textcnn_clean.pt --data data/test_adv.jsonl --asr

    # 同时给出 clean 基线，自动算 RDR = (F1_clean - F1_adv) / F1_clean
    python evaluate.py --ckpt TextCNN/ckpt/textcnn_clean.pt --data data/test_adv.jsonl --clean-data data/test_clean.jsonl --asr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# matplotlib 默认会往用户目录写字体缓存，沙盒/受限账户下会报
# "Could not save font_manager cache ... Permission denied"，指向项目内即可
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "results" / ".mplcache"))

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent

from models.data_utils import BertDataset, TextCNNDataset, encode, read_jsonl  # noqa: E402
from TextCNN.model import TextCNN  # noqa: E402


def confusion(pred, gold):
    tp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics(pred, gold):
    c = confusion(pred, gold)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    acc = (tp + tn) / max(1, len(gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, **c, "n": len(gold)}


def predict(model, rows, meta, device):
    model.eval()
    if meta["model"] == "textcnn":
        vocab, max_len = meta["vocab"], meta["max_len"]
        preds = []
        with torch.no_grad():
            for r in rows:
                ids = torch.tensor([encode(r["text"], vocab, max_len)], dtype=torch.long, device=device)
                preds.append(int(torch.sigmoid(model(ids)).item() >= 0.5))
        return preds

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    ds = BertDataset(rows, tok, meta["max_len"])
    preds = []
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            logit = model(item["input_ids"].unsqueeze(0).to(device),
                          item["attention_mask"].unsqueeze(0).to(device))
            preds.append(int(torch.sigmoid(logit).item() >= 0.5))
    return preds


def load_model(ckpt_path, device):
    meta = torch.load(ckpt_path, map_location=device, weights_only=False)
    if meta["model"] == "textcnn":
        model = TextCNN(len(meta["vocab"])).to(device)
    else:
        from DistilBERT.model import BertClassifier
        model = BertClassifier(meta["model_name"]).to(device)
    model.load_state_dict(meta["state_dict"])
    model.eval()
    return model, meta


def plot_confusion(m, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["pred benign", "pred fraud"])
    ax.set_yticks([0, 1], ["true benign", "true fraud"])
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)



def model_results_dir(tag_or_ckpt) -> Path:
    """TextCNN 的东西进 TextCNN/results，DistilBERT 的进 DistilBERT/results，其它留在 results/。"""
    s = str(tag_or_ckpt).lower()
    if "textcnn" in s:
        return ROOT / "TextCNN" / "results"
    if "distilbert" in s:
        return ROOT / "DistilBERT" / "results"
    return ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--clean-data", default=None)
    ap.add_argument("--asr", action="store_true", help="按 fraud 样本统计攻击成功率")
    ap.add_argument("--tag", default=None, help="结果文件名标签")
    ap.add_argument("--out-dir", default=None, help="默认按模型自动放到 TextCNN/results 或 DistilBERT/results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_model(args.ckpt, device)

    rows = read_jsonl(args.data)
    pred = predict(model, rows, meta, device)
    gold = [int(r["label"]) for r in rows]
    m = metrics(pred, gold)

    result = {"checkpoint": args.ckpt, "data": args.data, "metrics": m}

    if args.asr:
        fraud_idx = [i for i, g in enumerate(gold) if g == 1]
        evaded = [i for i in fraud_idx if pred[i] == 0]
        result["asr"] = {
            "n_fraud": len(fraud_idx),
            "n_evaded": len(evaded),
            "asr": len(evaded) / max(1, len(fraud_idx)),
        }

    if args.clean_data:
        clean_rows = read_jsonl(args.clean_data)
        clean_pred = predict(model, clean_rows, meta, device)
        clean_m = metrics(clean_pred, [int(r["label"]) for r in clean_rows])
        rdr = (clean_m["f1"] - m["f1"]) / clean_m["f1"] if clean_m["f1"] else 0.0
        result["clean_metrics"] = clean_m
        result["rdr"] = rdr

    tag = args.tag or Path(args.ckpt).stem + "__" + Path(args.data).stem
    out_dir = Path(args.out_dir) if args.out_dir else model_results_dir(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    plot_confusion(m, out_dir / f"{tag}_confusion.png", tag)

    print(f"[{tag}]")
    print(f"  accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} "
          f"recall={m['recall']:.4f} f1={m['f1']:.4f}")
    if args.asr:
        print(f"  ASR={result['asr']['asr']:.2%} ({result['asr']['n_evaded']}/{result['asr']['n_fraud']} 条诈骗短信被漏判)")
    if args.clean_data:
        print(f"  clean_f1={result['clean_metrics']['f1']:.4f}  RDR={result['rdr']:.4f}")
    print(f"  -> {out_dir / (tag + '.json')}")


if __name__ == "__main__":
    main()
