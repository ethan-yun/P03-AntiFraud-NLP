"""训练脚本（clean 或 对抗训练，同一份代码）。

    # TextCNN 基线
    python train.py --model textcnn --train data/train.jsonl --val data/val.jsonl --out TextCNN/ckpt/textcnn_clean.pt

    # DistilBERT 基线
    python train.py --model distilbert --model-name distilbert-base-uncased \
        --train data/train.jsonl --val data/val.jsonl --out DistilBERT/ckpt/distilbert_clean.pt

    # 对抗训练：clean + 对抗样本一起喂（--extra-train 可重复）
    python train.py --model textcnn --train data/train.jsonl --extra-train data/train_adv.jsonl \
        --val data/val.jsonl --out TextCNN/ckpt/textcnn_adv.pt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.data_utils import BertDataset, TextCNNDataset, build_vocab, read_jsonl  # noqa: E402
from TextCNN.model import TextCNN  # noqa: E402


def metrics_from_logits(logits, labels, threshold=0.5):
    pred = (torch.sigmoid(torch.tensor(logits)) >= threshold).long().tolist()
    gold = [int(x) for x in labels]
    tp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 0)
    acc = (tp + tn) / max(1, len(gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


@torch.no_grad()
def evaluate(model, loader, device, is_bert):
    model.eval()
    logits_all, labels_all = [], []
    for batch in loader:
        if is_bert:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            labels_all += batch["label"].tolist()
        else:
            ids, labels = batch
            logits = model(ids.to(device))
            labels_all += labels.tolist()
        logits_all += logits.detach().cpu().tolist()
    return metrics_from_logits(logits_all, labels_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="textcnn", choices=["textcnn", "distilbert"])
    ap.add_argument("--model-name", default="distilbert-base-uncased")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--extra-train", nargs="*", default=[], help="额外的训练文件（对抗样本）")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="默认 TextCNN 1e-3 / BERT 2e-5")
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="ckpt/model.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = read_jsonl(args.train)
    for p in args.extra_train:
        train_rows += read_jsonl(p)
    val_rows = read_jsonl(args.val)
    print(f"[data] train={len(train_rows)} val={len(val_rows)} device={device}")

    pos = sum(r["label"] for r in train_rows)
    neg = len(train_rows) - pos
    pos_weight = torch.tensor([neg / max(1, pos)], dtype=torch.float, device=device)
    print(f"[data] fraud={pos} benign={neg} pos_weight={pos_weight.item():.2f}")

    is_bert = args.model == "distilbert"
    if is_bert:
        from transformers import AutoTokenizer
        from DistilBERT.model import BertClassifier

        tok = AutoTokenizer.from_pretrained(args.model_name)
        max_len = max(args.max_len, 128)
        train_ds = BertDataset(train_rows, tok, max_len)
        val_ds = BertDataset(val_rows, tok, max_len)
        model = BertClassifier(args.model_name, freeze_encoder=args.freeze_encoder).to(device)
        lr = args.lr or 2e-5
        ckpt_extra = {"model_name": args.model_name, "max_len": max_len}
    else:
        vocab = build_vocab([r["text"] for r in train_rows])
        train_ds = TextCNNDataset(train_rows, vocab, args.max_len)
        val_ds = TextCNNDataset(val_rows, vocab, args.max_len)
        model = TextCNN(len(vocab)).to(device)
        lr = args.lr or 1e-3
        ckpt_extra = {"vocab": vocab, "max_len": args.max_len}

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            if is_bert:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                labels = batch["label"].to(device)
            else:
                ids, labels = batch
                logits = model(ids.to(device))
                labels = labels.to(device)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(labels)
        m = evaluate(model, val_loader, device, is_bert)
        print(f"[epoch {epoch:02d}] loss={total_loss/len(train_ds):.4f} "
              f"val_f1={m['f1']:.4f} val_acc={m['accuracy']:.4f} val_recall={m['recall']:.4f}")
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "state_dict": best_state, "best_val_f1": best_f1, **ckpt_extra}, args.out)
    print(f"[ok] best val F1={best_f1:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
