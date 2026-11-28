"""数据集读取、分词、词表、Dataset 封装（TextCNN 与 BERT 共用）。"""
from __future__ import annotations

import json
import re
from collections import Counter

import torch
from torch.utils.data import Dataset

TOKEN_RE = re.compile(r"[a-z0-9']+")
PAD, UNK = "<pad>", "<unk>"


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts, min_freq=1, max_size=30000):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    words = [w for w, c in counter.most_common(max_size) if c >= min_freq]
    vocab = {PAD: 0, UNK: 1}
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    ids = [vocab.get(w, vocab[UNK]) for w in tokenize(text)[:max_len]]
    if len(ids) < max_len:
        ids += [vocab[PAD]] * (max_len - len(ids))
    return ids


class TextCNNDataset(Dataset):
    def __init__(self, rows, vocab, max_len):
        self.rows = rows
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        ids = torch.tensor(encode(r["text"], self.vocab, self.max_len), dtype=torch.long)
        return ids, torch.tensor(float(r["label"]), dtype=torch.float)


class BertDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(float(r["label"]), dtype=torch.float),
        }
