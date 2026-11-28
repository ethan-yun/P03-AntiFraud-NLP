"""轻量 BERT 基线（distilbert / bert-tiny），二分类头。"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class BertClassifier(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", dropout=0.2, freeze_encoder=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]      # [CLS] / 首 token
        return self.fc(self.dropout(cls)).squeeze(1)

    @property
    def device(self):
        return next(self.parameters()).device
