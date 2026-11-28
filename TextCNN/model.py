"""TextCNN 基线（Kim 2014 的经典结构：多尺寸 Conv1d + max-pool）。"""
from __future__ import annotations

import torch
import torch.nn as nn


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_filters=100, filter_sizes=(3, 4, 5), dropout=0.5, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embed_dim)) for k in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), 1)

    def forward(self, input_ids):
        x = self.embedding(input_ids).unsqueeze(1)            # B, 1, L, E
        feats = [torch.relu(conv(x)).squeeze(3) for conv in self.convs]  # B, F, L-k+1
        pooled = [torch.max(f, dim=2).values for f in feats]  # B, F
        h = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(h).squeeze(1)                          # B

    @property
    def device(self):
        return next(self.parameters()).device
