# TextCNN（基线模型）

词级卷积分类器：`Conv2d(1, 100, (k, 128))` + 全局 max-pool + 全连接，k ∈ {3,4,5}，dropout 0.5。

| 项 | 值 |
|---|---|
| 结构定义 | `TextCNN/model.py`（`class TextCNN`） |
| 参数量 | ≈ 1.1 M |
| 权重体积 | 4.3 MB（clean） / 4.5 MB（adv） |
| 词表 | 训练集现建，`models/data_utils.py:build_vocab` |
| 最大长度 | 64 token |
| 训练超参 | AdamW，lr 1e-3，batch 32，`BCEWithLogitsLoss(pos_weight≈7)`，按 val F1 存最好一轮 |

## 结果（774 条测试 / 97 条诈骗）

| 版本 | Acc | P | R | F1 | ASR | RDR |
|---|---|---|---|---|---|---|
| clean @ low | 98.06% | — | 87.63% | 0.9189 | 12.37% | 0.0191 |
| clean @ medium | 97.93% | — | 86.60% | 0.9130 | 13.40% | 0.0254 |
| clean @ high | 95.87% | 95.77% | **70.10%** | 0.8095 | **29.90%** | 0.1359 |
| adv @ low/medium/high | 98.45% | — | 94.85% | 0.9388 | **5.15%** | ≤0.011 |

干净测试集本身：Acc 98.45% / Recall 91.75% / F1 0.9368。

## 怎么跑

```bash
python train.py --model textcnn --train data/train.jsonl --val data/val.jsonl \
                --out TextCNN/ckpt/textcnn_clean.pt

python evaluate.py --ckpt TextCNN/ckpt/textcnn_clean.pt \
                   --data data/test_adv_high.jsonl --clean-data data/test_clean.jsonl \
                   --asr --tag textcnn_clean_high

python predict_image.py --ckpt TextCNN/ckpt/textcnn_clean.pt --text "your text" --trials 10
```

## 一句话结论

字符级混淆把它打崩（recall −21.6 pts）——整词查表，`Wha7sApp` 直接 OOV；对抗训练能救回来（ASR 29.9% → 5.2%），但那是"记住变形"，不是"理解语义"。
