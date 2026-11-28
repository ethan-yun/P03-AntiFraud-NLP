# DistilBERT（对照模型）

`distilbert-base-uncased` 编码器 + 取 `[CLS]` 接线性二分类头，微调 3 epoch。

| 项 | 值 |
|---|---|
| 结构定义 | `DistilBERT/model.py`（`class BertClassifier`） |
| 预训练底座 | `DistilBERT/base_model/distilbert-base-uncased/`（268 MB，**加载 ckpt 必需**） |
| 参数量 | ≈ 66 M |
| 权重体积 | 253 MB / 个 |
| 最大长度 | 128 token |
| 训练超参 | AdamW，lr 2e-5（对抗训练用 3e-5），batch 32/64，3 epoch，按 val F1 存最好一轮 |

## 结果（774 条测试 / 97 条诈骗）

| 版本 | Acc | P | R | F1 | ASR | RDR |
|---|---|---|---|---|---|---|
| clean @ low | 98.45% | 92.08% | 95.88% | 0.9394 | 4.12% | −0.0013 |
| clean @ medium | 98.45% | 93.81% | 93.81% | 0.9381 | 6.19% | 0.0000 |
| clean @ high | 98.19% | 91.92% | **93.81%** | 0.9286 | **6.19%** | 0.0102 |
| adv @ low | 98.97% | — | 95.88% | 0.9588 | 4.12% | — |
| adv @ medium/high | 98.71% | — | 93.81% | 0.9479 | 6.19% | — |

干净测试集本身：Acc 98.45% / Recall 93.81% / F1 0.9381。

## 两条短信的 10 次 MC-Dropout（`results/distilbert_two_cases.txt`）

| | 原文（clean） | 混淆（`verifv` / `tran*ster` / `f45`） |
|---|---|---|
| 判决 | 10/10 SCAM | 9/10 SCAM |
| mean P(scam) | 0.991 | 0.896 |
| spread | 0.008 | **0.643**（79×） |

判决没变，但置信度抖了近 80 倍 —— 这就是"关键词替换打不崩它"的真实证据。

## 怎么跑

```bash
# 底座已在仓库里；若删掉了才需要下（268 MB）
python get_hf_model.py

python train.py --model distilbert \
                --model-name DistilBERT/base_model/distilbert-base-uncased \
                --train data/train.jsonl --val data/val.jsonl \
                --out DistilBERT/ckpt/distilbert_clean.pt

python evaluate.py --ckpt DistilBERT/ckpt/distilbert_clean.pt \
                   --data data/test_adv_high.jsonl --clean-data data/test_clean.jsonl \
                   --asr --tag distilbert_clean_high

python predict_image.py --ckpt DistilBERT/ckpt/distilbert_clean.pt \
                        --text "..." --trials 10 --torch-seed 1

# 两条短信的报告与图
python predict_image.py --ckpt DistilBERT/ckpt/distilbert_clean.pt --trials 10 --torch-seed 1 \
   --out DistilBERT/results/two_cases.json --text "<原文>" "<混淆文>"
python make_cases_txt.py
python make_cases_fig.py
```

## 一句话结论

字符改写几乎不影响它（ASR 6.19%，recall 只掉 0.26 pts）——sub-word 切分把 `verifv` 拆成 `ve/##ri/##f/##v` 仍能对上原词；它的失分来自**语义**（没见过的诈骗话术），不是字符。对抗训练对它无效（6.19% → 6.19%），因为没什么"关键词依赖"可修。
