# P03 · 短信/邮件反诈 NLP 系统的对抗攻击与鲁棒性分析

> COMP 4330SEF · Group 3 · P03
> Adversarial Attack and Robustness Analysis of SMS & Email Anti-Fraud NLP Systems

这套代码按 proposal 的 pipeline 搭好了骨架：**两个基线模型（TextCNN / DistilBERT）+ 4 类规则式字符混淆攻击 + ASR/RDR 评估 + 对抗训练**。
数据、模型、攻击、评估四块是解耦的，五个人可以各改各的文件互不冲突。

> **哪个文件属于哪个模型？** 先看 [`FILES_BY_MODEL.md`](FILES_BY_MODEL.md)：
> 带 `textcnn_` 前缀的是 TextCNN，带 `distilbert_` 前缀的是 DistilBERT，没前缀的是共用。

---

## 0. 仓库说明（给助教 / 读者）

本仓库只放**代码 + 数据 + 结果**（约 16 MB）。两个 DistilBERT 权重（各 253 MB）和 268 MB 的底座模型不在仓库里，按下面三步可原地重建（CPU 约 25 分钟，T4 GPU 约 2 分钟）：

```bash
python get_hf_model.py                      # 1. 下载 distilbert-base-uncased -> DistilBERT/base_model/
python run_pipeline.py --model distilbert --epochs 3   # 2. 训练 + 评估 + 生成表格
python make_chart.py --metric recall        # 3. 重画报告里的图
```

TextCNN 的权重已随仓库提供（`TextCNN/ckpt/`，4.3 MB / 4.7 MB），所以最省事的复现路径是：

```bash
pip install -r requirements.txt
python run_pipeline.py --model textcnn --epochs 5   # 约 3 分钟，复现报告 Table 2/3/5 的 TextCNN 数字
```

评估结果是确定性的：ckpt、混淆后的测试集和随机种子（42）都固定，`evaluate.py` 可以复现到小数点后四位。

---

## 1. 这套代码和 proposal 的对应关系

| Proposal 里的要求 | 代码位置 | 状态 |
|---|---|---|
| TextCNN 基线（轻量、训练快） | `TextCNN/model.py` + `train.py --model textcnn` | ✅ 可直接跑 |
| Lightweight BERT 基线（distilbert / bert-tiny） | `DistilBERT/model.py` + `train.py --model distilbert` | ✅ 可直接跑 |
| 4 类混淆攻击，只改高危词 | `attack/rules.py` | ✅ 已实现并验证 |
| 攻击强度分档（low/medium/high） | `attack/rules.py: INTENSITY_RATIO` | ✅ 附加功能 |
| Attack Success Rate（诈骗被误判为正常） | `evaluate.py --asr` | ✅ |
| RDR = (F1_clean − F1_adv) / F1_clean | `evaluate.py --clean-data` | ✅ |
| 对抗训练（clean + adversarial 混合重训） | `train.py --extra-train data/train_adv.jsonl` | ✅ |
| 数据清洗、train/val/test 划分 | `data/preprocess.py` | ✅ |
| 混淆矩阵 / 结果图表 | `evaluate.py` 自动输出 PNG | ✅ |

4 类攻击的实现细节：

| 攻击 | 说明 | 例子 |
|---|---|---|
| `homophone` | 同音、近拼写替换 | `WhatsApp → Whatsup`，`verify → verfy` |
| `symbol` | 符号/空格注入 | `WhatsApp → What*sApp`，`What - sApp` |
| `typo` | 随机小错字（换位/删字/重复/邻键） | `transfer → tranfser` |
| `leet` | leet 数字替换 | `WhatsApp → Wha7sApp`，`password → p4ssw0rd` |

---

## 2. 目录结构

```
P03_AntiFraud_NLP/
├── TextCNN/               # ★ TextCNN 专属：model.py + ckpt/ + results/ + README.md
├── DistilBERT/            # ★ DistilBERT 专属：model.py + ckpt/ + base_model/ + results/ + README.md
├── FILES_BY_MODEL.md      # ★ 哪个文件属于哪个模型，一眼对照
├── config.py              # 高危词表、路径、标签映射（改词表只改这里）
├── requirements.txt
├── README.md
├── REFERENCES.md          # 参考仓库 / 数据集 / 论文清单
├── setup_env.bat          # ★ Windows 一键装环境（建 venv + 装 torch/transformers）
├── run.bat                # ★ 用装好的环境跑任意脚本：run.bat train.py --help
├── run_pipeline.py        # ★ 一条命令跑完 训练→攻击→评估→对抗训练→对比表
├── demo_attack.py         # 无需 PyTorch 的攻击演示（先跑这个看效果）
├── train.py               # 训练（--model textcnn | distilbert）
├── evaluate.py            # 指标 + ASR + RDR + 混淆矩阵
├── predict_image.py       # 截图/文字判诈骗（MC-Dropout 10 次）
├── search_flip.py         # 搜"能骗过模型"的全文混淆变体
├── make_chart.py          # 对比图（--metric acc|recall|f1|defense|sweep）
├── make_cases_txt.py      # DistilBERT 两条短信的文字报告
├── make_cases_fig.py      # DistilBERT 两条短信的双栏图
├── attack/
│   ├── rules.py           # ★ 4 类混淆攻击的核心实现
│   └── build_adv.py       # 把 clean 数据集批量转成对抗数据集
├── data/
│   ├── get_uci_sms.py     # 下载 5,574 条 UCI SMS Spam 并转成 text,label
│   ├── sample_sms.csv     # 44 条手写示例（含 4 条"难负例"）
│   ├── SMSSpamCollection.csv  # 已下好的真实数据（5,151 条去重后）
│   ├── preprocess.py      # 清洗 + 去重 + 分层划分
│   └── *.jsonl            # train/val/test_clean/test_adv_{low,medium,high}/train_adv
├── models/
│   ├── data_utils.py      # 词表、编码、两个 Dataset（共用）
│   └── ...
└── results/               # 两个模型共用的对比图、summary.md、攻击示例

TextCNN/
├── README.md  model.py
├── ckpt/      textcnn_clean.pt, textcnn_adv.pt
└── results/   textcnn_{clean,adv}_{low,medium,high}.json + 混淆矩阵

DistilBERT/
├── README.md  model.py
├── ckpt/      distilbert_clean.pt, distilbert_adv.pt
├── base_model/distilbert-base-uncased/   # 268 MB 预训练底座（加载 ckpt 必需）
└── results/   distilbert_*.json + 混淆矩阵 + 两条短信报告/图
```

---

## 3. 两种启动方式（选一个就行）

### 方式 A：Windows 本地一键（推荐，双击运行）

1. 双击 **`setup_env.bat`** —— 自动创建虚拟环境 `%USERPROFILE%\.venvs\p03` 并装好 torch(CPU) + transformers + matplotlib（约 200MB，几分钟）
2. 之后所有命令都用 `run.bat` 开头，它会自动用那个环境：

```bat
run.bat demo_attack.py
run.bat run_pipeline.py --model textcnn --epochs 8
```

> 你的机器上 `py -3.12` 已经装好了（Python 3.12.10），只是没装 torch。
> `setup_env.bat` 用的是 per-user venv，不需要管理员权限，也不污染系统 Python。

### 方式 B：已经有了 Python 环境（pip 直接装）

```bash
pip install -r requirements.txt
python demo_attack.py
```

---

## 4. 快速开始（3 分钟，不需要 GPU）

```bash
pip install -r requirements.txt      # 只跑 demo 的话可以跳过，demo 只用标准库

python demo_attack.py                # 看 4 类攻击生成效果
python data/preprocess.py --input data/sample_sms.csv
python attack/build_adv.py --input data/test_clean.jsonl  --output data/test_adv.jsonl  --intensity high
python attack/build_adv.py --input data/train.jsonl --output data/train_adv.jsonl --intensity medium --copies 2 --keep-clean
```

`results/demo_attack_examples.txt` 里就是可以直接放进报告的定性例子。

---

## 5. 完整实验流程

> 想省事就一条命令跑完 Step 2–5（自动生成对比表 
esults/summary.md）：
>
> `ash
> python run_pipeline.py --model textcnn --epochs 8
> python run_pipeline.py --model distilbert --epochs 3
> `
>
> 下面拆开讲每一步在干什么，方便分工和调参。

### Step 1 数据

直接下载真实数据集（UCI SMS Spam Collection，5,574 条）：

```bash
python data/get_uci_sms.py                          # 自动试 UCI 官方 + GitHub 镜像
python data/preprocess.py --input data/SMSSpamCollection.csv
```

输出 `train.jsonl / val.jsonl / test_clean.jsonl`（7:1.5:1.5 分层抽样，seed=42）：
实测 5,151 条去重后 → train 3,605 / val 772 / test_clean 774（诈骗占 12.5%）。

> ⚠️ **重要发现（答辩会被问）**：UCI 这份数据是**通用垃圾短信**，几乎不含 `whatsapp / transfer / verify` 这些词——
> 用 proposal 原始的 5 个词表，774 条测试集里只有 **3 条**能被攻击。
> 所以 `run_pipeline.py` 默认用 `--keywords extended`（含 win / prize / claim / otp / account / click 等 30+ 个通用诈骗词），
> 诈骗样本可攻击率提升到 **86/97 = 88.7%**。这个对比本身就是很好的消融实验素材：
> 「关键词表覆盖度直接决定 ASR 的分母」。

### Step 2 训练 clean 基线

```bash
python train.py --model textcnn --epochs 10 --out TextCNN/ckpt/textcnn_clean.pt

python train.py --model distilbert --model-name distilbert-base-uncased \
    --epochs 3 --lr 2e-5 --out DistilBERT/ckpt/distilbert_clean.pt
```

### Step 3 生成对抗测试集 & 评估

```bash
# 三个强度都生成一份
python attack/build_adv.py --input data/test_clean.jsonl --output data/test_adv_low.jsonl    --intensity low    --keywords extended
python attack/build_adv.py --input data/test_clean.jsonl --output data/test_adv_medium.jsonl --intensity medium --keywords extended
python attack/build_adv.py --input data/test_clean.jsonl --output data/test_adv_high.jsonl   --intensity high   --keywords extended

python evaluate.py --ckpt TextCNN/ckpt/textcnn_clean.pt --data data/test_adv_high.jsonl \
    --clean-data data/test_clean.jsonl --asr --tag textcnn_high
```

输出：`results/textcnn_high.json` + `results/textcnn_high_confusion.png`。

### Step 4 对抗训练

```bash
python attack/build_adv.py --input data/train.jsonl --output data/train_adv.jsonl \
    --intensity medium --copies 2 --keep-clean --keywords extended

python train.py --model textcnn --train data/train.jsonl --extra-train data/train_adv.jsonl \
    --out TextCNN/ckpt/textcnn_adv.pt
```

### Step 5 对比表

报告里要的那张表，本质就是 2 个模型 × 2 种训练方式 × 4 种攻击 × 3 档强度：

| 模型 | 训练 | clean F1 | adv F1 (high) | ASR | RDR |
|---|---|---|---|---|---|
| TextCNN | clean | 实测见下 | | | |
| TextCNN | adv | 实测见下 | | | |
| DistilBERT | clean | ? | ? | ? | ? |
| DistilBERT | adv | ? | ? | ? | ? |

### 已经跑出来的基线（TextCNN, 5 epoch, CPU, 约 6 分钟）

python run_pipeline.py --model textcnn --epochs 5 的真实输出（
esults/summary.md）：

| 模型 | 训练方式 | 强度 | F1 | Recall | ASR | RDR |
|---|---|---|---|---|---|---|
| TextCNN | clean | low | 0.9189 | 0.8763 | 12.37% | 0.0191 |
| TextCNN | clean | medium | 0.9130 | 0.8660 | 13.40% | 0.0254 |
| TextCNN | clean | **high** | **0.8095** | **0.7010** | **29.90%** | **0.1359** |
| TextCNN | adv | low | 0.9388 | 0.9485 | 5.15% | 0.0007 |
| TextCNN | adv | medium | 0.9293 | 0.9485 | 5.15% | 0.0108 |
| TextCNN | adv | high | 0.9388 | 0.9485 | 5.15% | 0.0007 |

**这张表就是报告的核心论点**（可以直接当摘要写）：

- 攻击强度从 low 到 high，clean 模型的诈骗 recall 从 87.6% 掉到 70.1%，ASR 从 12.4% 涨到 29.9% —— 字符级混淆确实能打穿 CNN；
- 只加对抗数据重训（没有改模型结构、没有加特征工程），high 档 ASR 从 29.9% 压到 5.15%，而且 **clean F1 没掉**（0.9368 → 0.9394）—— 鲁棒性几乎是白捡的；
- 但 adv 模型在 low/medium/high 三档 ASR 完全一样（5.15%），说明它学到的是关键词被混淆也无所谓，而不是理解语义。这一点正好引出 DistilBERT 对比实验和局限性讨论。

### 画图：和幻灯片同款的「clean vs adversarial」柱状图

`results/*.json` 里已经存了 accuracy / precision / recall / F1（`metrics` 是攻击后，`clean_metrics` 是原始测试集），
`make_chart.py` 直接读它们出图，配色/字号/图例都按幻灯片复刻：

```bash
python make_chart.py                       # accuracy（默认 high 强度）→ results/chart_acc.png
python make_chart.py --metric recall       # 诈骗召回率 → results/chart_recall.png
python make_chart.py --intensity medium    # 换攻击强度
python make_chart.py --no-title            # 只要图，不要标题区块
```

每张图同时输出 `.png`（200 dpi）和 `.pdf`（矢量，插 PPT 不糊）。
两个模型的数据都齐了会自动画成 4 根柱子（TextCNN / DistilBERT × clean / adversarial）；
只跑了一个模型就只画那个，并提示还缺谁。

> 想让 DistilBERT 那组柱子上也有数：先 `python get_hf_model.py`
> （把模型文件直接下到 `DistilBERT/base_model/distilbert-base-uncased`，绕开 HF 缓存的软链接问题），
> 再 `python run_pipeline.py --model distilbert --epochs 3 --model-name DistilBERT/base_model/distilbert-base-uncased`。

---

## 6. 指标定义（写报告时直接抄）

- **Precision / Recall / F1**：以 fraud 为正类。proposal 特别强调 fraud 类 recall，因为漏判诈骗的代价更高。
- **ASR (Attack Success Rate)** = 攻击后仍被判为 benign 的诈骗样本数 / 诈骗样本总数。**只在 label=1 的样本上算**，别混入正常短信。
- **RDR** = (F1_clean − F1_adv) / F1_clean。相对掉点，能把"本来就弱"和"被攻击打崩"区分开——这正是你引的那篇 arXiv:2608.12889 的核心指标。

---

## 7. 五个人的分工映射

| 成员 | 负责文件 | 交付物 |
|---|---|---|
| Su Yunhao（组长） | `models/textcnn.py`、`train.py` | TextCNN 基线 + 统稿 |
| Pan YiYu | `data/preprocess.py`、`attack/rules.py` | 数据集 + 攻击生成器 |
| Leung Chung Ho | `models/distilbert_cls.py`、`evaluate.py` | DistilBERT 基线 + ASR 评估 |
| Yang TaiXuan | `train.py --extra-train`、`attack/build_adv.py` | 对抗训练 + 防御评估 |
| Jiang Yansong | `evaluate.py` 出的 PNG、`results/*.json` | 图表 + 参考文献 + 讨论 |

---

## 8. 五个坑（提前避开能省两天）

1. **数据泄漏**：对抗样本只能进 train，绝不能进 `test_clean`。`test_adv` 是用 `test_clean` 派生的独立子集，两者别混着报。
2. **类别不平衡**：真实短信数据里欺诈占比通常 <15%，`train.py` 已自动算 `pos_weight`，别直接看 accuracy（全判 benign 也有 85%）。
3. **攻击覆盖率不是 100%**：不含高危词的样本攻击无效，会原样保留。`build_adv.py` 现在会直接打印「诈骗样本可攻击率」——UCI 数据配原始 5 词表只有 3/97，配扩展词表是 86/97。报告里要写清楚"有效攻击样本数"，否则 ASR 的分母会被稀释。
4. **可读性检查**：`homophone`/`leet` 改完人还能读懂，`typo` 若连续删两个字符就可能变成乱码。答辩被问"这还是同一条短信吗"，就用 `edits` 字段展示改了什么。
5. **随机种子**：所有攻击生成都带 `--seed`，报告里的数字要能复现，seed 写进报告。

---

## 9. 常见问题

**Q: 我电脑上到底有没有 Python？**
有。`py -3.12` 已装（Python 3.12.10，在 `%LOCALAPPDATA%\Programs\Python\Python312`），但没装 torch。
双击 `setup_env.bat` 会给它单独建一个装在 `%USERPROFILE%\.venvs\p03` 的虚拟环境，两个互不影响。

**Q: `pip install torch` 太慢 / 卡住？**
用 CPU 版专用源：`pip install torch --index-url https://download.pytorch.org/whl/cpu`（`setup_env.bat` 已经这么做了）。
国内下载慢就挂代理，或在 cmd 里先 `set HTTPS_PROXY=http://127.0.0.1:7890`。

**Q: HuggingFace 下载模型失败？**
设 `HF_ENDPOINT=https://hf-mirror.com` 再跑。模型很小（distilbert 约 260MB，bert-tiny 约 17MB），CPU 也能训。

**Q: 没有 GPU，DistilBERT 要多久？**
5,574 条数据、3 epoch、CPU 大约 30–60 分钟；TextCNN 几分钟。演示/交作业完全够。

**Q: 想再加一类攻击（比如同形异码 homoglyph，а vs a）？**
在 `attack/rules.py` 里加一个 `xxx_word()` 函数并注册到 `_APPLY` 字典即可，其余代码不用动。

**Q: 想用现成的攻击库？**
见 `REFERENCES.md`。`textattack attack --recipe deepwordbug` 是同类字符级攻击，可以直接拿来和自研规则做对比（这是加分项：证明你的规则攻击不弱于通用攻击算法）。

---

## 10. 用训练好的模型判断一张截图（predict_image.py）

答辩/报告需要一个"看得见"的 demo：把诈骗短信截图丢进去，模型说是不是诈骗。

```bash
# 1) 直接给文字
python predict_image.py --text "Your WhatsApp account is at risk. verify your password now"

# 2) 给截图（要先装 OCR）
python predict_image.py --images shot_clean.jpg shot_obfuscated.png --trials 10

# 3) 换模型
python predict_image.py --ckpt DistilBERT/ckpt/distilbert_clean.pt --images shot.jpg --trials 10
```

**OCR 依赖**：`pip install pytesseract pillow` + tesseract 本体。
Windows 装 [UB-Mannheim 版](https://github.com/UB-Mannheim/tesseract/wiki) 后加进 PATH（或 `winget install UB-Mannheim.TesseractOCR`）。
OCR 出来的"信息 · 短信""今天 18:59"这类界面文字会被自动丢掉。

**"测 10 次"是什么**：推理是确定性的，同一个模型跑 10 次答案一样。所以默认用 **MC-Dropout**（推理时保留 dropout 采 10 次），
10 次全判诈骗=笃定，5 比 5=模型在犹豫。想看普通单次推理加 `--deterministic`。

**我们这两张截图的真实结果**（一张干净、一张被 `tran*ster` 式混淆）：

| 模型 | 干净版 P(scam) | 混淆版 P(scam) | 结论 |
|---|---|---|---|
| TextCNN | 0.032 | 0.005 | 都判 BENIGN |
| DistilBERT | 0.585 | — | 判 SCAM |

这不是 bug，而是**分布外**的教科书例子：训练集是 UCI 通用垃圾短信（"WINNER!! claim your prize"那种），
这套话术里没有任何一个词是模型见过的垃圾短信标志词。它同时说明两件事：
① 只喂 "verify / password / bank" 这类词表攻击，模型不会因为"关键词被改"而崩，**它压根没在看这些词**；
② proposal 里"自建 WhatsApp 诈骗数据集"这一步是必需的，不是走过场。

想让模型认这类短信，就得把它喂进训练集（`train.py --extra-train`）。但**不要**只拿 `data/sample_sms.csv` 那 44 条硬灌：
实测 3 epoch 后 val F1 从 0.94 掉到 0.59——样本太少，模型只会背下来。

### 让模型真的判错：全文混淆（`--find-flip`）

只改 5 个关键词，DistilBERT 基本不疼（P 从 0.98 掉到 0.90，10 次全对）。把同样的 4 类规则
**作用到全句每一个词**，它就会翻：

```bash
# 扫 200 个变体，挑最像 BENIGN 的那个，再对它测 10 次
python predict_image.py --ckpt DistilBERT/ckpt/distilbert_clean.pt \
  --text "Your WhatsApp account is at risk. verify your password now and transfer the 45 fee to keep it active. access" \
  --find-flip 200 --both --trials 10
```

实测（seed=0，200 个变体）：**61 个被判 BENIGN（ASR≈30%）**，最好的一条 P=0.0012，
10 次全 BENIGN；同一句原文 10 次全 SCAM（0.979）。典型翻车样本：

```
原文: Your WhatsApp account is at risk. verify your password now and transfer the 45 fee to keep it active. access
变体: You.r Wa*tsapp accoun - nt is at ri - xk. ve*rofy y*ur pa.ssworrd now and tran - fer the 45 fee to ke - wep it acr*ive. acg - cess
```

写报告时注意口径：这是**全文混淆（every word）**，不是 proposal 里的"只改关键词"；
代价是文本可读性明显下降（人类也要读两遍）。所以正确说法是

> keyword-only edits: ASR 6.2%（DistilBERT）；full-text edits: ASR ≈30%，但文本已接近不可读。

单次运行还可以用 `--obfuscate all|keywords --seed N` 自己指定改法；`--obfuscate keywords`
就是论文里那 5 个词。另外 `search_flip.py` 是上面搜索逻辑的独立版，会打印命中率和最优样本
（写入 `results/flip_case.txt`）。

---

## 11. 引用

- 本项目参考论文：Chiuseni, Bahizire, Hama, Ndibwile. *Adversarial Robustness in Smishing Detection: A Comparative Analysis of Adversarial Fragility in Classical vs. Transformer-Based Detection Systems.* arXiv:2608.12889, 2026.
- TextCNN: Kim, Y. *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014.
- 数据：Almeida, Hidalgo, Yamakami. *Contributions to the Study of SMS Spam Filtering.* 2011.
