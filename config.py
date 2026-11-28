"""全局配置：路径、高危词表、标签定义。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "ckpt"

for _d in (DATA_DIR, RESULT_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# proposal 中规定只改这些高危关键词
HIGH_RISK_WORDS = ["whatsapp", "transfer", "verify", "password", "bank"]

# 可选扩展词表：UCI SMS Spam 里几乎没有 whatsapp/transfer 这类词（实测 774 条测试集
# 只有 3 条命中），所以做实验时建议用 --keywords extended，把通用诈骗话术词也纳入攻击面。
# 老师问"为什么只改 5 个词"时，正好用 high / extended 两组做消融。
EXTENDED_WORDS = HIGH_RISK_WORDS + [
    "account", "urgent", "click", "login", "otp", "pin", "code", "link",
    "win", "winner", "won", "prize", "claim", "award", "gift", "free",
    "cash", "money", "payment", "refund", "delivery", "parcel", "selected",
    "congratulations", "offer", "unlimited", "ringtone", "txt", "sms",
    "call", "reply", "stop", "charge", "subscription", "guaranteed",
]

KEYWORD_SETS = {"high": HIGH_RISK_WORDS, "extended": EXTENDED_WORDS}

LABEL_MAP = {
    "1": 1, "fraud": 1, "spam": 1, "scam": 1, "smishing": 1, "malicious": 1, "phishing": 1,
    "0": 0, "benign": 0, "ham": 0, "normal": 0, "legit": 0, "safe": 0,
}

MAX_LEN = 64          # TextCNN 截断长度
BERT_MAX_LEN = 128    # BERT 截断长度
SEED = 42
