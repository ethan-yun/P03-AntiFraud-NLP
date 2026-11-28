"""规则式文本混淆攻击器（P03 的 Attack Generator）。

对应 proposal 的 4 类攻击，且**只改高危关键词**（whatsapp / transfer / verify /
password / bank），其余字符与标点一律保留：

    homophone  同音、近拼写替换      WhatsApp -> Whatsup / Watsapp
    symbol     特殊符号注入          WhatsApp -> What*sApp / What - sApp
    typo       随机小错字            WhatsApp -> Whatsapp / WhatsAp（删字/换位/重复/邻键）
    leet       leet 数字替换         WhatsApp -> Wha7sApp / Wh4ts4pp

用法：
    from attack.rules import Obfuscator
    obf = Obfuscator(intensity="medium", attack_types=("homophone", "symbol", "typo", "leet"), seed=42)
    adv_text, edits = obf.transform("Please verify your bank transfer on WhatsApp")
"""
from __future__ import annotations

import random
import re

ATTACK_TYPES = ("homophone", "symbol", "typo", "leet")

# ---------------------------------------------------------------- 词表
# 同音 / 近拼写替换表（只保留"人眼仍能读懂"的变体）
HOMOPHONE_TABLE = {
    "whatsapp": ["whatsup", "watsapp", "whatsap", "whats-app"],
    "transfer": ["transpher", "tranfer", "transfur"],
    "verify": ["verfy", "varify", "verifiy"],
    "password": ["passward", "pasword", "passwrd"],
    "bank": ["banc", "banck", "bnak"],
}

# leet 替换表（t -> 7 正是 proposal 里 Wha7sApp 的例子）
LEET_MAP = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7", "l": "1", "g": "9", "b": "8", "z": "2"}

# 键盘邻键（用于"随机小错字"里最像真人手滑的一种）
QWERTY_NEIGHBORS = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij",
    "i": "uok", "o": "ipl", "p": "ol", "a": "qsz", "s": "awdx", "d": "sefc", "f": "drgv",
    "g": "fthb", "h": "gyjn", "j": "hukm", "k": "jil", "l": "kop", "z": "asx", "x": "zsdc",
    "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

INTENSITY_RATIO = {"low": 0.34, "medium": 0.6, "high": 1.0}

# 每个被选中的词做几次叠加扰动：low 只做"隐蔽"的一步（同音/leet），high 叠加两步，
# 这样才能让三档强度在指标上真的拉开差距（只改 1 个词的短信也适用）。
INTENSITY_PASSES = {"low": 1, "medium": 1, "high": 2}
SUBTLE_TYPES = ("homophone", "leet")


# ---------------------------------------------------------------- 单词级扰动
def _apply_case(original: str, new: str) -> str:
    """尽量保持原词大小写风格，避免"一眼假"。"""
    if original.isupper():
        return new.upper()
    if original[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def leet_word(word: str, rng: random.Random, ratio: float = 0.5) -> str | None:
    idxs = [i for i, ch in enumerate(word) if ch.lower() in LEET_MAP]
    if not idxs:
        return None
    k = max(1, round(len(idxs) * ratio))
    chosen = rng.sample(idxs, min(k, len(idxs)))
    out = list(word)
    for i in chosen:
        out[i] = LEET_MAP[out[i].lower()]
    new = "".join(out)
    return new if new != word else None


def symbol_word(word: str, rng: random.Random) -> str | None:
    if len(word) < 4:
        return None
    style = rng.choice(["star", "dash", "dot", "plus"])
    i = rng.randint(2, len(word) - 2)
    if style == "star":
        return f"{word[:i]}*{word[i:]}"
    if style == "dash":
        return f"{word[:i]} - {word[i:]}"
    if style == "dot":
        return f"{word[:i]}.{word[i:]}"
    return f"{word[:i]}+{word[i:]}"


def typo_word(word: str, rng: random.Random) -> str | None:
    if len(word) < 4:
        return None
    op = rng.choice(["swap", "delete", "duplicate", "keyboard", "insert"])
    i = rng.randint(1, len(word) - 2)
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "delete":
        return word[:i] + word[i + 1:]
    if op == "duplicate":
        return word[:i] + word[i] + word[i:]
    if op == "keyboard":
        ch = word[i].lower()
        if ch not in QWERTY_NEIGHBORS:
            return None
        return word[:i] + rng.choice(QWERTY_NEIGHBORS[ch]) + word[i + 1:]
    return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i:]


def homophone_word(word: str, rng: random.Random) -> str | None:
    cands = HOMOPHONE_TABLE.get(word.lower())
    if not cands:
        return None
    return rng.choice(cands)


_APPLY = {
    "homophone": homophone_word,
    "symbol": symbol_word,
    "typo": typo_word,
    "leet": leet_word,
}


# ---------------------------------------------------------------- 主类
class Obfuscator:
    def __init__(self, high_risk_words, intensity="medium", attack_types=ATTACK_TYPES, seed=42):
        if intensity not in INTENSITY_RATIO:
            raise ValueError(f"intensity 必须是 {list(INTENSITY_RATIO)} 之一")
        self.words = [w.lower() for w in high_risk_words]
        self.intensity = intensity
        self.attack_types = tuple(attack_types)
        if intensity == "low":       # low 只做"看起来最正常"的替换，避免一眼假
            subtle = tuple(t for t in self.attack_types if t in SUBTLE_TYPES)
            if subtle:
                self.attack_types = subtle
        self.rng = random.Random(seed)
        self._pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in self.words) + r")\b", re.IGNORECASE)

    # -- 找出句子里所有高危词的位置
    def find_targets(self, text: str):
        return [(m.start(), m.end(), m.group(0)) for m in self._pattern.finditer(text)]

    def _n_to_attack(self, n: int) -> int:
        if n <= 1:
            return n
        ratio = INTENSITY_RATIO[self.intensity]
        return max(1, min(n, round(n * ratio)))

    def _attack_word(self, word: str, banned=()):
        """对一个词试各种攻击类型，返回 (新词, 用到的类型列表)。"""
        types = [t for t in self.attack_types if t not in banned]
        self.rng.shuffle(types)
        for t in types:
            cand = _APPLY[t](word.lower(), self.rng)
            if cand and cand.lower() != word.lower():
                return cand, [t]
        return None, []

    def transform(self, text: str):
        """返回 (对抗文本, 编辑记录列表)。"""
        targets = self.find_targets(text)
        if not targets:
            return text, []

        picked = self.rng.sample(targets, self._n_to_attack(len(targets)))
        edits = []
        # 从后往前替换，保证前面 span 的偏移量不变
        for start, end, original in sorted(picked, key=lambda t: t[0], reverse=True):
            new_word, used_types = None, []
            for _ in range(INTENSITY_PASSES[self.intensity]):
                cand, ts = self._attack_word(new_word or original, banned=used_types)
                if not cand:
                    break
                new_word = cand
                used_types += ts
            if not new_word:
                continue
            new_word = _apply_case(original, new_word)
            text = text[:start] + new_word + text[end:]
            edits.append({"span": [start, end], "type": "+".join(used_types),
                          "from": original, "to": new_word})
        return text, edits

    def transform_batch(self, texts):
        return [self.transform(t) for t in texts]


def attack_corpus(texts, high_risk_words, intensity="medium", attack_types=ATTACK_TYPES, seed=42):
    obf = Obfuscator(high_risk_words, intensity=intensity, attack_types=attack_types, seed=seed)
    out = []
    for t in texts:
        adv, edits = obf.transform(t)
        out.append({"text": adv, "edits": edits, "changed": bool(edits)})
    return out
