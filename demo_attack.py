"""无需 PyTorch 的快速演示：看看 4 类攻击长什么样、覆盖率多少。

    python demo_attack.py
输出到 results/demo_attack_examples.txt
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from attack.rules import ATTACK_TYPES, Obfuscator  # noqa: E402
from config import DATA_DIR, HIGH_RISK_WORDS, RESULT_DIR  # noqa: E402
from data.preprocess import load_rows, normalize  # noqa: E402

DEMO = [
    "URGENT: Your WhatsApp account has been flagged. Verify your password now.",
    "Please transfer 500 to my bank account and confirm on WhatsApp.",
    "This is your bank fraud team. Transfer funds and verify on WhatsApp immediately.",
]


def main():
    lines = []
    lines.append("=" * 96)
    lines.append("P03 规则式攻击示例（4 类攻击 x 3 档强度，只改高危词）")
    lines.append("=" * 96)
    for attack in ATTACK_TYPES:
        lines.append(f"\n### 攻击类型: {attack}")
        for intensity in ("low", "medium", "high"):
            obf = Obfuscator(HIGH_RISK_WORDS, intensity=intensity, attack_types=(attack,), seed=7)
            for text in DEMO[:2]:
                adv, edits = obf.transform(text)
                lines.append(f"\n[{intensity}] {text}")
                lines.append(f"       -> {adv}")
                if edits:
                    lines.append("       edits: " + "; ".join(f"{e['from']}->{e['to']}" for e in edits))

    # 覆盖率统计：用真实样本，看多少条含高危词
    rows = load_rows(DATA_DIR / "sample_sms.csv", None, None)
    fraud = [normalize(r["text"]) for r in rows if r["label"] == 1]
    covered = Counter()
    for attack in ATTACK_TYPES:
        obf = Obfuscator(HIGH_RISK_WORDS, intensity="high", attack_types=(attack,), seed=11)
        changed = sum(1 for t in fraud if obf.transform(t)[1])
        covered[attack] = changed
    lines.append("\n" + "=" * 96)
    lines.append(f"覆盖统计（诈骗样本 {len(fraud)} 条，high 强度）")
    for k, v in covered.items():
        lines.append(f"  {k:<10} 可改写 {v}/{len(fraud)} = {v/len(fraud):.0%}")

    out = RESULT_DIR / "demo_attack_examples.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[ok] 已写入 {out}")


if __name__ == "__main__":
    main()
