"""Check every lexicon rule against labelled data: does it fire more on AI than on human text?

    python scripts/validate_lexicon.py [--min-hits 5]

Uses train-split docs (HC3 + RAID) plus the social posts (human LinkedIn posts from
ShayanShamsi and generated AI posts, if present). For each rule it reports the hit rate
per 1,000 sentences in human and AI text and the AI/human ratio. Rules with
ratio <= 1 fire at least as often on humans. They should be removed or down-weighted.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aidetect.rules import RuleEngine  # noqa: E402
from aidetect.segment import split_sentences_normalized  # noqa: E402


def social_docs() -> pd.DataFrame:
    raw = ROOT / "data" / "raw" / "social"
    rows = []
    for f in raw.glob("shayan_*.parquet"):
        rows += [{"text": t, "label": 0, "source": "social"} for t in pd.read_parquet(f).output]
    gen = raw / "generated.jsonl"
    if gen.exists():
        with open(gen, encoding="utf-8") as fh:
            rows += [{"text": json.loads(l)["text"], "label": 1, "source": "social"} for l in fh]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-class", type=int, default=3000, help="docs per (source, label) from train")
    p.add_argument("--min-hits", type=int, default=5)
    a = p.parse_args(argv)

    docs = pd.read_parquet(ROOT / "data" / "processed" / "docs.parquet")
    tr = docs[docs.split == "train"].sample(frac=1.0, random_state=13).groupby(["source", "label"]).head(a.per_class)
    df = pd.concat([tr[["text", "label", "source"]], social_docs()], ignore_index=True)

    engine = RuleEngine()
    hits = {0: Counter(), 1: Counter()}
    n_sent = {0: 0, 1: 0}
    for text, label in zip(df.text, df.label):
        for s in split_sentences_normalized(text)[1]:
            n_sent[label] += 1
            for m in engine.find(s):
                hits[label][m.pattern] += 1

    rows = []
    for r in engine.rules:
        h, x = hits[0][r.pattern], hits[1][r.pattern]
        if h + x < a.min_hits:
            continue
        ph, px = 1000 * h / n_sent[0], 1000 * x / n_sent[1]
        rows.append({"pattern": r.pattern, "category": r.category, "weight": r.weight,
                     "human_per_1k": round(ph, 2), "ai_per_1k": round(px, 2),
                     "ai/human": round(px / ph, 2) if ph else float("inf")})
    res = pd.DataFrame(rows).sort_values("ai/human")
    print(f"sentences: human {n_sent[0]:,}, AI {n_sent[1]:,}; social docs: {(df.source == 'social').sum():,}")
    print(res.to_string(index=False))
    bad = res[res["ai/human"] <= 1.0]
    print(f"\n{len(bad)} rules fire at least as often on human text:", ", ".join(bad.pattern))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
