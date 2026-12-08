"""Train the KN trigram LM on HUMAN text from the dedicated `lm` split.

    python scripts/train_lm.py                       # -> models/kn3_human.json.gz
    python scripts/train_lm.py --max-tokens 3000000

Only `split == "lm"` and `label == 0` are used. The classifier's train/val/test
docs are never seen by the LM; otherwise their perplexity would be artificially
low (memorisation), which looks like a "human" signal but is leakage.
ELLIPSE (non-native) is evaluation-only and never used.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aidetect.ngram_lm import KNTrigramLM  # noqa: E402
from aidetect.segment import split_sentences_normalized  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", default=str(ROOT / "data" / "processed" / "docs.parquet"))
    p.add_argument("--out", default=str(ROOT / "models" / "kn3_human.json.gz"))
    p.add_argument("--max-tokens", type=int, default=4_000_000, help="memory cap (~150 B per trigram)")
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    df = pd.read_parquet(a.docs, columns=["text", "label", "split", "source"])
    human = df[(df.split == "lm") & (df.label == 0) & (df.source != "ellipse")]
    human = human.sample(frac=1.0, random_state=a.seed)

    sentences: list[str] = []
    tokens = 0
    for text in human.text:
        for s in split_sentences_normalized(text)[1]:
            sentences.append(s)
            tokens += len(s.split())
        if tokens >= a.max_tokens:
            break
    print(f"training on {len(sentences):,} sentences / ~{tokens:,} tokens "
          f"from {human.source.value_counts().to_dict()}")

    t0 = time.time()
    lm = KNTrigramLM(min_count=a.min_count).train(sentences)
    print(f"trained in {time.time() - t0:.0f}s: vocab {len(lm.vocab):,}, trigrams {len(lm.tri):,}, "
          f"D3={lm.d3:.2f} D2={lm.d2:.2f} D1={lm.d1:.2f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lm.save(out)
    print(f"saved {out} ({out.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
