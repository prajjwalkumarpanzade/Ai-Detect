"""Phase 7: how does accuracy depend on text length?

    python scripts/eval_length.py [--model models/detector]

Truncates test docs (and ELLIPSE non-native essays) to their first N words, at a
sentence boundary, and re-scores them. This supports the minimum-length cut-off.
Writes reports/length.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aidetect.highlight import detect  # noqa: E402
from aidetect.model import Detector  # noqa: E402
from aidetect.segment import split_sentences, word_count  # noqa: E402

LENGTHS = (30, 50, 80, 120, 200)
_DET: dict = {}


def _init(model_dir: str) -> None:
    d = Detector.load(model_dir)
    d.xgb.set_params(n_jobs=1)
    _DET["m"] = d


def truncate(text: str, n: int) -> str:
    out, words = [], 0
    for s in split_sentences(text):
        if words >= n:
            break
        out.append(s.text)
        words += word_count(s.text)
    return " ".join(out)


def _score(text: str) -> float:
    r = detect(text, min_words=0, model=_DET["m"])
    return r.overall if r.overall is not None else np.nan


def main(argv: list[str] | None = None) -> int:
    from sklearn.metrics import roc_auc_score

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "detector"))
    p.add_argument("--cap", type=int, default=400, help="docs per (source, label)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    docs = pd.read_parquet(ROOT / "data" / "processed" / "docs.parquet")
    test = docs[docs.split == "test"].sample(frac=1.0, random_state=a.seed).groupby(["source", "label"]).head(a.cap)
    ell = docs[docs.split == "bias_eval"].sample(a.cap, random_state=a.seed)
    base = pd.concat([test, ell])[["text", "label", "source"]].reset_index(drop=True)

    rows = []
    with Pool(a.workers, initializer=_init, initargs=(a.model,)) as pool:
        for n in (*LENGTHS, None):
            t0 = time.time()
            texts = base.text.tolist() if n is None else [truncate(t, n) for t in base.text]
            s = np.array(pool.map(_score, texts, chunksize=16))
            wc = np.array([word_count(t) for t in texts])
            df = base.assign(score=s)
            nat = df[df.source != "ellipse"]
            r = {"max words": "full" if n is None else n, "median words": int(np.median(wc))}
            r["ROC-AUC"] = roc_auc_score(nat.label, nat.score)
            r["native FPR@0.5"] = float((nat[nat.label == 0].score >= 0.5).mean())
            r["native FPR@0.8"] = float((nat[nat.label == 0].score > 0.8).mean())
            r["AI TPR@0.5"] = float((nat[nat.label == 1].score >= 0.5).mean())
            r["non-native FPR@0.5"] = float((df[df.source == "ellipse"].score >= 0.5).mean())
            rows.append(r)
            print(f"  {r['max words']}: done in {time.time() - t0:.0f}s", flush=True)

    res = pd.DataFrame(rows).set_index("max words")
    print(res.round(3).to_string())
    out = ROOT / "reports" / "length.md"
    out.write_text(
        "# Accuracy vs text length (document level, test split + ELLIPSE)\n\n"
        f"{len(test):,} test docs, {len(ell):,} non-native essays, each cut to its first N words at a sentence boundary.\n\n"
        + res.round(3).to_markdown() + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
