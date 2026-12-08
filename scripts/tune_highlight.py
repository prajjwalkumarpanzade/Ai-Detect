"""Phase 5: tune sentence smoothing and colour thresholds on the VAL split.

    python scripts/tune_highlight.py [--model models/detector]

Builds documents of three kinds from val docs of the same source:
  pure human, pure AI, and mixed (human sentences then AI sentences, or the reverse).
Each sentence is scored once by the model; smoothing kernels are then compared offline:
  - sentence ROC-AUC on mixed docs (does smoothing blur the human/AI boundary?)
  - accuracy on sentences next to the boundary
  - sentence false-positive rate on pure human docs at each colour threshold
Writes reports/highlight_tuning.md.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aidetect.highlight import smooth  # noqa: E402
from aidetect.model import Detector  # noqa: E402
from aidetect.rules import RuleEngine  # noqa: E402
from aidetect.segment import split_sentences_normalized  # noqa: E402

KERNELS = {
    "none": (1.0,),
    "0.15/0.7/0.15": (0.15, 0.7, 0.15),
    "0.25/0.5/0.25 (v0)": (0.25, 0.5, 0.25),
    "0.33/0.33/0.33": (1 / 3, 1 / 3, 1 / 3),
    "5-wide": (0.1, 0.2, 0.4, 0.2, 0.1),
}
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8)
MAX_PART = 6


def sents(text: str) -> list[str]:
    return split_sentences_normalized(text)[1]


def main(argv: list[str] | None = None) -> int:
    from sklearn.metrics import roc_auc_score

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "detector"))
    p.add_argument("--n", type=int, default=150, help="docs of each kind per source")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)
    rng = random.Random(a.seed)

    det = Detector.load(a.model)
    engine = RuleEngine()
    docs = pd.read_parquet(ROOT / "data" / "processed" / "docs.parquet")
    val = docs[docs.split == "val"]

    built = []  # (kind, sentences, labels)
    for src, g in val.groupby("source"):
        hu = g[g.label == 0].sample(frac=1.0, random_state=a.seed).text.tolist()
        ai = g[g.label == 1].sample(frac=1.0, random_state=a.seed).text.tolist()
        for i in range(a.n):
            h, x = sents(hu[i])[:MAX_PART * 2], sents(ai[i])[:MAX_PART * 2]
            built.append(("human", h, [0] * len(h)))
            built.append(("ai", x, [1] * len(x)))
            h2, x2 = sents(hu[a.n + i])[:MAX_PART], sents(ai[a.n + i])[:MAX_PART]
            if rng.random() < 0.5:
                built.append(("mixed", h2 + x2, [0] * len(h2) + [1] * len(x2)))
            else:
                built.append(("mixed", x2 + h2, [1] * len(x2) + [0] * len(h2)))
    built = [b for b in built if len(b[1]) >= 2]
    print(f"scoring {len(built):,} docs")
    raw = [np.asarray(det.predict_doc(s, engine)[0], dtype=float) for _, s, _ in built]

    rows = []
    for kname, kern in KERNELS.items():
        sm = [np.asarray(smooth(list(r), kern)) for r in raw]
        y_mix = np.concatenate([np.array(l) for (k, _, l) in built if k == "mixed"])
        s_mix = np.concatenate([s for (k, _, _), s in zip(built, sm) if k == "mixed"])
        # sentences adjacent to the human/AI boundary
        yb, sb = [], []
        for (k, _, l), s in zip(built, sm):
            if k != "mixed":
                continue
            b = next(i for i in range(1, len(l)) if l[i] != l[i - 1])
            for i in (b - 1, b):
                yb.append(l[i])
                sb.append(s[i])
        yb, sb = np.array(yb), np.array(sb)
        s_hu = np.concatenate([s for (k, _, _), s in zip(built, sm) if k == "human"])
        s_ai = np.concatenate([s for (k, _, _), s in zip(built, sm) if k == "ai"])
        r = {
            "kernel": kname,
            "mixed AUC": roc_auc_score(y_mix, s_mix),
            "boundary acc@0.5": float(((sb >= 0.5) == yb).mean()),
            "pure AUC": roc_auc_score(np.r_[np.zeros(len(s_hu)), np.ones(len(s_ai))], np.r_[s_hu, s_ai]),
        }
        for t in THRESHOLDS:
            r[f"human FPR@{t}"] = float((s_hu >= t).mean())
            r[f"AI TPR@{t}"] = float((s_ai >= t).mean())
        rows.append(r)
    res = pd.DataFrame(rows).set_index("kernel")
    print(res.round(3).T.to_string())

    out = ROOT / "reports" / "highlight_tuning.md"
    out.parent.mkdir(exist_ok=True)
    kinds = pd.Series([k for k, _, _ in built]).value_counts().to_dict()
    out.write_text(
        "# Highlight tuning (val split, sentence level)\n\n"
        f"Docs: {kinds}. Mixed docs hold up to {MAX_PART} human + {MAX_PART} AI sentences from the same source.\n\n"
        + res.round(3).T.to_markdown() + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
