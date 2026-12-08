"""Phase 4: benchmark detectors on the untouched splits, at document level.

    python scripts/evaluate.py --models models/detector-full models/detector-nobias

Every system scores whole documents through the real pipeline (aidetect.highlight.detect:
per-sentence scores -> smoothing -> length-weighted overall). Systems compared:
  heuristic        hand-weighted rules + stylometry (v0)
  tfidf-lr         char n-gram TF-IDF + logistic regression only (baseline; from the first model bundle)
  <model dirs>     calibrated XGBoost detectors

Sets:
  test                 held-out topics, HC3 + RAID (human and AI)
  test_ood_generator   AI text from generators never seen in training (gpt4, mistral-chat, cohere-chat)
  robustness           RAID adversarial attacks (paraphrase, homoglyph, synonym, ...)
  bias_eval            ELLIPSE essays by non-native writers (all human)

The headline metric is the false-positive rate (human flagged as AI).
Writes reports/benchmark.json and reports/benchmark.md.
"""

from __future__ import annotations

import argparse
import json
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

THRESHOLDS = (0.4, 0.5, 0.7, 0.8)
_SYSTEMS: dict = {}


def _init(model_dirs: list[str]) -> None:
    _SYSTEMS["heuristic"] = None
    for i, d in enumerate(model_dirs):
        det = Detector.load(d)
        det.xgb.set_params(n_jobs=1)
        if i == 0:
            _SYSTEMS["tfidf-lr"] = Detector.load(d, mode="tfidf")
        _SYSTEMS[det.meta.get("name", Path(d).name)] = det


def _score(text: str) -> dict[str, float]:
    out = {}
    for name, model in _SYSTEMS.items():
        r = detect(text, min_words=0, model=model)
        out[name] = r.overall if r.overall is not None else np.nan
    return out


def score_all(df: pd.DataFrame, model_dirs: list[str], workers: int) -> pd.DataFrame:
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(model_dirs,)) as pool:
        res = pool.map(_score, df.text.tolist(), chunksize=16)
    print(f"  scored {len(df):,} docs in {time.time() - t0:.0f}s", flush=True)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(res)], axis=1)


def _rates(y: np.ndarray, s: np.ndarray) -> dict:
    from sklearn.metrics import f1_score, roc_auc_score

    r: dict = {"n": int(len(y))}
    if len(set(y)) == 2:
        r["roc_auc"] = roc_auc_score(y, s)
        r["f1@0.5"] = f1_score(y, s >= 0.5)
        thr = np.quantile(s[y == 0], 0.99)  # threshold giving 1% FPR on these humans
        r["tpr@fpr1%"] = float((s[y == 1] > thr).mean())
    for t in THRESHOLDS:
        if (y == 0).any():
            r[f"fpr@{t}"] = float((s[y == 0] >= t).mean())
        if (y == 1).any():
            r[f"tpr@{t}"] = float((s[y == 1] >= t).mean())
    return r


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=[str(ROOT / "models" / "detector-full")])
    p.add_argument("--cap", type=int, default=1000, help="docs per (source, label) in test")
    p.add_argument("--cap-ood", type=int, default=1000)
    p.add_argument("--cap-attack", type=int, default=100, help="docs per attack type")
    p.add_argument("--cap-bias", type=int, default=2000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    docs = pd.read_parquet(ROOT / "data" / "processed" / "docs.parquet")
    rnd = dict(frac=1.0, random_state=a.seed)
    sets = {
        "test": docs[docs.split == "test"].sample(**rnd).groupby(["source", "label"]).head(a.cap),
        "ood": docs[docs.split == "test_ood_generator"].sample(**rnd).head(a.cap_ood),
        "robustness": docs[(docs.split == "robustness") & (docs.label == 1)].sample(**rnd)
        .groupby("attack").head(a.cap_attack),
        "bias": docs[docs.split == "bias_eval"].sample(**rnd).head(a.cap_bias),
    }
    scored = {}
    for k, df in sets.items():
        print(f"Scoring {k} ({len(df):,} docs)")
        scored[k] = score_all(df, a.models, a.workers)
    systems = [c for c in scored["test"].columns if c not in docs.columns]

    test, ood, rob, bias = scored["test"], scored["ood"], scored["robustness"], scored["bias"]
    humans = test[test.label == 0]
    report: dict = {"systems": systems, "results": {}}
    for s in systems:
        R: dict = {}
        R["test_all"] = _rates(test.label.to_numpy(), test[s].to_numpy())
        for src, g in test.groupby("source"):
            R[f"test_{src}"] = _rates(g.label.to_numpy(), g[s].to_numpy())
        # Unseen generators, against the same human test docs.
        mix = pd.concat([humans, ood])
        R["ood_generators"] = _rates(mix.label.to_numpy(), mix[s].to_numpy())
        R["ood_by_generator"] = {g: float((d[s] >= 0.5).mean()) for g, d in ood.groupby("generator")}
        R["robustness_tpr@0.5"] = {k: float((d[s] >= 0.5).mean()) for k, d in rob.groupby("attack")}
        # Non-native humans: FPR at fixed thresholds, and at the 1%-FPR threshold of native humans.
        thr = float(np.quantile(humans[s], 0.99))
        R["bias_nonnative"] = {
            **_rates(np.zeros(len(bias), int), bias[s].to_numpy()),
            "fpr@native_1%_threshold": float((bias[s] > thr).mean()),
        }
        R["native_humans"] = _rates(np.zeros(len(humans), int), humans[s].to_numpy())
        report["results"][s] = R

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    md = render_markdown(report, {k: len(v) for k, v in scored.items()})
    (out / "benchmark.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _f(x) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def render_markdown(rep: dict, sizes: dict) -> str:
    S, R = rep["systems"], rep["results"]
    srcs = sorted(k[5:] for k in R[S[0]] if k.startswith("test_") and k != "test_all")
    L = ["# Benchmark (document level)", "",
         f"Docs: test {sizes['test']:,} · unseen generators {sizes['ood']:,} · attacks {sizes['robustness']:,} · "
         f"non-native humans {sizes['bias']:,}. Scores are the length-weighted mean of smoothed sentence scores.", "",
         "## Held-out test topics", "",
         "| system | ROC-AUC all | " + " | ".join(f"AUC {x}" for x in srcs)
         + " | F1@0.5 | TPR @ 1% FPR | FPR@0.5 | TPR@0.5 | FPR@0.7 |",
         "|---|---|" + "---|" * len(srcs) + "---|---|---|---|---|"]
    for s in S:
        t = R[s]["test_all"]
        L.append(f"| {s} | {_f(t.get('roc_auc'))} | "
                 + " | ".join(_f(R[s][f"test_{x}"].get("roc_auc")) for x in srcs)
                 + f" | {_f(t.get('f1@0.5'))} | {_f(t.get('tpr@fpr1%'))} | "
                 f"{_f(t.get('fpr@0.5'))} | {_f(t.get('tpr@0.5'))} | {_f(t.get('fpr@0.7'))} |")
    if "social" in srcs:
        L += ["", "## Social posts (LinkedIn-style)", "",
              "| system | ROC-AUC | human FPR@0.5 | human FPR@0.8 | AI TPR@0.5 | AI TPR@0.8 |", "|---|---|---|---|---|---|"]
        for s in S:
            t = R[s]["test_social"]
            L.append(f"| {s} | {_f(t.get('roc_auc'))} | {_f(t.get('fpr@0.5'))} | {_f(t.get('fpr@0.8'))} | "
                     f"{_f(t.get('tpr@0.5'))} | {_f(t.get('tpr@0.8'))} |")
    L += ["", "## False positives on humans (lower is better)", "",
          "| system | native FPR@0.5 | non-native FPR@0.5 | native FPR@0.7 | non-native FPR@0.7 | non-native FPR @ native-1% threshold |",
          "|---|---|---|---|---|---|"]
    for s in S:
        n, b = R[s]["native_humans"], R[s]["bias_nonnative"]
        L.append(f"| {s} | {_f(n['fpr@0.5'])} | {_f(b['fpr@0.5'])} | {_f(n['fpr@0.7'])} | {_f(b['fpr@0.7'])} | "
                 f"{_f(b['fpr@native_1%_threshold'])} |")
    gens = sorted(next(iter(R.values()))["ood_by_generator"])
    L += ["", "## Unseen generators (never in training)", "",
          "| system | ROC-AUC vs test humans | " + " | ".join(f"TPR@0.5 {g}" for g in gens) + " |",
          "|---|---|" + "---|" * len(gens)]
    for s in S:
        o = R[s]
        L.append(f"| {s} | {_f(o['ood_generators'].get('roc_auc'))} | "
                 + " | ".join(_f(o["ood_by_generator"][g]) for g in gens) + " |")
    atts = sorted(next(iter(R.values()))["robustness_tpr@0.5"])
    L += ["", "## Adversarial attacks: AI text still detected (TPR@0.5)", "",
          "| attack | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for k in atts:
        L.append(f"| {k} | " + " | ".join(_f(R[s]["robustness_tpr@0.5"][k]) for s in S) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
