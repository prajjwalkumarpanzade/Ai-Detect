"""Phase 4: train the calibrated sentence-level detector.

    python scripts/train_model.py                                  # -> models/detector-full
    python scripts/train_model.py --exclude-bias-features          # -> models/detector-nobias

Data:  train split -> TF-IDF LR (out-of-fold) + XGBoost
       val split   -> early stopping + isotonic calibration (CalibratedClassifierCV)
       test / test_ood_generator / robustness / bias_eval are untouched (scripts/evaluate.py)

Training examples are sentences with their 3-sentence window; each inherits its
document's label. Up to --max-windows centres are sampled per document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aidetect.model import BIAS_RISK_FEATURES, Detector, doc_examples  # noqa: E402
from aidetect.ngram_lm import KNTrigramLM  # noqa: E402
from aidetect.rules import RuleEngine  # noqa: E402
from aidetect.segment import split_sentences_normalized  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
META_COLS = ["doc_id", "label", "source", "generator", "group", "window_text"]

_ENGINE = _LM = None
_MAX_WINDOWS = 4
# Rare sources contribute every sentence instead of a 4-sentence sample.
SMALL_SOURCES = {"social"}


def _init(lm_path: str, max_windows: int) -> None:
    global _ENGINE, _LM, _MAX_WINDOWS
    _ENGINE = RuleEngine()
    _LM = KNTrigramLM.load(lm_path)
    _MAX_WINDOWS = max_windows


def _process(row: tuple) -> list[dict]:
    doc_id, text, label, source, generator, group = row
    # Same normalisation + splitting as inference (aidetect.highlight.detect).
    sents = split_sentences_normalized(text)[1]
    if not sents:
        return []
    rng = random.Random(int(hashlib.md5(doc_id.encode()).hexdigest(), 16))
    k = len(sents) if source in SMALL_SOURCES else min(_MAX_WINDOWS, len(sents))
    centers = sorted(rng.sample(range(len(sents)), k))
    ex = doc_examples(sents, _ENGINE, _LM, centers)
    return [
        {**f, "doc_id": doc_id, "label": label, "source": source, "generator": generator,
         "group": group, "window_text": t}
        for f, t in zip(ex.features, ex.window_texts)
    ]


def build_windows(docs: pd.DataFrame, split: str, cap: int, max_windows: int,
                  lm_path: Path, workers: int, seed: int, rebuild: bool) -> pd.DataFrame:
    cache = PROCESSED / f"windows_{split}_c{cap}_w{max_windows}.parquet"
    if cache.exists() and not rebuild:
        print(f"  cached {cache.name}")
        return pd.read_parquet(cache)
    d = docs[docs.split == split].sample(frac=1.0, random_state=seed)
    d = d.groupby(["source", "label"]).head(cap)
    rows = list(d[["doc_id", "text", "label", "source", "generator", "group"]].itertuples(index=False, name=None))
    t0 = time.time()
    out: list[dict] = []
    with Pool(workers, initializer=_init, initargs=(str(lm_path), max_windows)) as pool:
        for i, res in enumerate(pool.imap_unordered(_process, rows, chunksize=64), 1):
            out.extend(res)
            if i % 2000 == 0:
                print(f"  {split}: {i:,}/{len(rows):,} docs ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(cache, index=False)
    print(f"  {split}: {len(rows):,} docs -> {len(df):,} windows in {time.time() - t0:.0f}s")
    return df


def make_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100_000,
                        sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=2.0, solver="liblinear", max_iter=1000),
    )


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def main(argv: list[str] | None = None) -> int:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from xgboost import XGBClassifier

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=None)
    p.add_argument("--exclude-bias-features", action="store_true",
                   help=f"drop {sorted(BIAS_RISK_FEATURES)}")
    p.add_argument("--cap-docs", type=int, default=5000, help="max docs per (source, label) per split")
    p.add_argument("--max-windows", type=int, default=4, help="sampled sentences per doc")
    p.add_argument("--lm", default=str(ROOT / "models" / "kn3_human.json.gz"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--social-weight", type=float, default=4.0,
                   help="sample weight for the small 'social' source in TF-IDF and XGBoost")
    a = p.parse_args(argv)
    name = a.name or ("detector-nobias" if a.exclude_bias_features else "detector-full")
    out_dir = ROOT / "models" / name

    docs = pd.read_parquet(PROCESSED / "docs.parquet")
    print("Building window features")
    tr = build_windows(docs, "train", a.cap_docs, a.max_windows, Path(a.lm), a.workers, a.seed, a.rebuild_cache)
    va = build_windows(docs, "val", a.cap_docs, a.max_windows, Path(a.lm), a.workers, a.seed, a.rebuild_cache)
    ytr, yva = tr.label.to_numpy(), va.label.to_numpy()
    wtr = np.where(tr.source.isin(SMALL_SOURCES), a.social_weight, 1.0)
    wva = np.where(va.source.isin(SMALL_SOURCES), a.social_weight, 1.0)
    print("  windows by source/label:", tr.groupby(["source", "label"]).size().to_dict())

    print("TF-IDF + LR (5-fold out-of-fold on train, grouped by topic)")
    t0 = time.time()
    oof = np.zeros(len(tr))
    lr_w = {"logisticregression__sample_weight": None}
    for k, (i_tr, i_te) in enumerate(GroupKFold(n_splits=5).split(tr, ytr, tr.group)):
        lr_w["logisticregression__sample_weight"] = wtr[i_tr]
        m = make_tfidf().fit(tr.window_text.iloc[i_tr], ytr[i_tr], **lr_w)
        oof[i_te] = m.predict_proba(tr.window_text.iloc[i_te])[:, 1]
        print(f"  fold {k + 1}: auc {roc_auc_score(ytr[i_te], oof[i_te]):.3f}", flush=True)
    tfidf = make_tfidf().fit(tr.window_text, ytr, logisticregression__sample_weight=wtr)
    tf_va = tfidf.predict_proba(va.window_text)[:, 1]
    print(f"  done in {time.time() - t0:.0f}s; OOF auc {roc_auc_score(ytr, oof):.3f}, val auc {roc_auc_score(yva, tf_va):.3f}")

    feature_names = [c for c in tr.columns if c not in META_COLS] + ["tfidf_lr"]
    if a.exclude_bias_features:
        feature_names = [c for c in feature_names if c not in BIAS_RISK_FEATURES]
    Xtr = tr.assign(tfidf_lr=oof)[feature_names].astype("float32")
    Xva = va.assign(tfidf_lr=tf_va)[feature_names].astype("float32")
    print(f"XGBoost on {len(feature_names)} features, {len(Xtr):,} train / {len(Xva):,} val windows")

    xgb = XGBClassifier(
        n_estimators=800, learning_rate=0.05, max_depth=6, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8,
        eval_metric="logloss", early_stopping_rounds=50, random_state=a.seed,
    )
    xgb.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], sample_weight_eval_set=[wva], verbose=False)
    raw_va = xgb.predict_proba(Xva)[:, 1]
    print(f"  best iteration {xgb.best_iteration}; val auc {roc_auc_score(yva, raw_va):.3f}")

    cal = CalibratedClassifierCV(FrozenEstimator(xgb), method="isotonic").fit(Xva, yva)
    cal_va = cal.predict_proba(Xva)[:, 1]
    for src in sorted(va.source.unique()):
        msk = (va.source == src).to_numpy()
        if len(set(yva[msk])) == 2:
            print(f"  val window auc [{src}]: {roc_auc_score(yva[msk], cal_va[msk]):.3f} ({msk.sum():,} windows)")
    metrics = {
        "val_window_auc_tfidf": roc_auc_score(yva, tf_va),
        "val_window_auc_xgb": roc_auc_score(yva, raw_va),
        "val_brier_raw": brier_score_loss(yva, raw_va),
        "val_brier_calibrated": brier_score_loss(yva, cal_va),
        "val_ece_raw": ece(yva, raw_va),
        "val_ece_calibrated": ece(yva, cal_va),
    }
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    print("Top features by gain:\n" + imp.head(12).round(1).to_string())

    meta = {
        "name": name,
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "feature_names": feature_names,
        "excluded_bias_features": a.exclude_bias_features,
        "train_windows": int(len(Xtr)),
        "val_windows": int(len(Xva)),
        "train_sources": tr.groupby(["source", "label"]).size().rename(lambda x: str(x)).to_dict(),
        "best_iteration": int(xgb.best_iteration),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "feature_gain": {k: round(float(v), 2) for k, v in imp.items()},
    }
    meta["train_sources"] = {str(k): int(v) for k, v in meta["train_sources"].items()}
    det = Detector(xgb, cal, tfidf, feature_names, Xtr.median().to_dict(),
                   lm=KNTrigramLM.load(a.lm), meta=meta)
    det.save(out_dir)
    print(f"saved {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
