"""Phase 1: normalise raw datasets into one document table.

Output: data/processed/docs.parquet with columns
    doc_id, text, label (0 human / 1 AI), source, domain, generator, attack, group, split

Splits
  train / val / test   hash of `group` (question, title or prompt): a topic never
                       crosses splits, so no essay-level or topic leakage
  lm                   topics reserved for training the n-gram LM (human docs only)
  test_ood_generator   AI docs from HOLDOUT_GENERATORS (never trained on)
  robustness           RAID adversarial-attack sample (paraphrase, homoglyph, ...)
  bias_eval            ELLIPSE non-native human essays (FPR only; never trained on)

Source "social": real LinkedIn posts (human) paired with LLM posts generated from
the same prompts (scripts/generate_posts.py), split by prompt like everything else.

Run after scripts/download_data.py. Missing sources are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

COLS = ["doc_id", "text", "label", "source", "domain", "generator", "attack", "group"]
# Generators kept out of training entirely, to measure generalisation to unseen models.
HOLDOUT_GENERATORS = {"gpt4", "mistral-chat", "cohere-chat"}
MIN_WORDS = 50


_DETOK = [
    (re.compile(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", re.I), r"\1"),
    (re.compile(r" ([,.;:!?%)\]])"), r"\1"),
    (re.compile(r"([(\[$]) "), r"\1"),
    (re.compile(r'" ([^"]*?) "'), r'"\1"'),
    (re.compile(r" {2,}"), " "),
]


def detokenize(text: str) -> str:
    """Undo PTB-style tokenisation ("Should n't" -> "Shouldn't", "end ." -> "end.").

    HC3 human answers are pre-tokenised but ChatGPT answers are not; without this a
    classifier learns the spacing artefact instead of writing style.
    """
    for rx, rep in _DETOK:
        text = rx.sub(rep, text)
    return text.strip()


def _hash_split(key: str) -> str:
    """test 20% / val 10% / lm 20% / train 50%, by topic group.

    `lm` is reserved for training the n-gram LM. Its human docs must never be
    scored for perplexity features, or the LM's memorisation of its own training
    text makes human text look low-perplexity (leakage).
    """
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 10
    return "test" if h < 2 else "val" if h == 2 else "lm" if h < 5 else "train"


# ---------------------------------------------------------------- sources
def load_hc3() -> pd.DataFrame:
    path = RAW / "hc3" / "all.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            q = str(r.get("question", ""))
            domain = str(r.get("source", "hc3"))
            for j, t in enumerate(r.get("human_answers") or []):
                rows.append((f"hc3-{i}-h{j}", detokenize(t), 0, "hc3", domain, "human", "none", f"hc3:{q}"))
            for j, t in enumerate(r.get("chatgpt_answers") or []):
                rows.append((f"hc3-{i}-a{j}", detokenize(t), 1, "hc3", domain, "chatgpt", "none", f"hc3:{q}"))
    return pd.DataFrame(rows, columns=COLS)


def load_raid(cap_ai: int, cap_human: int, cap_attack: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    shards = sorted((RAW / "raid").glob("train-*.parquet"))
    if not shards:
        return pd.DataFrame(columns=COLS), pd.DataFrame(columns=COLS)
    cols = ["id", "model", "decoding", "repetition_penalty", "attack", "domain", "title", "generation"]
    clean, attacked = [], []
    for s in shards:
        t = pq.read_table(s, columns=cols)
        is_none = pc.equal(t["attack"], "none")
        clean.append(t.filter(is_none).to_pandas())
        # Keep a thin random slice of attacked rows per shard to bound memory.
        att = t.filter(pc.invert(is_none)).to_pandas()
        attacked.append(att.sample(frac=min(1.0, 0.05), random_state=seed))
        print(f"  {s.name}: {len(clean[-1]):,} clean, {len(att):,} attacked")
        del t

    def norm(df: pd.DataFrame, attack_col: bool) -> pd.DataFrame:
        return pd.DataFrame({
            "doc_id": "raid-" + df["id"].astype(str),
            "text": df["generation"],
            "label": (df["model"] != "human").astype(int),
            "source": "raid",
            "domain": df["domain"],
            "generator": df["model"],
            "attack": df["attack"] if attack_col else "none",
            "group": "raid:" + df["title"].astype(str),
        })

    def cap(df: pd.DataFrame, keys: list[str], n: int) -> pd.DataFrame:
        """Random sample of at most n rows per group (shuffle, then head)."""
        df = df.sample(frac=1.0, random_state=seed)
        return df.groupby(keys, dropna=False).head(n)

    c = pd.concat(clean, ignore_index=True)
    human = cap(c[c["model"] == "human"], ["domain"], cap_human)
    ai = cap(c[c["model"] != "human"], ["model", "domain", "decoding", "repetition_penalty"], cap_ai)
    a = cap(pd.concat(attacked, ignore_index=True), ["attack", "domain"], cap_attack)
    return norm(pd.concat([human, ai]), False), norm(a, True)


def load_ellipse() -> pd.DataFrame:
    path = RAW / "ellipse" / "ELLIPSE_Final_github_train.csv"
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path)
    text_col = next(c for c in ("full_text", "text", "Text", "essay") if c in df.columns)
    id_col = next((c for c in ("text_id_kaggle", "text_id", "Filename", "id") if c in df.columns), None)
    ids = df[id_col].astype(str) if id_col else pd.Series(range(len(df))).astype(str)
    prompt = df["prompt"].astype(str) if "prompt" in df.columns else "ellipse"
    return pd.DataFrame({
        "doc_id": "ellipse-" + ids,
        "text": df[text_col],
        "label": 0,
        "source": "ellipse",
        "domain": "ell_essay",
        "generator": "human",
        "attack": "none",
        "group": "ellipse:" + prompt,
    })


def load_daigt() -> pd.DataFrame:
    files = sorted((RAW / "kaggle" / "daigt-v2-train-dataset").glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(files[0])
    gen = df["source"].astype(str) if "source" in df.columns else "unknown"
    prompt = df["prompt_name"].astype(str) if "prompt_name" in df.columns else "daigt"
    return pd.DataFrame({
        "doc_id": "daigt-" + pd.Series(range(len(df))).astype(str),
        "text": df["text"],
        "label": df["label"].astype(int),
        "source": "daigt",
        "domain": "student_essay",
        "generator": gen.where(df["label"] == 1, "human"),
        "attack": "none",
        "group": "daigt:" + prompt,
    })


def load_social() -> pd.DataFrame:
    """LinkedIn-style posts. Human: ShayanShamsi/prompt_to_linkedin_post outputs (real posts).
    AI: scripts/generate_posts.py outputs for the SAME prompts. A shared group puts each
    human/AI pair in the same split."""
    raw = RAW / "social"
    rows = []
    for split in ("train", "validation"):
        p = raw / f"shayan_{split}.parquet"
        if not p.exists():
            continue
        for i, t in enumerate(pd.read_parquet(p).output):
            pid = f"shayan-{split}-{i}"
            rows.append((f"social-{pid}-h", t, 0, "social", "linkedin", "human", "none", f"social:{pid}"))
    gen = raw / "generated.jsonl"
    if gen.exists():
        with open(gen, encoding="utf-8") as f:
            for r in map(json.loads, f):
                rows.append((f"social-{r['prompt_id']}-{r['model']}", r["text"], 1, "social", "linkedin",
                             r["model"], "none", f"social:{r['prompt_id']}"))
    return pd.DataFrame(rows, columns=COLS)


def load_kaggle_comp() -> pd.DataFrame:
    path = RAW / "kaggle" / "llm-detect-ai-generated-text" / "train_essays.csv"
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path)
    return pd.DataFrame({
        "doc_id": "kcomp-" + df["id"].astype(str),
        "text": df["text"],
        "label": df["generated"].astype(int),
        "source": "kaggle_comp",
        "domain": "student_essay",
        "generator": df["generated"].map({0: "human", 1: "unknown"}),
        "attack": "none",
        "group": "daigt:prompt" + df["prompt_id"].astype(str),
    })


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raid-cap-ai", type=int, default=150, help="per (model, domain, decoding, rep_penalty)")
    p.add_argument("--raid-cap-human", type=int, default=3000, help="per domain")
    p.add_argument("--raid-cap-attack", type=int, default=150, help="per (attack, domain)")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    print("HC3");          hc3 = load_hc3()
    print("RAID");         raid, raid_att = load_raid(a.raid_cap_ai, a.raid_cap_human, a.raid_cap_attack, a.seed)
    print("ELLIPSE");      ell = load_ellipse()
    print("DAIGT");        daigt = load_daigt()
    print("Kaggle comp");  kcomp = load_kaggle_comp()
    print("Social posts"); social = load_social()

    main_df = pd.concat([hc3, raid, daigt, kcomp, social], ignore_index=True)
    main_df["split"] = main_df["group"].map(_hash_split)
    ood = (main_df["label"] == 1) & main_df["generator"].isin(HOLDOUT_GENERATORS)
    main_df.loc[ood, "split"] = "test_ood_generator"
    raid_att = raid_att.assign(split="robustness")
    ell = ell.assign(split="bias_eval")

    df = pd.concat([main_df, raid_att, ell], ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    n_words = df["text"].str.split().str.len()
    before = len(df)
    # Social posts are short by nature; keep them down to 30 words.
    min_words = np.where(df["source"] == "social", 30, MIN_WORDS)
    df = df[n_words >= min_words].drop_duplicates(subset="text").reset_index(drop=True)
    print(f"dropped {before - len(df):,} short (<{MIN_WORDS} words) or duplicate docs")

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "docs.parquet", index=False)

    summary = df.groupby(["split", "source", "label"]).size().unstack("label", fill_value=0)
    summary.columns = [f"label_{c}" for c in summary.columns]
    print(summary.to_string())
    (OUT / "summary.txt").write_text(summary.to_string() + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'docs.parquet'} ({len(df):,} docs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
