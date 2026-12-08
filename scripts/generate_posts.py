"""Generate AI LinkedIn-style posts from the same prompts as the human posts.

    python scripts/generate_posts.py --models llama3.2:3b qwen2.5-coder:latest
    python scripts/generate_posts.py --provider openai --base-url https://api.openai.com/v1 --models gpt-4o-mini

Human side: ShayanShamsi/prompt_to_linkedin_post. These are real LinkedIn posts with
prompts written backwards from them. Each prompt is sent to one generator
(round-robin over --models) in one of two styles:
  plain  - the prompt as given
  viral  - a "LinkedIn creator" system prompt: hook line, short paragraphs, arrow
           bullets, a question, a call to action, hashtags (the 2025-era template)
Output is appended to data/raw/social/generated.jsonl and the run is resumable.

Providers: `ollama` (local, default) or `openai` (any OpenAI-compatible endpoint;
the key is read from $LLM_API_KEY). Prompts and outputs stay on this machine
unless you choose a remote provider.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "social"
OUT = RAW / "generated.jsonl"

SYSTEM = {
    "plain": "You write LinkedIn posts. Reply with the post text only.",
    "viral": (
        "You are a top LinkedIn creator. Write the post in the style that performs best on LinkedIn: "
        "a bold one-line hook, very short paragraphs, a few arrow (→) bullet points, a rhetorical question, "
        "a personal angle, a call to action inviting comments or DMs, and 3-5 hashtags at the end. "
        "Reply with the post text only."
    ),
}


def load_prompts() -> pd.DataFrame:
    parts = []
    for split in ("train", "validation"):
        p = RAW / f"shayan_{split}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p).assign(orig_split=split))
    df = pd.concat(parts, ignore_index=True)
    df["prompt_id"] = [f"shayan-{s}-{i}" for s, i in zip(df.orig_split, df.groupby("orig_split").cumcount())]
    return df


def call_ollama(model: str, system: str, prompt: str, temperature: float, host: str) -> str:
    body = {"model": model, "system": system, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_predict": 450}}
    req = urllib.request.Request(f"{host}/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["response"]


def call_openai(model: str, system: str, prompt: str, temperature: float, base_url: str) -> str:
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("set LLM_API_KEY for --provider openai")
    body = {"model": model, "temperature": temperature, "max_tokens": 600,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["llama3.2:3b", "qwen2.5-coder:latest"])
    p.add_argument("--provider", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--host", default="http://127.0.0.1:11434", help="ollama host")
    p.add_argument("--base-url", default="https://api.openai.com/v1", help="OpenAI-compatible base URL")
    p.add_argument("--limit", type=int, default=0, help="stop after N new posts (0 = all)")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    prompts = load_prompts()
    done = set()
    if OUT.exists():
        with open(OUT, encoding="utf-8") as f:
            done = {(r["prompt_id"], r["model"]) for r in map(json.loads, f)}
    rng = random.Random(a.seed)
    todo = []
    for i, row in prompts.iterrows():
        model = a.models[i % len(a.models)]
        style = "viral" if rng.random() < 0.5 else "plain"
        if (row.prompt_id, model) not in done:
            todo.append((row.prompt_id, row.prompt, model, style))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(prompts)} prompts, {len(done)} already generated, {len(todo)} to go", flush=True)

    t0 = time.time()
    with open(OUT, "a", encoding="utf-8") as f:
        for k, (pid, prompt, model, style) in enumerate(todo, 1):
            temp = round(rng.uniform(0.6, 1.0), 2)
            try:
                if a.provider == "ollama":
                    text = call_ollama(model, SYSTEM[style], prompt, temp, a.host)
                else:
                    text = call_openai(model, SYSTEM[style], prompt, temp, a.base_url)
            except Exception as e:
                print(f"  {pid} {model}: failed ({e})", file=sys.stderr, flush=True)
                continue
            f.write(json.dumps({"prompt_id": pid, "model": model, "style": style,
                                "temperature": temp, "text": text.strip()}, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"  {k}/{len(todo)} {model:22s} {style:5s} {len(text.split()):4d} words | "
                  f"{el / k:.0f}s/post, ETA {el / k * (len(todo) - k) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
