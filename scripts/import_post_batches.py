"""Append hand-delivered AI post batches to data/raw/social/generated.jsonl.

    python scripts/import_post_batches.py [--model claude-opus-5-5]

Batch files are data/raw/social/claude_batches/*.txt in this format:
    === <prompt_id>|<style>
    <post text, any number of lines>
Re-running is safe: (prompt_id, model) pairs already in the file are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOCIAL = ROOT / "data" / "raw" / "social"
HEADER = re.compile(r"^=== (\S+)\|(\w+)\s*$")


def parse(path: Path) -> list[tuple[str, str, str]]:
    posts, cur, buf = [], None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = HEADER.match(line)
        if m:
            if cur:
                posts.append((*cur, "\n".join(buf).strip()))
            cur, buf = (m.group(1), m.group(2)), []
        else:
            buf.append(line)
    if cur:
        posts.append((*cur, "\n".join(buf).strip()))
    return posts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="claude-opus-5-5")
    a = p.parse_args(argv)

    out = SOCIAL / "generated.jsonl"
    done = set()
    if out.exists():
        done = {(r["prompt_id"], r["model"]) for r in map(json.loads, out.open(encoding="utf-8"))}
    added = 0
    with out.open("a", encoding="utf-8") as f:
        for batch in sorted((SOCIAL / "claude_batches").glob("*.txt")):
            for pid, style, text in parse(batch):
                if (pid, a.model) in done or not text:
                    continue
                f.write(json.dumps({"prompt_id": pid, "model": a.model, "style": style,
                                    "temperature": None, "text": text}, ensure_ascii=False) + "\n")
                done.add((pid, a.model))
                added += 1
    total = sum(1 for _ in out.open(encoding="utf-8"))
    print(f"added {added} posts; {total} AI posts in {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
