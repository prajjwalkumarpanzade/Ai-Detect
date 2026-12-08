"""Phase 1: download raw datasets into data/raw/ (git-ignored).

Usage:
    python scripts/download_data.py                 # all public sources
    python scripts/download_data.py hc3 ellipse     # selected sources
    python scripts/download_data.py raid --raid-shards 0-9
    python scripts/download_data.py kaggle          # needs a Kaggle API token

Sources and licences (data is never committed or redistributed):
  hc3      huggingface Hello-SimpleAI/HC3 (all.jsonl, ~74 MB)        CC-BY-SA 4.0
  raid     huggingface liamdugan/raid, parquet train shards          MIT
           (10 shards, ~160-290 MB each; ~2.4 GB total)
  ellipse  github scrosseye/ELLIPSE-Corpus train CSV (~10 MB)        CC BY 4.0
           non-native (ELL) HUMAN essays: used ONLY for false-positive/bias evaluation
  social   huggingface ShayanShamsi/prompt_to_linkedin_post (~1 MB)    no licence stated
           real LinkedIn posts (human side); AI side via generate_posts.py
  kaggle   thedrcat/daigt-v2-train-dataset + competition
           llm-detect-ai-generated-text                              Kaggle terms
           requires `pip install kaggle`, an API token
           (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN), and accepting the
           competition rules on kaggle.com once.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

HF = "https://huggingface.co/datasets"
HC3_URL = f"{HF}/Hello-SimpleAI/HC3/resolve/main/all.jsonl"
RAID_SHARD_URL = f"{HF}/liamdugan/raid/resolve/refs%2Fconvert%2Fparquet/raid/partial-train/{{:04d}}.parquet"
RAID_N_SHARDS = 10
ELLIPSE_URL = (
    "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main/ELLIPSE_Final_github_train.csv"
)
SOCIAL_URL = f"{HF}/ShayanShamsi/prompt_to_linkedin_post/resolve/refs%2Fconvert%2Fparquet/default/{{}}/0000.parquet"
KAGGLE_DATASETS = ["thedrcat/daigt-v2-train-dataset"]
KAGGLE_COMPETITIONS = ["llm-detect-ai-generated-text"]

UA = {"User-Agent": "aidetect-data-downloader/0.1"}


def fetch(url: str, dest: Path, retries: int = 3) -> Path:
    """Download url to dest (skip if already complete). Writes to .part, then renames."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists) {dest.relative_to(ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, 0.0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 5:
                        pct = f"{done / total:.0%}" if total else ""
                        print(f"  {dest.name}: {done / 2**20:,.0f} MB {pct}", flush=True)
                        last = time.time()
            tmp.replace(dest)
            print(f"  done {dest.relative_to(ROOT)} ({dest.stat().st_size / 2**20:,.1f} MB)")
            return dest
        except Exception as e:  # network errors: retry
            print(f"  attempt {attempt} failed for {url}: {e}", file=sys.stderr)
            time.sleep(3 * attempt)
    raise RuntimeError(f"failed to download {url}")


def parse_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [i for i in out if 0 <= i < RAID_N_SHARDS]


def get_hc3() -> None:
    print("HC3")
    fetch(HC3_URL, RAW / "hc3" / "all.jsonl")


def get_ellipse() -> None:
    print("ELLIPSE")
    fetch(ELLIPSE_URL, RAW / "ellipse" / "ELLIPSE_Final_github_train.csv")


def get_raid(shards: list[int]) -> None:
    print(f"RAID shards {shards}")
    for i in shards:
        fetch(RAID_SHARD_URL.format(i), RAW / "raid" / f"train-{i:04d}.parquet")


def get_social() -> None:
    print("Social posts")
    for split in ("train", "validation"):
        fetch(SOCIAL_URL.format(split), RAW / "social" / f"shayan_{split}.parquet")


def _kaggle_creds() -> bool:
    home = Path.home() / ".kaggle"
    return bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or (home / "kaggle.json").exists()
        or (home / "access_token").exists()
    )


def get_kaggle() -> bool:
    print("Kaggle")
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    if not shutil.which(exe):
        print("  skip: kaggle CLI not installed (pip install kaggle)")
        return False
    if not _kaggle_creds():
        print("  skip: no Kaggle API token (kaggle.com > Settings > API > Create New Token)")
        return False
    ok = True
    for ds in KAGGLE_DATASETS:
        out = RAW / "kaggle" / ds.split("/")[1]
        r = subprocess.run([exe, "datasets", "download", "-d", ds, "-p", str(out), "--unzip"])
        ok &= r.returncode == 0
    for comp in KAGGLE_COMPETITIONS:
        out = RAW / "kaggle" / comp
        r = subprocess.run([exe, "competitions", "download", "-c", comp, "-p", str(out)])
        if r.returncode != 0:
            print(f"  {comp}: failed; accept the rules at https://www.kaggle.com/c/{comp}/rules")
            ok = False
            continue
        for z in out.glob("*.zip"):
            shutil.unpack_archive(z, out)
            z.unlink()
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="*", default=["hc3", "ellipse", "raid", "social", "kaggle"],
                   choices=["hc3", "ellipse", "raid", "social", "kaggle"])
    p.add_argument("--raid-shards", default="0-9", help="shard indices, e.g. 0-9 or 0,3,7")
    a = p.parse_args(argv)

    if "hc3" in a.sources:
        get_hc3()
    if "ellipse" in a.sources:
        get_ellipse()
    if "raid" in a.sources:
        get_raid(parse_range(a.raid_shards))
    if "social" in a.sources:
        get_social()
    if "kaggle" in a.sources:
        get_kaggle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
