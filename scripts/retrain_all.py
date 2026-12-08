"""Rebuild everything after a data or feature change, in order:

    prepare_data -> train_lm -> train_model (full + bias-safe, rebuilt feature cache)
    -> evaluate -> install the bias-safe model as models/detector

    python scripts/retrain_all.py            # ~1 h on a laptop CPU
    python scripts/retrain_all.py --skip-eval
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(*args: str) -> None:
    t0 = time.time()
    print(f"\n=== {' '.join(args)}", flush=True)
    subprocess.run([PY, "-W", "ignore", *args], cwd=ROOT, check=True)
    print(f"=== done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-eval", action="store_true")
    a = p.parse_args(argv)

    run("scripts/prepare_data.py")
    run("scripts/train_lm.py")
    run("scripts/train_model.py", "--rebuild-cache")
    run("scripts/train_model.py", "--exclude-bias-features")
    if not a.skip_eval:
        run("scripts/evaluate.py", "--models", "models/detector-full", "models/detector-nobias")

    dst = ROOT / "models" / "detector"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "models" / "detector-nobias", dst)
    print(f"\ninstalled models/detector-nobias as {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
