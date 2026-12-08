"""Zip a trained detector bundle for a GitHub Release and print its SHA-256.

    python scripts/package_model.py [--model models/detector] [--out release/aidetect-detector-v1.zip]

Upload the zip as a release asset (tag model-v1), then set MODEL_URL and
MODEL_SHA256 in aidetect/download.py to match. The zip is reproducible: the
same bundle always gives the same hash.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aidetect.download import build_bundle  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "detector"))
    p.add_argument("--out", default=str(ROOT / "release" / "aidetect-detector-v1.zip"))
    a = p.parse_args(argv)
    digest = build_bundle(a.model, a.out)
    size = Path(a.out).stat().st_size / 2**20
    print(f"{a.out}  ({size:.1f} MB)\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
