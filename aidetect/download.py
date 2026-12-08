"""Download the pretrained detector bundle: ``aidetect download-model``.

The bundle is a zip on the project's GitHub Releases page that contains exactly
model.joblib, lm.json.gz and meta.json. model.joblib is a pickle, so the file
is verified against a pinned SHA-256 before it is unpacked. A bundle that does
not match is never written to disk outside a temp directory.

Install location (first match wins when loading; see model.default_model_dir):
    $AIDETECT_MODEL_DIR                  explicit bundle directory
    <repo>/models/detector               a source checkout with a trained model
    $AIDETECT_HOME/detector              if AIDETECT_HOME is set
    Windows: %LOCALAPPDATA%/aidetect/detector
    macOS:   ~/Library/Application Support/aidetect/detector
    Linux:   $XDG_DATA_HOME (or ~/.local/share)/aidetect/detector
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import __version__

MODEL_NAME = "detector-v1"
MODEL_URL = ("https://github.com/prajjwalkumarpanzade/Ai-Detect/releases/download/"
             "model-v1/aidetect-detector-v1.zip")
MODEL_SHA256 = "9dffe2a3a3f4db0be431affe4d6dd0de476b12970de1a3fce0fc74ec475a6fc4"
BUNDLE_FILES = frozenset({"model.joblib", "lm.json.gz", "meta.json"})


def user_model_dir() -> Path:
    """Per-user directory where ``download-model`` installs the bundle."""
    home = os.environ.get("AIDETECT_HOME")
    if home:
        return Path(home) / "detector"
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return root / "aidetect" / "detector"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(dest: str | Path | None = None, *, url: str = MODEL_URL, sha256: str = MODEL_SHA256,
                   force: bool = False, log: Callable[[str], None] = print) -> Path:
    """Fetch, verify and unpack the bundle into ``dest`` (default: user_model_dir()).

    Raises ValueError if the checksum or the archive contents are wrong; nothing
    is installed in that case.
    """
    dest = Path(dest) if dest else user_model_dir()
    if (dest / "model.joblib").exists() and not force:
        log(f"Model already installed at {dest} (use --force to re-download).")
        return dest

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "bundle.zip"
        log(f"Downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": f"aidetect/{__version__}"})
        with urllib.request.urlopen(req, timeout=60) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)

        digest = _sha256(archive)
        if digest != sha256.lower():
            raise ValueError(f"checksum mismatch: expected {sha256}, got {digest}. "
                             "The file may be corrupted or tampered with; nothing was installed.")

        with zipfile.ZipFile(archive) as z:
            names = set(z.namelist())
            if names != BUNDLE_FILES:  # exact set of plain names: also rules out path traversal
                raise ValueError(f"unexpected archive contents {sorted(names)}; nothing was installed.")
            stage = Path(tmp) / "stage"
            stage.mkdir()
            for name in BUNDLE_FILES:
                (stage / name).write_bytes(z.read(name))

        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(stage, dest)

    log(f"Installed {MODEL_NAME} to {dest}")
    return dest


def build_bundle(model_dir: str | Path, out: str | Path) -> str:
    """Zip a trained bundle for upload as a release asset; returns its SHA-256."""
    model_dir, out = Path(model_dir), Path(out)
    missing = [n for n in sorted(BUNDLE_FILES) if not (model_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{model_dir} is missing {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(BUNDLE_FILES):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # fixed time: reproducible hash
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (model_dir / name).read_bytes())
    return _sha256(out)
