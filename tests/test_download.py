import zipfile

import pytest

from aidetect import cli, download
from aidetect.download import BUNDLE_FILES, build_bundle, download_model, user_model_dir


@pytest.fixture
def bundle(tmp_path):
    """A fake bundle zip on disk, served through a file:// URL."""
    src = tmp_path / "src"
    src.mkdir()
    for name in BUNDLE_FILES:
        (src / name).write_bytes(f"fake {name}".encode())
    out = tmp_path / "bundle.zip"
    digest = build_bundle(src, out)
    return out.as_uri(), digest


def test_installs_and_skips_when_present(bundle, tmp_path):
    url, digest = bundle
    dest = tmp_path / "models" / "detector"
    assert download_model(dest, url=url, sha256=digest, log=lambda m: None) == dest
    assert {p.name for p in dest.iterdir()} == BUNDLE_FILES
    logs = []
    download_model(dest, url=url, sha256=digest, log=logs.append)
    assert "already installed" in logs[0]


def test_checksum_mismatch_installs_nothing(bundle, tmp_path):
    url, _ = bundle
    dest = tmp_path / "detector"
    with pytest.raises(ValueError, match="checksum"):
        download_model(dest, url=url, sha256="0" * 64, log=lambda m: None)
    assert not dest.exists()


@pytest.mark.parametrize("extra", ["../evil.py", "notes.txt"])
def test_rejects_unexpected_archive_contents(tmp_path, extra):
    out = tmp_path / "bad.zip"
    with zipfile.ZipFile(out, "w") as z:
        for name in BUNDLE_FILES:
            z.writestr(name, "x")
        z.writestr(extra, "x")
    digest = download._sha256(out)
    dest = tmp_path / "detector"
    with pytest.raises(ValueError, match="unexpected archive"):
        download_model(dest, url=out.as_uri(), sha256=digest, log=lambda m: None)
    assert not dest.exists()
    assert not (tmp_path / "evil.py").exists()


def test_bundle_hash_is_reproducible(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in BUNDLE_FILES:
        (src / name).write_text(name)
    assert build_bundle(src, tmp_path / "a.zip") == build_bundle(src, tmp_path / "b.zip")


def test_user_model_dir_respects_aidetect_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AIDETECT_HOME", str(tmp_path))
    assert user_model_dir() == tmp_path / "detector"


def test_cli_download_model(bundle, tmp_path, monkeypatch):
    url, digest = bundle
    real = download.download_model
    monkeypatch.setattr(download, "download_model",
                        lambda dest, force=False: real(dest, url=url, sha256=digest, force=force, log=lambda m: None))
    dest = tmp_path / "cli-detector"
    assert cli.main(["download-model", "--dest", str(dest)]) == 0
    assert (dest / "model.joblib").exists()


def test_cli_download_failure_returns_1(tmp_path, monkeypatch, capsys):
    def boom(dest, force=False):
        raise ValueError("checksum mismatch")
    monkeypatch.setattr(download, "download_model", boom)
    assert cli.main(["download-model", "--dest", str(tmp_path)]) == 1
    assert "download failed" in capsys.readouterr().err
