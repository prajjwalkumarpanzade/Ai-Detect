import json
from pathlib import Path

from aidetect.cli import main

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_json_output(capsys):
    assert main([str(SAMPLES / "ai_sample.txt"), "--json", "--heuristic"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "ok"
    assert data["sentences"]


def test_highlight_output(capsys):
    assert main([str(SAMPLES / "ai_sample.txt"), "--highlight", "--heuristic"]) == 0
    out = capsys.readouterr().out
    assert "Overall" in out
    assert "Why" in out


def test_short_text_message(tmp_path, capsys):
    p = tmp_path / "short.txt"
    p.write_text("Too short to judge.", encoding="utf-8")
    assert main([str(p), "--highlight"]) == 0
    assert "Not enough text" in capsys.readouterr().out


def test_missing_file(capsys):
    assert main(["does-not-exist.txt"]) == 2
