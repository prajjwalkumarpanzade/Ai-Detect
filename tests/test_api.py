from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from aidetect import api  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def client():
    # Heuristic scorer: tests must not depend on a locally trained model.
    api.STATE.update(model=None, model_name="heuristic", model_path=None)
    api.STATE["model"] = None
    original = api._load_model
    api._load_model = lambda path=None: None
    try:
        with TestClient(api.app) as c:
            yield c
    finally:
        api._load_model = original


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model"] == "heuristic"
    assert body["bands"] == {"green_below": 0.5, "red_above": 0.8}


def test_detect_shape(client):
    text = (SAMPLES / "ai_sample.txt").read_text(encoding="utf-8")
    r = client.post("/detect", json={"text": text})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["model"] == "heuristic"
    for s in d["sentences"]:
        assert text[s["start"] : s["end"]] == s["text"]
        assert set(s) == {"text", "start", "end", "score", "band", "reasons"}


def test_detect_short_text(client):
    d = client.post("/detect", json={"text": "Too short."}).json()
    assert d["status"] == "insufficient_text" and d["overall"] is None


def test_detect_validation(client):
    assert client.post("/detect", json={}).status_code == 422
    assert client.post("/detect", json={"text": "x" * 50_001}).status_code == 422
    assert client.post("/detect", json={"text": "hi", "min_words": -1}).status_code == 422


def test_web_ui(client):
    r = client.get("/")
    assert r.status_code == 200 and "AIDetect" in r.text and "/detect" in r.text
