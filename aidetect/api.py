"""FastAPI server: ``POST /detect``, ``GET /health`` and a web UI at ``/``.

Run:  aidetect-server                      # http://127.0.0.1:8000
      aidetect-server --host 0.0.0.0 --port 7860
The model is loaded once at startup from --model, $AIDETECT_MODEL_DIR or
models/detector. If no model is found, the v0 heuristic is used.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager
from importlib import resources

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .highlight import GREEN_MAX, MIN_WORDS, RED_MIN, detect
from .rules import default_engine

log = logging.getLogger("aidetect")
MAX_CHARS = 50_000
STATE: dict = {"model": None, "model_name": "heuristic"}


def _load_model(path: str | None = None) -> None:
    try:
        from .model import Detector, load_default_detector

        m = Detector.load(path) if path else load_default_detector()
    except Exception as e:  # missing extras or a broken bundle: serve the heuristic
        log.warning("model not loaded (%s); using heuristic", e)
        m = None
    if m is None:
        log.warning("no trained model: serving the rules-only heuristic (much weaker). "
                    "Run `aidetect download-model` and restart.")
    STATE["model"] = m
    STATE["model_name"] = m.name if m is not None else "heuristic"
    default_engine()  # compile the lexicon once


@asynccontextmanager
async def lifespan(app: FastAPI):
    if STATE["model"] is None:
        _load_model(STATE.get("model_path"))
    log.warning("AIDetect %s ready, scorer: %s", __version__, STATE["model_name"])
    yield


app = FastAPI(title="AIDetect", version=__version__, lifespan=lifespan,
              description="Offline, explainable, sentence-level AI-text detection.")


class DetectRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS, description="Text to analyse (max 50,000 characters)")
    min_words: int = Field(MIN_WORDS, ge=0, le=10_000)


class SentenceOut(BaseModel):
    text: str
    start: int
    end: int
    score: float | None
    band: str
    reasons: list[str]


class DetectResponse(BaseModel):
    status: str
    overall: float | None
    band: str | None
    word_count: int
    sentences: list[SentenceOut]
    note: str
    model: str


@app.post("/detect", response_model=DetectResponse)
def detect_endpoint(req: DetectRequest) -> dict:
    res = detect(req.text, min_words=req.min_words, model=STATE["model"])
    return {**res.to_dict(), "model": STATE["model_name"]}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "model": STATE["model_name"],
            "bands": {"green_below": GREEN_MAX, "red_above": RED_MIN}, "min_words": MIN_WORDS}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return resources.files("aidetect").joinpath("web/index.html").read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    p = argparse.ArgumentParser(prog="aidetect-server", description="Serve the AIDetect API and web UI.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", metavar="DIR", help="detector bundle (default: $AIDETECT_MODEL_DIR or models/detector)")
    a = p.parse_args(argv)
    STATE["model_path"] = a.model
    uvicorn.run(app, host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
