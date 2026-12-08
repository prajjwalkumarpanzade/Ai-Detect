"""MCP server exposing aidetect as a tool (stdio transport).

Register in Claude Code:
    claude mcp add aidetect -- aidetect-mcp
or with an explicit model bundle:
    claude mcp add aidetect -e AIDETECT_MODEL_DIR=/path/to/models/detector -- aidetect-mcp
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import __version__
from .highlight import MIN_WORDS, detect

server = MCPServer(
    name="aidetect",
    version=__version__,
    instructions=(
        "Offline, explainable AI-text detector. detect_ai_text scores each sentence (P(AI), band, reasons). "
        "Scores are probabilistic hints, not proof: about 30% of non-native student essays score above 0.5, "
        "and paraphrased AI text is often missed. Never present a score as evidence that someone cheated."
    ),
)
_MODEL: dict = {}


def _model():
    if "m" not in _MODEL:
        try:
            from .model import load_default_detector

            _MODEL["m"] = load_default_detector()
        except Exception:
            _MODEL["m"] = None
    return _MODEL["m"]


@server.tool()
def detect_ai_text(text: str, min_words: int = MIN_WORDS, include_green: bool = False) -> dict:
    """Score how AI-like each sentence of `text` is.

    Returns the overall score (0-1), its band (green/yellow/red), and per-sentence scores
    with reasons. Green sentences are omitted unless include_green is true.
    """
    res = detect(text[:50_000], min_words=min_words, model=_model()).to_dict()
    if not include_green:
        res["sentences"] = [s for s in res["sentences"] if s["band"] != "green"]
    return res


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
