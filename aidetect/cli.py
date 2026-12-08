"""Command line: `aidetect FILE [--highlight] [--json]` and `aidetect download-model`."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .highlight import MIN_WORDS, DetectionResult, detect

# Same colour-blind-safe bands as the web UI (blue / amber / rose); red is also underlined.
STYLES = {
    "green": "black on #cfe2f7",
    "yellow": "black on #ffcc33",
    "red": "black on #f28cb1 underline",
    "none": "",
}


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _print_summary(console, res: DetectionResult) -> None:
    if res.status == "insufficient_text":
        console.print(
            f"[bold]Not enough text[/]: {res.word_count} words "
            f"(need at least the minimum to give a reliable score)."
        )
        return
    counts = {b: sum(1 for s in res.sentences if s.band == b) for b in ("green", "yellow", "red")}
    style = STYLES[res.band or "none"]
    console.print(
        f"Overall: [{style}] {res.overall:.2f} ({res.band}) [/]  "
        f"words={res.word_count}  sentences={len(res.sentences)}  "
        f"green={counts['green']} yellow={counts['yellow']} red={counts['red']}"
    )
    console.print(f"[dim]{res.note}[/]")


def _print_highlight(console, text: str, res: DetectionResult) -> None:
    from rich.text import Text

    out = Text()
    pos = 0
    for i, s in enumerate(res.sentences, 1):
        out.append(text[pos : s.start])
        out.append(f"[{i}]", style="dim")
        out.append(text[s.start : s.end], style=STYLES[s.band])
        pos = s.end
    out.append(text[pos:])
    console.print(out)
    console.print()
    flagged = [(i, s) for i, s in enumerate(res.sentences, 1) if s.band in ("yellow", "red")]
    if flagged:
        console.print("[bold]Why[/]")
        for i, s in flagged:
            reasons = "; ".join(s.reasons) if s.reasons else "neighbouring sentences (smoothing)"
            console.print(f"  [{STYLES[s.band]}] {i:>3} {s.score:.2f} [/] {reasons}")
        console.print()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aidetect",
        description="Offline, explainable, sentence-level AI-text detector.",
        epilog="First run: aidetect download-model  (fetches the trained model, ~9 MB).",
    )
    p.add_argument("file", help="text file to analyse, or '-' for stdin")
    p.add_argument("--highlight", action="store_true", help="print the text with coloured sentences")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--min-words", type=int, default=MIN_WORDS, help=f"default {MIN_WORDS}")
    p.add_argument("--model", metavar="DIR",
                   help="trained detector bundle (default: $AIDETECT_MODEL_DIR, models/detector, or the downloaded model)")
    p.add_argument("--heuristic", action="store_true", help="use the v0 heuristic even if a model exists")
    p.add_argument("--version", action="version", version=f"aidetect {__version__}")
    return p


def _download_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="aidetect download-model",
                                description="Download the pretrained detector (~9 MB) and verify its checksum.")
    p.add_argument("--dest", metavar="DIR", help="install directory (default: per-user data directory)")
    p.add_argument("--force", action="store_true", help="re-download even if a model is installed")
    a = p.parse_args(argv)
    from .download import download_model

    try:
        download_model(a.dest, force=a.force)
    except (OSError, ValueError) as e:
        print(f"aidetect: download failed: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download-model"]:
        return _download_main(argv[1:])
    args = build_parser().parse_args(argv)

    try:
        text = _read(args.file)
    except OSError as e:
        print(f"aidetect: {e}", file=sys.stderr)
        return 2

    model = None
    if not args.heuristic:
        try:
            from .model import Detector, load_default_detector

            model = Detector.load(args.model) if args.model else load_default_detector()
        except ImportError as e:
            print(f"aidetect: model support not installed ({e}); using the rules-only heuristic (much weaker).\n"
                  "  Install it with: pip install 'aidetect-offline[model]'  then run: aidetect download-model",
                  file=sys.stderr)
        except Exception as e:  # unreadable bundle or incompatible library versions
            print(f"aidetect: cannot load model ({e}); using the rules-only heuristic.\n"
                  "  Try: pip install -U 'aidetect-offline[model]'  and  aidetect download-model --force",
                  file=sys.stderr)
        else:
            if model is None:
                print("aidetect: no trained model found, using the rules-only heuristic (much weaker).\n"
                      "  Get the model (~9 MB): aidetect download-model", file=sys.stderr)

    res = detect(text, min_words=args.min_words, model=model)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0

    from rich.console import Console

    console = Console(highlight=False)
    if args.highlight and res.status == "ok":
        _print_highlight(console, text, res)
    _print_summary(console, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
