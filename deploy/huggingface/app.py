"""AIDetect demo: sentence-level, explainable AI-text detection.

Runs entirely on CPU. ZeroGPU needs at least one @spaces.GPU function, so there is
a no-op one that is never called; no GPU quota is used.
"""

from pathlib import Path

import gradio as gr

try:
    import spaces
except ImportError:  # running locally, outside a Space
    class spaces:  # noqa: N801
        @staticmethod
        def GPU(*args, **kwargs):  # noqa: N802
            return (lambda f: f) if not (len(args) == 1 and callable(args[0])) else args[0]

from aidetect.download import download_model
from aidetect.highlight import MIN_WORDS, detect
from aidetect.model import Detector

MODEL_DIR = Path(__file__).resolve().parent / "model"
download_model(MODEL_DIR, log=print)  # from GitHub Releases, SHA-256 verified; skipped if present
DETECTOR = Detector.load(MODEL_DIR)


@spaces.GPU(duration=1)
def _noop():  # ZeroGPU requires >= 1 decorated function; never called
    pass


LABEL = {"green": "likely human", "yellow": "uncertain", "red": "likely AI"}
# Same colour-blind-safe palette as the AIDetect web UI (blue / amber / rose).
COLORS = {"likely human": "#cfe2f7", "uncertain": "#ffcc33", "likely AI": "#f28cb1"}

AI_SAMPLE = (
    "In today's fast-paced world, technology plays a crucial role in shaping how we learn, work, and communicate. "
    "It's important to note that digital tools have transformed the educational landscape in profound ways. "
    "Additionally, online platforms foster collaboration and empower students to take ownership of their learning "
    "journey. Furthermore, teachers can leverage data-driven insights to deliver personalized instruction that "
    "resonates with each learner. Moreover, this seamless integration of technology enhances engagement and bolsters "
    "academic outcomes across diverse settings. However, it is essential to navigate the complexities of screen time, "
    "privacy, and equitable access. Ultimately, the thoughtful use of technology stands as a testament to our "
    "commitment to education. In conclusion, embracing these innovations will pave the way for a brighter, more "
    "inclusive future for learners everywhere."
)
HUMAN_SAMPLE = (
    "My sister bought a used bike last spring. Bad idea. The chain slipped every time she climbed the hill behind our "
    "school, and once it came off completely while she was standing on the pedals, so she went straight over the "
    "handlebars into Mr. Patel's hedge. He came out in his slippers holding a mug of tea and just stared at her. "
    "Nobody said anything for a while. Then he asked if she wanted a biscuit. She did. We spent the rest of that "
    "afternoon in his garage with a box of rusty spanners, and he showed us how to tighten the rear wheel so the "
    "chain wouldn't sag, which honestly took about four tries because neither of us could tell which way the nut was "
    "supposed to turn. I still think about that day whenever I pass his house. The hedge never really grew back."
)


def analyze(text: str) -> tuple[list[tuple[str, str | None]], str, list[list]]:
    """Score how AI-like each sentence of `text` is, with reasons.

    Args:
        text: English text to check; at least 80 words for a reliable score.

    Returns:
        Highlighted sentences (label per sentence), a Markdown summary with the
        overall P(AI), and a table of per-sentence scores and reasons.
    """
    text = text or ""
    res = detect(text, model=DETECTOR)
    if res.status != "ok":
        return ([(text, None)] if text else [],
                f"**Not enough text:** {res.word_count} words. Paste at least {MIN_WORDS} words for a score.", [])

    spans, pos = [], 0
    for s in res.sentences:  # offsets are code-point indices, same as Python slicing
        if s.start > pos:
            spans.append((text[pos:s.start], None))
        spans.append((text[s.start:s.end], LABEL[s.band]))
        pos = s.end
    if pos < len(text):
        spans.append((text[pos:], None))

    counts = {b: sum(1 for s in res.sentences if s.band == b) for b in LABEL}
    summary = (f"### Overall P(AI): {res.overall:.2f} · {LABEL[res.band]}\n"
               f"{counts['red']} likely AI · {counts['yellow']} uncertain · {counts['green']} likely human "
               f"· {res.word_count} words")
    rows = [[i, round(s.score, 2), LABEL[s.band], "; ".join(s.reasons) or "score comes from neighbouring sentences"]
            for i, s in enumerate(res.sentences, 1)]
    return spans, summary, rows


CSS = """
#col-container { max-width: 1000px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks() as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown(
            "# AIDetect\n"
            "See which sentences sound AI-written, and why. No LLM and no outside APIs: phrase rules, "
            "writing-rhythm features and a small calibrated model. Text is analysed in memory and never stored.\n\n"
            "[GitHub](https://github.com/prajjwalkumarpanzade/Ai-Detect) · "
            "[Benchmark](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/reports/benchmark.md) · "
            "`pip install aidetect-offline`"
        )
        text = gr.Textbox(label="Your text (80+ words)", lines=10,
                          placeholder="Paste an essay, an email or a LinkedIn post…")
        run = gr.Button("Analyse", variant="primary")
        summary = gr.Markdown()
        highlighted = gr.HighlightedText(label="Sentences", color_map=COLORS, show_legend=True,
                                         combine_adjacent=False)
        reasons = gr.Dataframe(headers=["#", "P(AI)", "band", "why"], label="Per-sentence reasons",
                               wrap=True, interactive=False)
        gr.Examples(examples=[[AI_SAMPLE], [HUMAN_SAMPLE]], inputs=[text],
                    outputs=[highlighted, summary, reasons], fn=analyze,
                    cache_examples=True, cache_mode="lazy")
        gr.Markdown(
            "> **Use with care.** Scores are hints, not proof. About 29% of essays by non-native English writers "
            "score above 0.5, and paraphrased AI text is often missed. Do not use this to accuse anyone."
        )
    run.click(analyze, inputs=text, outputs=[highlighted, summary, reasons])
    text.submit(analyze, inputs=text, outputs=[highlighted, summary, reasons])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus(), css=CSS)
