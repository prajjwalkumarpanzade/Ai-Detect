# AIDetect

**An offline, explainable AI-text detector that works sentence by sentence.**

AIDetect gives every sentence a score and a plain-language reason. It flags sentences such as *"1 AI phrase: 'it's important to note'"* or *"arrow/emoji bullet"*. It runs entirely on your machine: no LLM and no network calls.

**[Try it online →](https://huggingface.co/spaces/prajjwalkumar/aidetect)** · [PyPI](https://pypi.org/project/aidetect-offline/)

![python](https://img.shields.io/badge/python-3.12%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![tests](https://img.shields.io/badge/tests-69%20passing-brightgreen)

> [!WARNING]
> **Do not use this to accuse anyone.** In our benchmark, about **29% of essays by non-native English writers** score above 0.5, and about a third of paraphrased AI text is missed. No current detector, this one included, is reliable enough to judge a person's work. Treat scores as a hint, never as proof. See [Limitations](#limitations).

## Features

- **Sentence-level highlights.** Each sentence is marked likely human, uncertain or likely AI (colour-blind-safe colours plus underlines) and has its own reasons, so you can see *which* part of the text looks generated.
- **Explainable.** Reasons come from matched phrases, writing-rhythm features and TreeSHAP attributions of the model, not from a black box.
- **Offline and light.** A small XGBoost model over stylometry, about 100 validated phrase rules and a character n-gram score. CPU only, with no GPU and no API key.
- **Four ways to use it:** a CLI, a web UI with a REST API, an MCP server for Claude Code and other MCP clients, and a Docker image.
- **Measured honestly.** The benchmark reports false-positive rates on native and non-native human writers, unseen generators and 11 adversarial attacks, not only accuracy.

## Quick start

Requires Python 3.12+.

```bash
pip install "aidetect-offline[model,api]"
aidetect download-model                 # one-time: fetches the trained model (~9 MB)

aidetect essay.txt --highlight          # terminal
aidetect-server                         # web UI at http://127.0.0.1:8000
```

`download-model` gets the model from this repo's [GitHub Releases](https://github.com/prajjwalkumarpanzade/Ai-Detect/releases). It checks the file's SHA-256 against a value pinned in the package before installing, and stores the model in your user data folder (`%LOCALAPPDATA%\aidetect` on Windows, `~/.local/share/aidetect` on Linux, `~/Library/Application Support/aidetect` on macOS; override with `AIDETECT_HOME`). Without the model, AIDetect falls back to a rules-only heuristic that misses most AI text and prints a warning saying so.

**From source:**

```bash
git clone https://github.com/prajjwalkumarpanzade/Ai-Detect.git aidetect && cd aidetect
python -m venv .venv
.venv\Scripts\activate                  # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -e ".[model,api,dev]"
aidetect download-model                 # or train your own: see "Train the model"
```

## Usage

### Command line

The package, command and Python module are all named `aidetect` (lowercase).

```bash
aidetect essay.txt --highlight                # coloured sentences + reasons in the terminal
aidetect essay.txt --json                     # machine-readable result
type essay.txt | aidetect - --highlight       # read stdin (cat on Linux/macOS)
aidetect essay.txt --model models/detector-full   # pick a model bundle
aidetect essay.txt --heuristic                # rules-only scorer, no model needed
```

The model is loaded from `$AIDETECT_MODEL_DIR`, else `models/detector` in a source checkout, else the model installed by `aidetect download-model`.

### Web UI and REST API

```bash
aidetect-server            # http://127.0.0.1:8000  ·  /docs (OpenAPI)  ·  /health
aidetect-server --host 0.0.0.0 --port 9000 --model path/to/bundle
```

Paste text into the page to see in-place highlights. Hover over or tab to a sentence to see its score and reasons. The API:

```bash
curl -X POST http://127.0.0.1:8000/detect -H "Content-Type: application/json" -d "{\"text\": \"...\"}"
```

```json
{"status": "ok", "overall": 0.71, "band": "red", "word_count": 132, "model": "detector-nobias",
 "sentences": [{"text": "...", "start": 0, "end": 98, "score": 0.83, "band": "red",
                "reasons": ["1 AI phrase: 'in today's fast-paced world'", "low burstiness (...)"]}]}
```

- **Bands:** green < 0.5 ≤ yellow ≤ 0.8 < red. These were tuned so that only about 3% of human sentences turn red ([reports/highlight_tuning.md](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/reports/highlight_tuning.md)).
- **Offsets:** `start`/`end` are offsets into your original text, counted in Unicode code points (Python string indices). In JavaScript, slice `Array.from(text)` rather than the string, or emoji will shift the spans.
- **Short input:** texts under 80 words return `"status": "insufficient_text"`.
- **Size limit:** requests are limited to 50,000 characters.

### MCP server (Claude Code and other MCP clients)

```bash
pip install -e ".[model,mcp]"
claude mcp add aidetect -e AIDETECT_MODEL_DIR=/absolute/path/to/models/detector -- aidetect-mcp
```

This exposes one tool, `detect_ai_text(text, min_words=80, include_green=False)`. Its description tells the client that scores are hints, not proof.

### Docker

```bash
docker build -t aidetect .          # downloads the model during the build
docker run -p 7860:7860 aidetect    # http://localhost:7860
```

The container listens on `$PORT` (default 7860), so it runs unchanged on a Hugging Face Space (Docker SDK) or a Render web service.

### Python

```python
from aidetect.highlight import detect
from aidetect.model import load_default_detector

result = detect(text, model=load_default_detector())
for s in result.sentences:
    print(f"{s.score:.2f} {s.band:6} {s.text[:60]}  {s.reasons}")
```

## How it works

```
text ─► normalise ─► split into sentences ─► features per sentence (3-sentence window + 7-sentence context)
                                                │  phrase rules (lexicon.yaml)
                                                │  stylometry: burstiness, punctuation, readability, …
                                                │  char TF-IDF + logistic regression score
                                                ▼
                                   XGBoost ─► isotonic calibration ─► P(AI) per sentence
                                                ▼
                     smoothing (0.25/0.5/0.25) ─► bands ─► reasons (rule hits + TreeSHAP)
```

| Module | Role |
|---|---|
| [`segment.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/segment.py) | Regex sentence splitter. It handles abbreviations, decimals and list or emoji lines, and keeps character offsets. It also normalises input: it removes zero-width characters and maps Cyrillic/Greek look-alike letters to Latin. Optional spaCy backend. |
| [`lexicon.yaml`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/lexicon.yaml) + [`rules.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/rules.py) | About 100 weighted words, phrases, sentence openers and structural patterns. Each rule was checked against human and AI text with `scripts/validate_lexicon.py`. A sentence's rule score is the noisy-OR of its matches. |
| [`features.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/features.py) | Per sentence: length, punctuation rates, transition opener, Flesch reading ease, function-word ratio. Per window: burstiness, type-token ratio, hapax ratio. |
| [`ngram_lm.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/ngram_lm.py) | Pure-Python Kneser-Ney trigram language model. It is used only by the non-default full model. |
| [`model.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/model.py) | Stacks the features and the TF-IDF score, then runs XGBoost with isotonic calibration and TreeSHAP reasons. |
| [`highlight.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/highlight.py) | Scores and smooths sentences, assigns bands and computes the overall score, weighted by sentence length. |
| [`api.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/api.py) · [`web/`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/web/index.html) · [`mcp_server.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/mcp_server.py) | FastAPI service, single-page UI and MCP tool. |

**Why the default model leaves out perplexity:** perplexity, type-token ratio and hapax ratio make non-native English look "AI-like" (Liang et al., 2023). The default `detector-nobias` model drops them. It gives up 0.011 ROC-AUC, but at a strict threshold it flags non-native writers far less often, and it generalises better to generators it has never seen.

## Benchmark

These are document-level results on topics held out from training. The overall score is the length-weighted mean of the smoothed sentence scores. Full tables are in [reports/benchmark.md](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/reports/benchmark.md).

| system | ROC-AUC | TPR @ 1% FPR | native FPR@0.5 | non-native FPR@0.5 | non-native FPR @ native-1% threshold | unseen GPT-4 TPR@0.5 | paraphrased TPR@0.5 |
|---|---|---|---|---|---|---|---|
| rules-only heuristic | 0.706 | 0.122 | 0.000 | 0.000 | 0.034 | 0.000 | 0.000 |
| char TF-IDF + LR | 0.949 | 0.595 | 0.122 | 0.378 | 0.070 | 0.913 | 0.770 |
| XGBoost, all features | **0.973** | **0.770** | **0.049** | 0.303 | 0.112 | 0.791 | 0.640 |
| **XGBoost, bias-safe (default)** | 0.962 | 0.687 | 0.072 | **0.288** | **0.074** | **0.896** | 0.640 |

**LinkedIn-style posts** (real posts vs. AI posts written from the same prompts):

| system | ROC-AUC | human posts flagged @0.5 | AI posts caught @0.5 | AI posts caught @0.8 |
|---|---|---|---|---|
| char TF-IDF + LR | 0.920 | 9.7% | 76.3% | 19.7% |
| **XGBoost, bias-safe (default)** | **0.928** | **4.2%** | 68.4% | 26.3% |

**Adversarial attacks:** input normalisation keeps detection at 79–86% under homoglyph, zero-width-space, whitespace and spelling attacks. Paraphrasing (64%) and synonym swaps (71%) are the hardest.

**Text length:** shorter texts give much weaker evidence. These figures were measured on the v0.2 model ([reports/length.md](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/reports/length.md)):

| words (median) | ROC-AUC | native FPR@0.5 | native FPR@0.8 |
|---|---|---|---|
| ~43 | 0.891 | 20.9% | 6.8% |
| ~91 | 0.937 | 12.6% | 1.9% |
| ~218 | 0.965 | 6.8% | 0.9% |

Treat a yellow score on text under about 150 words as weak evidence.

## Train the model

```bash
pip install -e ".[data,model]"
python scripts/download_data.py      # HC3, ELLIPSE, RAID (~2.4 GB), LinkedIn posts; Kaggle only if a token is set
python scripts/generate_posts.py     # AI side of the LinkedIn set, generated locally with Ollama (see below)
python scripts/retrain_all.py        # prepare data → n-gram LM → both models → benchmark → installs models/detector
```

`retrain_all.py` takes about 20–60 minutes on a laptop CPU and writes `reports/benchmark.md`. The individual steps are `prepare_data.py`, `train_lm.py`, `train_model.py [--exclude-bias-features]` and `evaluate.py`. Each script has `--help`.

- **Splits.** Documents are split by a hash of their topic (question, title or prompt), so a topic never appears in more than one of train, val, test and the LM split.
- **Held out from training entirely:** the unseen-generator set (GPT-4, Mistral-chat, Cohere-chat), the RAID adversarial-attack set and the non-native essays.
- **LinkedIn AI posts.** `generate_posts.py` creates them from the dataset's prompts in two styles: plain announcements and "viral creator" posts. It works with Ollama or with any OpenAI-compatible endpoint. Hand-written batches can be added with `import_post_batches.py`. The posts used for the published numbers come from local models plus a set written with Claude. They are not redistributed.

**Publishing a new model (maintainers):** run `python scripts/package_model.py`. It writes `release/aidetect-detector-v1.zip` and prints its SHA-256. Upload the zip to a GitHub Release, then update `MODEL_URL` and `MODEL_SHA256` in [`aidetect/download.py`](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/aidetect/download.py) and release a new package version. A retrained model needs a new release tag and file name, because installed packages pin the old hash.

> [!CAUTION]
> Model bundles are saved with joblib, which uses pickle. **Only load bundles you trained yourself or fully trust.** `aidetect download-model` only installs the official bundle, after checking its SHA-256.

## Data and licences

No data or models are committed. Everything is downloaded into `data/` and `models/`, which are both git-ignored.

| Source | Content | Licence | Used for |
|---|---|---|---|
| [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) | Human vs. ChatGPT answers, 5 domains | CC-BY-SA 4.0 | train / val / test |
| [RAID](https://huggingface.co/datasets/liamdugan/raid) | 11 generators, 11 attacks (4 of 8 domains in the parquet release) | MIT | train / val / test, unseen generators, attacks |
| [ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus) | Essays by English-language learners | CC BY 4.0 | **bias evaluation only** |
| [prompt_to_linkedin_post](https://huggingface.co/datasets/ShayanShamsi/prompt_to_linkedin_post) | Real LinkedIn posts with reverse-engineered prompts | not stated | social-post train / test (downloaded, never redistributed) |
| Kaggle DAIGT v2 + LLM-Detect | Student essays | Kaggle terms | optional; needs an API token |

HC3's human answers are pre-tokenised ("Should n't"), so they are detokenised before training. Otherwise a model learns the spacing difference instead of the writing style.

## Limitations

- **Non-native writers.** 29% of ELLIPSE essays score above 0.5. Part of this is non-native style and part is a domain gap, because there are no student essays in training. A native student-essay control (Kaggle PERSUADE) would separate the two effects.
- **Domains.** Training covers Q&A, abstracts, books, news, poetry and LinkedIn posts. Reviews, Reddit, Wikipedia, recipes and student essays are untested.
- **Generators.** The newest text in the main benchmark is from GPT-4 (2023). Newer models are only partly covered, through the LinkedIn set.
- **Paraphrasing** defeats it about a third of the time.
- **Calibration.** Calibration is per sentence window. The overall document score is an average of those values, so it is not itself a calibrated probability.
- **Single sentences** carry little signal. That's why scores use neighbouring sentences and smoothing, and why texts under 80 words are rejected.

## Roadmap

- [x] Rule engine, stylometry, n-gram LM, calibrated XGBoost with TreeSHAP reasons
- [x] Sentence highlighting, CLI, REST API, web UI, MCP server, Docker
- [x] Bias analysis, attack robustness and length evaluation
- [x] LinkedIn-style social posts
- [ ] Native student-essay control (Kaggle) to separate non-native bias from domain gap
- [ ] The other 4 RAID domains and newer generators
- [x] Downloadable pretrained model (`aidetect download-model`)

## Contributing

Contributions are welcome, especially evaluation data, lexicon fixes and false-positive reports. See [CONTRIBUTING.md](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/CONTRIBUTING.md). Run `pytest -q` before opening a pull request.

## Licence

The code is MIT-licensed ([LICENSE](https://github.com/prajjwalkumarpanzade/Ai-Detect/blob/master/LICENSE)). The datasets keep their own licences (see above). A model you train inherits obligations from the data you trained it on, so check them before redistributing a bundle.
