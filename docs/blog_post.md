---
title: "I built an AI-text detector without an LLM. Here's what the false-positive numbers taught me"
tags: machinelearning, python, nlp, xgboost
---

# I built an AI-text detector without an LLM. Here's what the false-positive numbers taught me

Most AI-text detectors are black boxes that return one number for a whole essay. I wanted something different:

- **sentence-level** scores, so you can see *which* parts look generated
- **reasons** for every score ("low burstiness", "2 AI phrases: 'plays a crucial role', 'a testament to'")
- **fully offline**: no LLM and no API calls, so it runs on a laptop

The result is [`aidetect`](#), built from Python, a hand-written rule engine, some classic stylometry, a char n-gram model and XGBoost. This post covers what worked and what didn't. Most of all it covers the number that matters most for any detector: **how often it accuses a human.**

## The data

| Source | What | Used for |
|---|---|---|
| **HC3** | Human vs ChatGPT answers to the same questions | train / val / test |
| **RAID** (ACL 2024) | 11 generators from GPT-2 to GPT-4, plus 11 adversarial attacks | train / val / test, unseen generators, attacks |
| **ELLIPSE** | ~4,000 essays by English-language learners | *only* to measure false positives |

Two data decisions mattered more than any model choice:

1. **Split by topic, not by document.** HC3 has several answers per question, and RAID generates several texts per title. A random split puts answers to the same question on both sides, and the test score goes up for free. Every split is a hash of the question or title.
2. **Keep three generators out entirely.** GPT-4, Mistral-chat and Cohere-chat are never seen in training. They become a test of "will this work on the next model?"

There was also a dataset quirk. HC3's human answers are *pre-tokenised* ("Should n't", "best seller ?") but the ChatGPT answers are not. A classifier would happily learn "spaces before commas = human". I detokenised the human text before doing anything else.

## The leakage bug that inverted my best feature

Perplexity under a language model trained on human text is the classic detection signal: AI text is "predictable". I wrote a small Kneser-Ney trigram model in pure Python, because KenLM has no Windows wheel. I trained it on the human training documents, then measured perplexity on… the same training documents.

The EDA said human text was *far* more predictable than AI text (log-perplexity 3.6 vs 5.1), which is backwards. The model had memorised its own training data. After giving the language model its own 20% of topics, the effect flipped to the expected direction, and it was much smaller (5.6 vs 5.3).

> If a feature comes from a model, the model's training data must be disjoint from everything you measure it on, including the classifier's training set.

## Which signals actually transfer?

I computed the univariate ROC-AUC of every feature *separately* in HC3 and RAID. A feature that points one way in one corpus and the other way in the other corpus is a dataset artefact, not AI style.

| Feature | AUC HC3 | AUC RAID | Verdict |
|---|---|---|---|
| perplexity (lower → AI) | 0.30 | 0.38 | ✅ consistent |
| burstiness: variation in sentence length (lower → AI) | 0.30 | 0.39 | ✅ consistent |
| lexicon hits per 100 words | 0.71 | 0.59 | ✅ consistent |
| comma rate | 0.59 | 0.40 | ❌ flips |
| document length | 0.67 | 0.44 | ❌ flips |
| type-token ratio | 0.23 | 0.49 | ⚠️ HC3 only |

Topic-matched log-odds also gave a lexicon worth having. AI-leaning words were *including, also, potential, significant, challenges, additionally*. Human-leaning words were *I, my, you, said, had* and contractions. In other words, people tell stories and models write summaries.

## The models

Each sentence is scored with its neighbours, a 3-sentence window plus a 7-sentence context:

1. Stylometric features: burstiness, punctuation rates, readability, function words.
2. Rule-engine hits from a YAML lexicon of ~110 weighted phrases and patterns.
3. A **char n-gram TF-IDF + logistic regression** score for the window. It is stacked in *out-of-fold* (5-fold GroupKFold by topic), so it doesn't leak.
4. **XGBoost** on all of the above, early-stopped on val.
5. **Isotonic calibration** (`CalibratedClassifierCV(FrozenEstimator(xgb))`) on val, so 0.8 means roughly 80%.
6. **Reasons** from XGBoost's built-in TreeSHAP (`pred_contribs=True`). No extra SHAP dependency is needed.

Sentence scores are smoothed with a 0.25/0.5/0.25 kernel and averaged, weighted by length, into a document score.

## Results

These are document-level results on held-out topics. "TPR @ 1% FPR" means: if you only accept flagging 1% of human documents, how much AI do you catch?

| System | ROC-AUC | TPR @ 1% FPR | Human FPR @ 0.5 | GPT-4 caught (unseen) |
|---|---|---|---|---|
| Hand-tuned rules (v0) | 0.705 | 12% | 0% | 0% |
| Char TF-IDF + LR | 0.956 | 66% | 10.6% | 96.5% |
| XGBoost, all features | **0.978** | **82%** | **4.1%** | 82.6% |
| XGBoost, bias-safe | 0.967 | 69% | 6.4% | **94.8%** |

The hand-written rules were nearly useless on their own. They separated the classes somewhat, but almost never crossed a threshold. Older models like GPT-2 simply don't say "delve".

## The bias check: the part I'd show an interviewer

Liang et al. (2023) showed that GPT detectors flagged 61% of TOEFL essays by non-native writers as AI-generated. Their explanation was that non-native writing has lower perplexity and lower lexical variety. I measured the same thing on ELLIPSE:

| | Native human | Non-native human | AI |
|---|---|---|---|
| log-perplexity (median) | 5.94 | **5.51** | 5.59 |
| type-token ratio | 0.71 | **0.60** | 0.65 |
| burstiness (CV) | 0.42 | **0.48** | 0.33 |

On perplexity and TTR, non-native human writing looks *more AI-like than AI does*. Burstiness goes the other way, so it's a bias-safe signal.

So I trained a second model **without** perplexity, TTR and the hapax ratio:

| | All features | Bias-safe |
|---|---|---|
| Test ROC-AUC | 0.978 | 0.967 |
| Non-native FPR at a strict threshold (1% FPR on natives) | 14.7% | **7.7%** |
| GPT-4 (unseen) caught | 82.6% | **94.8%** |
| Attacks where it does better | 3 / 11 | **8 / 11** |

Dropping the "best" features cost 0.011 AUC. In exchange, the model flags non-native writers half as often and generalises better to a model it never saw. Perplexity was partly measuring "is this the kind of English my training data had?", which is exactly the wrong thing to reward. The bias-safe model is the default.

**It is not solved.** At the 0.5 threshold, **about 30% of non-native student essays are still flagged** by every model. Part of that is a domain gap: there are no student essays in the training data. Native student essays would separate the two effects, and that's the next experiment. Until then the README says plainly: *do not use this on student work.*

## Attacks

RAID ships 11 adversarial attacks. Two of them were trivially beatable by preprocessing, not by modelling:

- **Homoglyphs** replace Latin letters with Cyrillic or Greek lookalikes (е, а, о). Detection: 48% → **84%**.
- **Zero-width spaces** are invisible characters that split every word. Detection: 14% → **79%**.

The fix is a normalisation step that keeps a character-index map, so the highlights still line up with what the user pasted. **Paraphrasing** remains the hardest attack: about a third of paraphrased AI text gets through.

## Choosing colours by the error you fear

The UI colours sentences green, yellow and red. The plan said 0.4/0.7. On val, that coloured **20% of human sentences yellow and 6% red**. Since a false accusation is the worst outcome, I moved the bands to 0.5/0.8. Red human sentences halved to 3.3%, while 62% of AI sentences stay red. Thresholds are a product decision, so make them with the false-positive rate in front of you.

## How short is too short?

I cut test documents to their first N words and re-scored them:

| words | ROC-AUC | humans flagged @0.5 | humans flagged @0.8 |
|---|---|---|---|
| ~43 | 0.891 | 20.9% | 6.8% |
| ~91 | 0.937 | 12.6% | 1.9% |
| ~218 | 0.965 | 6.8% | 0.9% |

Below about 80 words, one in five human texts crosses 0.5. The tool refuses to score under 80 words, and the UI treats short yellow results as weak evidence.

## Takeaways

1. **Measure false positives per population**, not just overall accuracy. A 0.97 AUC detector can still flag a third of one group of writers.
2. **Check that features transfer across sources** before trusting them. Half of my "signals" were corpus artefacts.
3. **Be paranoid about leakage in model-derived features.** It doesn't just inflate scores; it can invert them.
4. **Cheap preprocessing beats some attacks completely.** Others, like paraphrasing, need different ideas.
5. **Explanations change the product.** "Character n-gram model finds AI-like phrasing; 2 AI phrases: …" is something a person can check. "0.87" isn't.

The code, benchmark tables and EDA notebook are in the repo. It has a CLI, a FastAPI service with a small web UI, and an MCP server so it works inside Claude Code.
