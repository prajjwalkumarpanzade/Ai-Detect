---
title: AIDetect
emoji: 🔍
colorFrom: blue
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Sentence-level, explainable AI-text detector
---

# AIDetect

Paste text and see, sentence by sentence, how AI-like it looks and why. No LLM is involved: AIDetect uses validated phrase rules, writing-rhythm features and a small calibrated XGBoost model. Text is analysed in memory and never stored.

- **Code, benchmark and limitations:** https://github.com/prajjwalkumarpanzade/Ai-Detect
- **Run it locally:** `pip install "aidetect-offline[model,api]"`, then `aidetect download-model`, then `aidetect-server`
- **API:** `POST /detect` with `{"text": "..."}` (see `/docs`)

> **Scores are hints, not proof.** About 29% of essays by non-native English writers score above 0.5, and paraphrased AI text is often missed. Do not use this to accuse anyone.
