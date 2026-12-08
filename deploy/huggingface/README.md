---
title: AIDetect
emoji: 🔍
colorFrom: blue
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
pinned: false
license: mit
short_description: Sentence-level, explainable AI-text detector
---

# AIDetect

Paste text and see, sentence by sentence, how AI-like it looks and why. No LLM is involved: AIDetect uses validated phrase rules, writing-rhythm features and a small calibrated XGBoost model, all on CPU. Text is analysed in memory and never stored.

- **Code, benchmark and limitations:** https://github.com/prajjwalkumarpanzade/Ai-Detect
- **Run it locally:** `pip install "aidetect-offline[model,api]"`, then `aidetect download-model`, then `aidetect-server`

> **Scores are hints, not proof.** About 29% of essays by non-native English writers score above 0.5, and paraphrased AI text is often missed. Do not use this to accuse anyone.
