# Contributing to AIDetect

Thanks for helping. Bug reports, new evaluation data and lexicon fixes are all welcome.

## Set up

```bash
git clone https://github.com/prajjwalkumarpanzade/Ai-Detect.git aidetect && cd aidetect
python -m venv .venv
.venv\Scripts\activate             # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev,model,api]"
pytest -q                          # all tests should pass before and after your change
```

The tests do not need the datasets or a trained model.

## Ground rules

- **Never commit data or models.** `data/` and `models/` are git-ignored. Some sources carry licences (for example CC-BY-SA) or have no stated licence, so only download scripts belong in the repo.
- **Lexicon changes need evidence.** Before you add or re-weight a rule in `aidetect/lexicon.yaml`, run `python scripts/validate_lexicon.py`. A rule must fire clearly more often on AI text than on human text (an AI/human ratio well above 1). Say what the numbers were in your pull request.
- **Report false positives first.** For any change to the model or features, run `python scripts/evaluate.py` and include the false-positive rates on native and non-native human text, not just ROC-AUC. A change that raises AUC but flags more human writers is not an improvement.
- **No pickles from strangers.** Model bundles use joblib (pickle). Do not add code that downloads and loads bundles from untrusted sources.
- **Keep it offline.** Detection must not call an LLM or any network service at inference time.

## Good first contributions

- Evaluation data for domains we don't cover yet: reviews, Reddit, Wikipedia, recipes, and native student essays as a control for the non-native bias result.
- Text from newer generators for the unseen-generator test.
- Better reasons in the explanations: clearer wording, fewer generic messages.
- Accessibility and usability fixes in `aidetect/web/index.html`.

## Pull requests

Keep pull requests small and focused. Describe what changed and how you tested it. If the change affects scores, paste the before and after rows from `reports/benchmark.md`.
