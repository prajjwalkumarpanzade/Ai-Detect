# Benchmark (document level)

Docs: test 4,148 · unseen generators 1,000 · attacks 1,100 · non-native humans 2,000. Scores are the length-weighted mean of smoothed sentence scores.

## Held-out test topics

| system | ROC-AUC all | AUC hc3 | AUC raid | AUC social | F1@0.5 | TPR @ 1% FPR | FPR@0.5 | TPR@0.5 | FPR@0.7 |
|---|---|---|---|---|---|---|---|---|---|
| heuristic | 0.706 | 0.849 | 0.599 | 0.498 | 0.001 | 0.122 | 0.000 | 0.000 | 0.000 |
| tfidf-lr | 0.949 | 0.986 | 0.895 | 0.920 | 0.884 | 0.595 | 0.122 | 0.888 | 0.019 |
| detector-full | 0.973 | 0.993 | 0.948 | 0.926 | 0.916 | 0.770 | 0.049 | 0.886 | 0.012 |
| detector-nobias | 0.962 | 0.989 | 0.921 | 0.928 | 0.897 | 0.687 | 0.072 | 0.872 | 0.019 |

## Social posts (LinkedIn-style)

| system | ROC-AUC | human FPR@0.5 | human FPR@0.8 | AI TPR@0.5 | AI TPR@0.8 |
|---|---|---|---|---|---|
| heuristic | 0.498 | 0.000 | 0.000 | 0.000 | 0.000 |
| tfidf-lr | 0.920 | 0.097 | 0.014 | 0.763 | 0.197 |
| detector-full | 0.926 | 0.056 | 0.028 | 0.618 | 0.303 |
| detector-nobias | 0.928 | 0.042 | 0.028 | 0.684 | 0.263 |

## False positives on humans (lower is better)

| system | native FPR@0.5 | non-native FPR@0.5 | native FPR@0.7 | non-native FPR@0.7 | non-native FPR @ native-1% threshold |
|---|---|---|---|---|---|
| heuristic | 0.000 | 0.000 | 0.000 | 0.000 | 0.034 |
| tfidf-lr | 0.122 | 0.378 | 0.019 | 0.117 | 0.070 |
| detector-full | 0.049 | 0.303 | 0.012 | 0.123 | 0.112 |
| detector-nobias | 0.072 | 0.288 | 0.019 | 0.110 | 0.074 |

## Unseen generators (never in training)

| system | ROC-AUC vs test humans | TPR@0.5 cohere-chat | TPR@0.5 gpt4 | TPR@0.5 mistral-chat |
|---|---|---|---|---|
| heuristic | 0.857 | 0.000 | 0.000 | 0.000 |
| tfidf-lr | 0.963 | 0.829 | 0.913 | 0.971 |
| detector-full | 0.970 | 0.709 | 0.791 | 0.946 |
| detector-nobias | 0.969 | 0.777 | 0.896 | 0.952 |

## Adversarial attacks: AI text still detected (TPR@0.5)

| attack | heuristic | tfidf-lr | detector-full | detector-nobias |
|---|---|---|---|---|
| alternative_spelling | 0.000 | 0.870 | 0.790 | 0.800 |
| article_deletion | 0.000 | 0.840 | 0.780 | 0.790 |
| homoglyph | 0.000 | 0.820 | 0.810 | 0.830 |
| insert_paragraphs | 0.000 | 0.870 | 0.830 | 0.840 |
| number | 0.000 | 0.890 | 0.870 | 0.860 |
| paraphrase | 0.000 | 0.770 | 0.640 | 0.640 |
| perplexity_misspelling | 0.000 | 0.870 | 0.810 | 0.820 |
| synonym | 0.000 | 0.750 | 0.640 | 0.710 |
| upper_lower | 0.000 | 0.790 | 0.760 | 0.770 |
| whitespace | 0.000 | 0.780 | 0.770 | 0.790 |
| zero_width_space | 0.000 | 0.840 | 0.790 | 0.810 |
