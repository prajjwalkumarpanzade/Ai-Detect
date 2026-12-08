# Benchmark (document level)

Docs: test 4,000 · unseen generators 1,000 · attacks 1,100 · non-native humans 2,000. Scores are the length-weighted mean of smoothed sentence scores.

## Held-out test topics

| system | ROC-AUC all | AUC HC3 | AUC RAID | F1@0.5 | TPR @ 1% FPR | FPR@0.5 | TPR@0.5 | FPR@0.7 |
|---|---|---|---|---|---|---|---|---|
| heuristic | 0.706 | 0.829 | 0.603 | 0.000 | 0.118 | 0.000 | 0.000 | 0.000 |
| tfidf-lr | 0.956 | 0.990 | 0.901 | 0.892 | 0.656 | 0.106 | 0.891 | 0.015 |
| detector-full | 0.978 | 0.995 | 0.953 | 0.927 | 0.822 | 0.041 | 0.899 | 0.007 |
| detector-nobias | 0.967 | 0.992 | 0.925 | 0.911 | 0.694 | 0.064 | 0.889 | 0.017 |

## False positives on humans (lower is better)

| system | native FPR@0.5 | non-native FPR@0.5 | native FPR@0.7 | non-native FPR@0.7 | non-native FPR @ native-1% threshold |
|---|---|---|---|---|---|
| heuristic | 0.000 | 0.000 | 0.000 | 0.000 | 0.035 |
| tfidf-lr | 0.106 | 0.367 | 0.015 | 0.120 | 0.090 |
| detector-full | 0.041 | 0.312 | 0.007 | 0.123 | 0.147 |
| detector-nobias | 0.064 | 0.301 | 0.017 | 0.121 | 0.077 |

## Unseen generators (never in training)

| system | ROC-AUC vs test humans | TPR@0.5 cohere-chat | TPR@0.5 gpt4 | TPR@0.5 mistral-chat |
|---|---|---|---|---|
| heuristic | 0.848 | 0.000 | 0.000 | 0.000 |
| tfidf-lr | 0.971 | 0.821 | 0.965 | 0.973 |
| detector-full | 0.977 | 0.729 | 0.826 | 0.954 |
| detector-nobias | 0.975 | 0.801 | 0.948 | 0.963 |

## Adversarial attacks: AI text still detected (TPR@0.5)

| attack | heuristic | tfidf-lr | detector-full | detector-nobias |
|---|---|---|---|---|
| alternative_spelling | 0.000 | 0.880 | 0.820 | 0.860 |
| article_deletion | 0.000 | 0.870 | 0.770 | 0.820 |
| homoglyph | 0.000 | 0.240 | 0.240 | 0.480 |
| insert_paragraphs | 0.000 | 0.910 | 0.830 | 0.840 |
| number | 0.000 | 0.900 | 0.860 | 0.880 |
| paraphrase | 0.000 | 0.740 | 0.640 | 0.660 |
| perplexity_misspelling | 0.000 | 0.880 | 0.800 | 0.850 |
| synonym | 0.000 | 0.740 | 0.680 | 0.810 |
| upper_lower | 0.000 | 0.770 | 0.790 | 0.770 |
| whitespace | 0.000 | 0.820 | 0.800 | 0.850 |
| zero_width_space | 0.000 | 1.000 | 0.840 | 0.140 |
