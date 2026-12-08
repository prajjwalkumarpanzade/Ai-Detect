# Accuracy vs text length (document level, test split + ELLIPSE)

1,600 test docs, 400 non-native essays, each cut to its first N words at a sentence boundary.

| max words   |   median words |   ROC-AUC |   native FPR@0.5 |   native FPR@0.8 |   AI TPR@0.5 |   non-native FPR@0.5 |
|:------------|---------------:|----------:|-----------------:|-----------------:|-------------:|---------------------:|
| 30          |             43 |     0.891 |            0.209 |            0.068 |        0.824 |                0.342 |
| 50          |             62 |     0.911 |            0.154 |            0.036 |        0.841 |                0.322 |
| 80          |             91 |     0.937 |            0.126 |            0.019 |        0.861 |                0.338 |
| 120         |            129 |     0.946 |            0.105 |            0.012 |        0.878 |                0.305 |
| 200         |            202 |     0.952 |            0.08  |            0.009 |        0.879 |                0.278 |
| full        |            218 |     0.965 |            0.068 |            0.009 |        0.894 |                0.285 |
