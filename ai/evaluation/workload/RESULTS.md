# CASTILLO output-length predictor: first experiment

Dataset: sanitized CASTILLO, pinned revision `fb93f412e6bed3f3b834f0ded23e0865c286ed6c`, CC BY 4.0. Attribution and reproduction commands are in README.md.

139,653 rows; 11,395 prompt IDs; 11,386 connected groups after also merging identical normalized prompt text. Grouped partitions: 97,913 train, 20,849 validation, 20,891 test. No prompt group overlaps partitions. The target is mean output tokens across retained completions.

Six ML configurations were compared on validation only: Ridge alpha 1, 10, 100; histogram gradient boosting with (leaf count, L2) pairs (15, 10), (31, 10), (31, 100). The selected model used 31 leaves, L2=100, 200 iterations and learning rate 0.08. It was frozen before test evaluation.

| Test metric | Per-model median baseline | Selected model |
| --- | ---: | ---: |
| MAE, tokens | 214.54 | 166.56 |
| RMSE, tokens | 316.80 | 247.42 |
| Within 20% of target | 26.93% | 35.84% |
| Median relative error | 38.82% | 30.44% |
| Underestimation by more than 20% | 33.22% | 23.73% |

Test MAE improved by 22.36%. R-squared is 0.356. Single-row prediction median latency was 3.24 ms on the execution host; this excludes caller-side feature construction and is not a measurement on the user's laptop. Training ran on CPU. The selected model is about 294 KiB compressed.

This is a useful baseline improvement, not yet a precise scheduler estimate. Sanitization omits degenerate responses. Mean-response prediction is easier than predicting a single stochastic completion; the latter is reported separately in metrics.json. Neither metric establishes accuracy on AROE document/audio workloads, unseen models or quantizations. Continue development with separate data or a new test set; do not tune against this exposed test set.

Full metrics and per-model/per-length breakdowns: results/metrics.json. Saved estimator: results/model.joblib. Raw CSV split assignments and test predictions are generated locally and excluded from Git; rerun the pinned experiment to reproduce them.

A significant failure is short answers (<128 mean tokens): only 1.15% fall within 20%, and median relative error is 358%. The selected model overpredicts this bucket severely. It should not be deployed for short-answer routing. Individual-generation MAE is 181.28 tokens and within-20% is 31.86%.
