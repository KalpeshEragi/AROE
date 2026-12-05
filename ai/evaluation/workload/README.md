# Output token workload predictor

Predicts the mean number of output tokens for a prompt and a supported target model. This is an offline Module 4 experiment; it is not yet integrated into the engine scheduler.

## Data and attribution

CASTILLO by Daniel F. Perez-Ramirez, Dejan Kostic and Magnus Boman:
- Dataset: https://huggingface.co/datasets/danfperam/castillo
- Paper: https://arxiv.org/abs/2505.16881
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Pinned revision: `fb93f412e6bed3f3b834f0ded23e0865c286ed6c`

The sanitized configuration removes detected degenerate responses and recomputes labels. The target is `output_mean`, not the length of an individual future completion. Repeated responses are correlated observations. Input tokens are supplied as a counted feature, not predicted. The model artifact and derived evaluations are based on this attributed dataset.

## Reproduce

From `ai/`, in a Python environment with the evaluation dependencies installed:

```sh
python -m pip install -r evaluation/workload/requirements.txt
python evaluation/workload/download.py --data-dir /path/outside/repo/castillo
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python evaluation/workload/train.py --data-dir /path/outside/repo/castillo --out evaluation/workload/results
```

The download is about 679 MB. Never combine the Hugging Face `full` split with its component splits: that duplicates records.

## Evaluation design

Pool the three source files, remove duplicate sample IDs and invalid targets, and regroup by connected prompt ID and normalized text. Split groups approximately 70/15/15 with fixed seeds. Every model's version of a prompt stays in the same partition. Save row assignments for reproducibility.

Compare global and per-model median baselines with Ridge regression (TF-IDF text, model identity and scaled structured features) and histogram gradient boosting (model identity and structured features). Select hyperparameters using validation MAE only, freeze the choice, and evaluate once on test. Candidate models are retained in memory; the selected estimator is saved without refitting on validation data.

Excluded from prediction inputs: answer text, output lengths/statistics, generation time, source dataset name, prompt IDs and dataset category labels. Category provenance is not sufficiently established for a production input. Training labels and prediction features remain separate.

Report MAE, RMSE, R-squared, median relative error, fraction within 20%, material underestimation, per-model and per-length results, and prediction latency. Individual-generation errors are also reported to expose variability hidden by mean-response labels.

## Limitations

Results cover held-out prompts for models present in training. They do not establish generalization to unseen model versions, quantizations, decoding settings, long retrieved document contexts, audio tasks, or degenerate outputs. The inference script rejects unseen model names. Validate and calibrate using AROE executions before using predictions for scheduling. These predictions are not hard limits or safety guarantees.

Load the saved joblib artifact only from a trusted source. `predict.py --help` documents the command-line interface. `results/metrics.json` contains supported model names and measured results; `results/model.joblib` contains the selected estimator.
