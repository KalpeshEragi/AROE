# Module 3 question profiling benchmark

Compare the production rules with two alternatives that classify questions the rules mark `unknown`. Both alternatives leave the narrow lookup signal to the same production rules. The benchmark runs independently of FastAPI.

| Entry | Purpose |
| --- | --- |
| `questions.tsv` | Handwritten English questions with expected complexity and narrow-lookup labels. |
| `benchmark.py` | Runs one strategy per process and records per-question predictions and timings. |
| `RESULTS.md` | Records the first measured comparison and the resulting decision. |
| `results/` | Stores raw timings and predictions for completed runs. |
| `README.md` | Explains the dataset, measurement protocol, and reproduction steps. |

## Protocol

- **Rules** calls the existing `profile_question()`.
- **Rules + encoder** uses CPU MiniLM for unresolved questions. It scores each class by the closest normalized reference embedding. Similarity and separation thresholds are selected by macro F1 on the calibration split. Ties favor higher thresholds.
- **Rules + LLM** sends unresolved questions to a warmed local Ollama model with a four-label JSON schema. It classifies one question at a time with thinking disabled and temperature zero.
- The reference examples form the encoder's lookup set. The calibration and test questions are separate. Accuracy and latency are reported on the test split. The LLM gets label definitions and no reference or calibration examples.
- Wall-clock latency includes the rules and any fallback work. Model setup and warmup are reported separately. p95 uses the nearest-rank percentile. Python process RSS is sampled before and after each request, so brief spikes between samples may be missed. Ollama reports resident size and VRAM separately from the benchmark client's RSS.
- The test set is small, authored for this experiment, and focused on English policy questions. It measures classification with one request at a time. It gives no measure of overall answer quality, retrieval accuracy, or concurrency behavior.

## Reproduce on Windows

Use a Python environment with AROE and `sentence-transformers` installed. The encoder reads its model from the local Hugging Face cache. The LLM needs an Ollama server and the specified model already installed.

```powershell
$env:PYTHONPATH = "src"
$bench = "evaluation/question_profiling/benchmark.py"
python $bench rules --output evaluation/question_profiling/results/rules.json
python $bench encoder --output evaluation/question_profiling/results/encoder.json
python $bench llm --ollama-model qwen3.5:4b --output evaluation/question_profiling/results/llm.json
```

## Runner functions

| Function | What it does |
| --- | --- |
| `main()` | Selects the strategy, measures setup, and saves a JSON report. |
| `read_questions()` | Reads the reference, calibration, and test rows. |
| `prepare_encoder()` | Loads MiniLM, embeds the reference questions, and tunes abstention thresholds on calibration questions. |
| `choose_label()` | Accepts the top class when its similarity and margin clear both thresholds. |
| `prepare_llm()` | Prepares the Ollama request, warms the model, and reads its runtime residency. |
| `evaluate()` | Records each test prediction, narrow flag, fallback use, and elapsed time. |
| `summarize()` | Counts correct predictions and lookup outcomes and aggregates latency and macro F1. |
| `latency()` | Calculates p50 and p95 in milliseconds. |
| `macro_f1()` | Averages F1 across the four labels. |
