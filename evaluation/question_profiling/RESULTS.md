# Module 3 benchmark · 5 December 2026

**Decision.** Keep the existing rules in the live service. Carry CPU MiniLM forward as an experimental complexity fallback. On this dataset it recovered deadline paraphrases at low per-question latency, with about 779 MiB of additional sampled process RSS and a 15.7 s setup cost. Keep narrow lookup eligibility on the current whole-question rules while measuring whether a semantic fallback can safely broaden it.

## Measured results

Both strategies evaluated the same 36 English test questions. The separate reference and calibration splits contained 13 and 16 questions, respectively. The encoder was `sentence-transformers/all-MiniLM-L6-v2` using PyTorch on CPU with two threads. Calibration selected a cosine threshold of 0.35 and a margin of 0.05. The run used Windows and Python 3.13.7.

| Strategy | Correct | Macro F1 | p50 | p95 | Sampled Python RSS increase | Setup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | 17/36 (47.2%) | 0.487 | 0.009 ms | 0.029 ms | <1 MiB | <1 ms |
| Rules + CPU MiniLM | 26/36 (72.2%) | 0.724 | 9.39 ms | 11.16 ms | 779 MiB | 15.74 s |

The encoder ran on the 27 questions the rules left unresolved. Its fallback-only p50 was 9.78 ms and p95 was 11.16 ms. The memory numbers measure sampled Python working set, including framework overhead. Setup includes imports, model loading, and calibration as implemented in the benchmark runner.

Both strategies recognized 3 of the 8 valid narrow deadline lookups and produced 0 false positives among the 28 other questions. They share the same narrow lookup rule by design, so this result measures that rule's behavior.

| Test question | Expected | Rules | Rules + MiniLM |
| --- | --- | --- | --- |
| By when do we need to submit? | Direct lookup | Unknown | Direct lookup |
| My college has an exemption. Am I covered by the revised cutoff? | Conditional reasoning | Unknown | Conditional reasoning |
| What is the submission deadline and which teams qualify for extensions? | Evidence synthesis | Unknown | Direct lookup |

MiniLM got 9/12 direct lookups, 6/8 conditional questions, and 6/8 synthesis questions correct. It also assigned an intent to 3/8 questions labeled `unknown`. This makes the trade-off visible. A fallback recovers useful paraphrases, while the planner still needs to handle ambiguity and preserve conservative retrieval eligibility.

## Ollama comparison

`qwen3.5:4b` was installed locally. Automatic review blocked an incidental connection to an external telemetry host during the benchmark run. No LLM metrics were recorded. The reproduction command in the README is available for an environment where the runtime's network behavior is approved.

These measurements are an initial engineering comparison on a small, handcrafted test set with one request at a time. The results do not establish how either strategy behaves on production questions or under concurrent load.

Raw measurements and per-question predictions are available in [rules.json](results/rules.json) and [encoder.json](results/encoder.json).
