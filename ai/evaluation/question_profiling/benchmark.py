import argparse
import csv
import json
import math
import platform
from collections import Counter
from collections.abc import Callable
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import psutil

from aroe.profiling import profile_question
from aroe.profiling.preferences import extract_preferences

DATASET = Path(__file__).with_name("questions.tsv")
KNOWN = ("direct_lookup", "conditional_reasoning", "evidence_synthesis")
LABELS = (*KNOWN, "unknown")


def read_questions():
    with DATASET.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def macro_f1(expected, predicted):
    pairs = Counter(zip(expected, predicted, strict=True))
    scores = []
    for label in LABELS:
        correct = pairs[label, label]
        denominator = expected.count(label) + predicted.count(label)
        scores.append(2 * correct / denominator if denominator else 0.0)
    return mean(scores)


def choose_label(scores, threshold, margin):
    (score, label), (second_score, _) = scores[:2]
    if score < threshold or score - second_score < margin:
        return "unknown"
    return label


def prepare_encoder(rows, model_id, threads):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    model = SentenceTransformer(model_id, device="cpu", local_files_only=True)
    references = [row for row in rows if row["split"] == "reference"]
    reference_vectors = model.encode([row["question"] for row in references], normalize_embeddings=True)
    indices = {label: [i for i, row in enumerate(references) if row["label"] == label] for label in KNOWN}

    def rank(task):
        vector = model.encode(task, normalize_embeddings=True)
        similarities = reference_vectors @ vector
        return sorted(((float(max(similarities[indices[label]])), label) for label in KNOWN), reverse=True)

    calibration = [row for row in rows if row["split"] == "calibration"]
    expected = [row["label"] for row in calibration]
    evidence = []
    for row in calibration:
        profile = profile_question(row["question"])
        task, _ = extract_preferences(row["question"])
        evidence.append((profile.complexity, rank(task) if profile.complexity == "unknown" else None))

    def calibration_score(pair):
        predicted = [known if scores is None else choose_label(scores, *pair) for known, scores in evidence]
        return macro_f1(expected, predicted), *pair

    threshold, margin = max(product((0.25, 0.35, 0.45, 0.55, 0.65), (0.0, 0.05, 0.10, 0.15)),
                            key=calibration_score)

    def classify(task):
        return choose_label(rank(task), threshold, margin)

    return classify, {"model": model_id, "cpu_threads": threads, "threshold": threshold, "margin": margin}


def prepare_llm(stack, base_url, model):
    import httpx

    client = stack.enter_context(httpx.Client(base_url=base_url, timeout=90, trust_env=False))
    available = client.get("/api/tags").raise_for_status().json()["models"]
    if model not in {entry["name"] for entry in available}:
        raise RuntimeError(f"Ollama model is not installed: {model}")
    before = client.get("/api/ps").raise_for_status().json()["models"]
    schema = {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": LABELS}},
        "required": ["label"],
        "additionalProperties": False,
    }
    prompt = (
        "Classify the user's task. Return one JSON label. "
        "direct_lookup asks for a single explicit fact. conditional_reasoning asks whether a rule "
        "or exception applies to a situation. evidence_synthesis requests comparisons, consolidation "
        "of multiple facts, or both a fact and analysis. unknown means the task is unclear or underspecified."
    )
    load_times = []

    def classify(task):
        data = client.post("/api/chat", json={
            "model": model,
            "stream": False,
            "think": False,
            "format": schema,
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": task}],
            "options": {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 48},
        }).raise_for_status().json()
        load_times.append(data.get("load_duration", 0) / 1_000_000)
        label = json.loads(data["message"]["content"])["label"]
        if label not in LABELS:
            raise ValueError(f"Unexpected classification: {label}")
        return label

    started = perf_counter()
    classify("How much does registration cost?")
    metadata = {
        "model": model,
        "model_was_resident": any(entry["name"] == model for entry in before),
        "warmup_ms": (perf_counter() - started) * 1000,
        "warmup_load_ms": load_times[0],
    }

    def residency():
        models = client.get("/api/ps").raise_for_status().json()["models"]
        resident = next((entry for entry in models if entry["name"] == model), None)
        if resident is not None:
            metadata["ollama_resident_reported_bytes"] = resident["size"]
            metadata["ollama_vram_bytes"] = resident["size_vram"]

    return classify, metadata, residency


def evaluate(rows, fallback: Callable[[str], str] | None, process):
    records = []
    rss = process.memory_info().rss
    for row in rows:
        started = perf_counter()
        profile = profile_question(row["question"])
        used_fallback = fallback is not None and profile.complexity == "unknown"
        predicted = profile.complexity
        if used_fallback:
            task, _ = extract_preferences(row["question"])
            predicted = fallback(task)
        elapsed_ms = (perf_counter() - started) * 1000
        records.append({
            "question": row["question"], "expected": row["label"], "predicted": predicted,
            "expected_narrow": row["narrow"] == "yes", "predicted_narrow": profile.narrow_lookup is not None,
            "fallback": used_fallback, "latency_ms": elapsed_ms,
        })
        rss = max(rss, process.memory_info().rss)
    return records, rss


def latency(values):
    ordered = sorted(values)
    return {"p50": median(ordered), "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]} if ordered else None


def summarize(records):
    expected = [row["expected"] for row in records]
    predicted = [row["predicted"] for row in records]
    return {
        "questions": len(records),
        "correct": sum(a == b for a, b in zip(expected, predicted, strict=True)),
        "macro_f1": macro_f1(expected, predicted),
        "narrow_true_positives": sum(row["expected_narrow"] and row["predicted_narrow"] for row in records),
        "narrow_false_positives": sum(not row["expected_narrow"] and row["predicted_narrow"] for row in records),
        "narrow_positives": sum(row["expected_narrow"] for row in records),
        "fallback_calls": sum(row["fallback"] for row in records),
        "latency_ms": latency([row["latency_ms"] for row in records]),
        "fallback_latency_ms": latency([row["latency_ms"] for row in records if row["fallback"]]),
    }


def main():
    from contextlib import ExitStack

    parser = argparse.ArgumentParser(description="Benchmark Module 3 on labeled English questions.")
    parser.add_argument("strategy", choices=("rules", "encoder", "llm"))
    parser.add_argument("--encoder-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--ollama-model", default="qwen3.5:4b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_questions()
    process = psutil.Process()
    baseline = process.memory_info().rss
    fallback, metadata, residency = None, {}, None
    with ExitStack() as stack:
        started = perf_counter()
        if args.strategy == "encoder":
            fallback, metadata = prepare_encoder(rows, args.encoder_model, args.threads)
        elif args.strategy == "llm":
            fallback, metadata, residency = prepare_llm(stack, args.ollama_url, args.ollama_model)
        setup_ms = (perf_counter() - started) * 1000
        records, rss = evaluate([row for row in rows if row["split"] == "test"], fallback, process)
        if residency:
            residency()
    result = {
        "strategy": args.strategy, "python": platform.python_version(), "platform": platform.system(),
        "setup_ms": setup_ms, "python_sampled_max_rss_bytes": rss,
        "python_sampled_rss_increase_bytes": rss - baseline, "model": metadata,
        "summary": summarize(records), "cases": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
