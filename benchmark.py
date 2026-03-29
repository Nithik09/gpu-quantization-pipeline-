from __future__ import annotations

from typing import Iterable, Sequence

import torch

from inference import run_generation
from quantization import load_model_and_tokenizer
from utils import aggregate_metric_rows, build_prompt_batch, format_table, safe_mean


def benchmark_precision(
    model_name: str,
    precision: str,
    batch_sizes: Sequence[int],
    sequence_lengths: Sequence[int],
    max_new_tokens: int = 32,
    warmup_runs: int = 1,
    benchmark_runs: int = 3,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    try:
        # Load each precision once, then reuse it across all batch-size and sequence-length runs.
        model, tokenizer = load_model_and_tokenizer(model_name=model_name, precision=precision)
    except Exception as exc:
        return [{"precision": precision, "status": "skipped", "reason": str(exc)}]

    for batch_size in batch_sizes:
        for sequence_length in sequence_lengths:
            # Build synthetic prompts with roughly comparable token counts for each scenario.
            prompts = build_prompt_batch(batch_size=batch_size, sequence_length=sequence_length)
            for _ in range(warmup_runs):
                run_generation(model=model, tokenizer=tokenizer, prompts=prompts, max_new_tokens=max_new_tokens)

            latencies = []
            throughputs = []
            memories = []
            sample_output = ""
            for _ in range(benchmark_runs):
                metrics = run_generation(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                )
                latencies.append(float(metrics["latency_ms"]))
                throughputs.append(float(metrics["throughput_tokens_per_sec"]))
                if metrics["peak_memory_mb"] is not None:
                    memories.append(float(metrics["peak_memory_mb"]))
                sample_output = str(metrics["decoded_text"][0])

            results.append(
                {
                    "precision": precision,
                    "batch_size": batch_size,
                    "sequence_length": sequence_length,
                    "latency_ms": safe_mean(latencies),
                    "throughput_tokens_per_sec": safe_mean(throughputs),
                    "peak_memory_mb": safe_mean(memories) if memories else None,
                    "sample_output": sample_output,
                    "status": "ok",
                }
            )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def benchmark_all_precisions(
    model_name: str,
    precisions: Iterable[str],
    batch_sizes: Sequence[int],
    sequence_lengths: Sequence[int],
    max_new_tokens: int = 32,
    warmup_runs: int = 1,
    benchmark_runs: int = 3,
) -> list[dict[str, object]]:
    all_results: list[dict[str, object]] = []
    for precision in precisions:
        all_results.extend(
            benchmark_precision(
                model_name=model_name,
                precision=precision,
                batch_sizes=batch_sizes,
                sequence_lengths=sequence_lengths,
                max_new_tokens=max_new_tokens,
                warmup_runs=warmup_runs,
                benchmark_runs=benchmark_runs,
            )
        )
    return all_results


def render_detailed_table(results: Sequence[dict[str, object]]) -> str:
    headers = ["Precision", "Batch", "Seq Len", "Latency (ms)", "Memory (MB)", "Throughput tok/s"]
    rows = []
    for result in results:
        if result.get("status") != "ok":
            rows.append([str(result["precision"]).upper(), "-", "-", "skipped", "-", str(result.get("reason", ""))])
            continue
        rows.append(
            [
                str(result["precision"]).upper(),
                result["batch_size"],
                result["sequence_length"],
                f"{float(result['latency_ms']):.2f}",
                "n/a" if result["peak_memory_mb"] is None else f"{float(result['peak_memory_mb']):.2f}",
                f"{float(result['throughput_tokens_per_sec']):.2f}",
            ]
        )
    return format_table(headers, rows)


def render_summary_table(results: Sequence[dict[str, object]]) -> str:
    headers = ["Precision", "Latency (ms)", "Memory (MB)", "Throughput tok/s"]
    return format_table(headers, aggregate_metric_rows(results))