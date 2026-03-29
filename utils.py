from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch


DEFAULT_MODEL_NAME = "distilgpt2"
DEFAULT_PROMPT = "Explain how quantization helps large language model inference on GPUs."


@dataclass
class PrecisionSupport:
    precision: str
    supported: bool
    reason: str = ""


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_precision_support(precision: str) -> PrecisionSupport:
    if precision == "fp32":
        return PrecisionSupport(precision=precision, supported=True)
    if precision == "fp16":
        if not torch.cuda.is_available():
            return PrecisionSupport(
                precision=precision,
                supported=False,
                reason="FP16 benchmarking is skipped because CUDA is unavailable.",
            )
        return PrecisionSupport(precision=precision, supported=True)
    if precision == "int8":
        if not torch.cuda.is_available():
            return PrecisionSupport(
                precision=precision,
                supported=False,
                reason="INT8 bitsandbytes quantization requires a CUDA-capable GPU.",
            )
        return PrecisionSupport(precision=precision, supported=True)
    return PrecisionSupport(precision=precision, supported=False, reason="Unknown precision.")


def get_model_input_device(model: torch.nn.Module) -> torch.device:
    if hasattr(model, "device") and getattr(model, "device") is not None:
        device = getattr(model, "device")
        if isinstance(device, torch.device) and device.type != "meta":
            return device
    first_param = next(model.parameters(), None)
    if first_param is None:
        return get_default_device()
    return first_param.device


def synchronize_if_needed(device: torch.device | None = None) -> None:
    active_device = device or get_default_device()
    if active_device.type == "cuda":
        torch.cuda.synchronize(active_device)


def get_gpu_memory_stats(device: torch.device | None = None) -> dict[str, float | str | None]:
    active_device = device or get_default_device()
    if active_device.type != "cuda":
        return {
            "device": str(active_device),
            "allocated_mb": None,
            "peak_allocated_mb": None,
            "reserved_mb": None,
        }
    index = active_device.index if active_device.index is not None else torch.cuda.current_device()
    return {
        "device": f"cuda:{index}",
        "allocated_mb": bytes_to_mb(torch.cuda.memory_allocated(index)),
        "peak_allocated_mb": bytes_to_mb(torch.cuda.max_memory_allocated(index)),
        "reserved_mb": bytes_to_mb(torch.cuda.memory_reserved(index)),
    }


def reset_gpu_peak_memory(device: torch.device | None = None) -> None:
    active_device = device or get_default_device()
    if active_device.type == "cuda":
        index = active_device.index if active_device.index is not None else torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(index)


def bytes_to_mb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return float(value) / (1024 ** 2)


def build_prompt_for_length(target_tokens: int) -> str:
    base_sentence = (
        "Quantization reduces memory traffic, improves cache locality, and can increase inference throughput. "
    )
    words_needed = max(target_tokens * 2, 16)
    repeated = (base_sentence * ((words_needed // len(base_sentence.split())) + 2)).strip()
    return " ".join(repeated.split()[:words_needed])


def build_prompt_batch(batch_size: int, sequence_length: int) -> list[str]:
    prompt = build_prompt_for_length(sequence_length)
    return [f"Sample {index + 1}: {prompt}" for index in range(batch_size)]


def safe_mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def format_number(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def format_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    normalized_rows = [[str(item) for item in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in normalized_rows:
        for index, item in enumerate(row):
            widths[index] = max(widths[index], len(item))
    header_line = " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    separator = "-+-".join("-" * width for width in widths)
    row_lines = [" | ".join(item.ljust(widths[index]) for index, item in enumerate(row)) for row in normalized_rows]
    return "\n".join([header_line, separator, *row_lines])


def aggregate_metric_rows(results: Sequence[dict[str, object]]) -> list[list[str]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for result in results:
        if result.get("status") != "ok":
            continue
        precision = str(result["precision"])
        precision_group = grouped.setdefault(
            precision,
            {"latency_ms": [], "throughput": [], "peak_memory_mb": []},
        )
        precision_group["latency_ms"].append(float(result["latency_ms"]))
        precision_group["throughput"].append(float(result["throughput_tokens_per_sec"]))
        if result.get("peak_memory_mb") is not None:
            precision_group["peak_memory_mb"].append(float(result["peak_memory_mb"]))

    rows: list[list[str]] = []
    for precision, metrics in grouped.items():
        rows.append(
            [
                precision.upper(),
                format_number(safe_mean(metrics["latency_ms"])),
                format_number(safe_mean(metrics["peak_memory_mb"])),
                format_number(safe_mean(metrics["throughput"])),
            ]
        )
    return rows