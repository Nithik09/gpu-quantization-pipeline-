from __future__ import annotations

import time
from typing import Sequence

import torch

from utils import (
    get_gpu_memory_stats,
    get_model_input_device,
    reset_gpu_peak_memory,
    synchronize_if_needed,
)


def run_generation(
    model: torch.nn.Module,
    tokenizer,
    prompts: str | Sequence[str],
    max_new_tokens: int = 32,
) -> dict[str, object]:
    prompt_batch = [prompts] if isinstance(prompts, str) else list(prompts)
    model_device = get_model_input_device(model)
    # Tokenize as a batch so prompt preprocessing matches the benchmark path.
    encoded = tokenizer(prompt_batch, return_tensors="pt", padding=True, truncation=True)
    encoded = {key: value.to(model_device) for key, value in encoded.items()}

    reset_gpu_peak_memory(model_device)
    synchronize_if_needed(model_device)
    start_time = time.perf_counter()
    with torch.inference_mode():
        # Greedy decoding keeps comparisons deterministic across precisions.
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    synchronize_if_needed(model_device)
    latency_seconds = time.perf_counter() - start_time

    prompt_tokens = encoded["input_ids"].shape[1]
    total_output_tokens = generated.shape[1]
    generated_tokens = max(total_output_tokens - prompt_tokens, 1)
    # Throughput is reported in generated tokens per second across the whole batch.
    throughput = (generated_tokens * len(prompt_batch)) / latency_seconds
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    memory = get_gpu_memory_stats(model_device)

    return {
        "decoded_text": decoded,
        "latency_s": latency_seconds,
        "latency_ms": latency_seconds * 1000,
        "throughput_tokens_per_sec": throughput,
        "generated_tokens_per_item": generated_tokens,
        "batch_size": len(prompt_batch),
        "peak_memory_mb": memory["peak_allocated_mb"],
        "memory_device": memory["device"],
    }