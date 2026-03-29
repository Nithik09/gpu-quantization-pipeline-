from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmark import benchmark_all_precisions, render_detailed_table, render_summary_table
from inference import run_generation
from lora import attach_lora_adapter, summarize_lora_parameters
from onnx_export import export_model_to_onnx, run_onnx_generation
from pruning import magnitude_prune_model
from quantization import load_model_and_tokenizer
from utils import DEFAULT_MODEL_NAME, DEFAULT_PROMPT, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM quantization and GPU inference optimization demo.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Hugging Face model id to benchmark.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt used for sample inference outputs.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Number of tokens to generate.")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8], help="Batch sizes to benchmark.")
    parser.add_argument(
        "--sequence-lengths",
        nargs="+",
        type=int,
        default=[32, 64, 128],
        help="Approximate prompt token lengths to benchmark.",
    )
    parser.add_argument("--warmup-runs", type=int, default=1, help="Warmup runs before timing.")
    parser.add_argument("--benchmark-runs", type=int, default=3, help="Measured runs per configuration.")
    parser.add_argument("--prune-amount", type=float, default=0.2, help="Global magnitude pruning ratio.")
    parser.add_argument("--skip-pruning", action="store_true", help="Skip the pruning demonstration.")
    parser.add_argument("--skip-lora", action="store_true", help="Skip the LoRA adapter demonstration.")
    parser.add_argument("--skip-onnx", action="store_true", help="Skip ONNX export and ONNX Runtime inference.")
    return parser.parse_args()


def load_fp32_baseline(model_name: str):
    return load_model_and_tokenizer(model_name, precision="fp32")


def ensure_supported_python() -> None:
    if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
        version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        raise RuntimeError(
            "This project targets Python 3.10-3.12 because the PyTorch, bitsandbytes, "
            f"and ONNX Runtime stack is not yet consistently available on Python {version}."
        )


def main() -> None:
    args = parse_args()
    ensure_supported_python()
    seed_everything(42)

    # First collect the benchmark matrix across precisions, batch sizes, and prompt lengths.
    benchmark_results = benchmark_all_precisions(
        model_name=args.model,
        precisions=["fp32", "fp16", "int8"],
        batch_sizes=args.batch_sizes,
        sequence_lengths=args.sequence_lengths,
        max_new_tokens=args.max_new_tokens,
        warmup_runs=args.warmup_runs,
        benchmark_runs=args.benchmark_runs,
    )

    print("\n=== Precision Summary ===")
    print(render_summary_table(benchmark_results))
    print("\n=== Detailed Benchmark Matrix ===")
    print(render_detailed_table(benchmark_results))

    # Use a fresh FP32 model for each feature demo so pruning and LoRA do not affect later steps.
    fp32_model, tokenizer = load_fp32_baseline(args.model)
    baseline = run_generation(fp32_model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)
    print("\n=== FP32 Sample Output ===")
    print(baseline["decoded_text"][0])

    if not args.skip_pruning:
        fp32_model, tokenizer = load_fp32_baseline(args.model)
        pruning_stats = magnitude_prune_model(fp32_model, amount=args.prune_amount)
        pruned = run_generation(fp32_model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)
        print("\n=== Pruning Demo ===")
        print(
            f"Applied magnitude pruning: requested={pruning_stats['amount_requested']:.2f}, "
            f"global_sparsity={pruning_stats['global_sparsity']:.4f}, "
            f"latency_ms={pruned['latency_ms']:.2f}"
        )

    if not args.skip_lora:
        fp32_model, tokenizer = load_fp32_baseline(args.model)
        lora_model = attach_lora_adapter(fp32_model)
        lora_stats = summarize_lora_parameters(lora_model)
        lora_output = run_generation(lora_model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)
        print("\n=== LoRA Demo ===")
        print(
            f"trainable_parameters={int(lora_stats['trainable_parameters'])}, "
            f"total_parameters={int(lora_stats['total_parameters'])}, "
            f"trainable_ratio={lora_stats['trainable_ratio']:.6f}"
        )
        print(lora_output["decoded_text"][0])

    if not args.skip_onnx:
        fp32_model, tokenizer = load_fp32_baseline(args.model)
        export_path = str(Path("model_artifacts") / f"{args.model.replace('/', '_')}.onnx")
        onnx_path = export_model_to_onnx(fp32_model, tokenizer, export_path)
        onnx_output = run_onnx_generation(
            onnx_path=onnx_path,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=min(args.max_new_tokens, 16),
        )
        print("\n=== ONNX Runtime Demo ===")
        print(f"providers={', '.join(onnx_output['providers'])}")
        print(onnx_output["generated_text"][0])


if __name__ == "__main__":
    main()