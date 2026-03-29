# LLM Quantization & GPU Inference Optimization

This project demonstrates how to optimize small language model inference with precision reduction, magnitude-based pruning, LoRA adapters, and ONNX Runtime. It is intentionally modular so each optimization technique can be discussed independently in an interview or extended into a larger benchmarking setup.

## What quantization is

Quantization reduces the numerical precision used to store weights and activations. Instead of keeping every parameter in 32-bit floating point format, the model can use 16-bit or 8-bit representations. Lower precision reduces memory pressure and often improves effective throughput because the GPU moves less data between memory and compute units.

## Why quantization improves GPU performance

The main bottleneck for transformer inference is often memory bandwidth rather than raw arithmetic. Quantization helps because:

- Smaller weights reduce VRAM usage.
- Lower memory traffic improves cache behavior.
- More of the model can stay resident on the GPU.
- Smaller tensors make it easier to scale batch size.

FP16 is a common default on modern GPUs because it usually preserves output quality while cutting memory roughly in half. INT8 pushes compression further and can improve throughput more, especially when using optimized kernels such as bitsandbytes.

## Project layout

- `main.py`: Entry point that runs benchmarks and demos pruning, LoRA, and ONNX Runtime.
- `quantization.py`: Model and tokenizer loading for FP32, FP16, and INT8.
- `inference.py`: Prompt tokenization, generation, timing, and GPU memory tracking.
- `benchmark.py`: Benchmark loops and comparison table rendering.
- `pruning.py`: Simple magnitude-based global pruning.
- `lora.py`: LoRA adapter setup using PEFT.
- `onnx_export.py`: ONNX export and ONNX Runtime inference.
- `utils.py`: Shared helpers for devices, prompt generation, formatting, and aggregation.

## Setup

Recommended Python version: 3.10, 3.11, or 3.12.

Python 3.14 is too new for a reliable install of the current PyTorch plus bitsandbytes plus ONNX Runtime stack, so create the environment with Python 3.10-3.12.

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the benchmark:

```bash
python main.py --model distilgpt2
```

Optional examples:

```bash
python main.py --model facebook/opt-125m --max-new-tokens 24
python main.py --skip-onnx
python main.py --batch-sizes 1 4 8 --sequence-lengths 32 64 128
```

## What gets measured

The benchmark compares:

- Precision levels: FP32, FP16, INT8
- Batch sizes: 1, 4, 8
- Prompt lengths: 32, 64, 128 tokens
- Latency per inference
- Throughput in generated tokens per second
- Peak GPU memory usage via `torch.cuda.max_memory_allocated`

## Pruning

The pruning module applies global L1 magnitude pruning. It removes low-magnitude weights across the model and reports resulting sparsity. This is a simple baseline that is easy to explain in interviews.

## LoRA

LoRA adds low-rank adapters to attention projections instead of fine-tuning the full model. In this project the adapters are attached and evaluated without training so the code path is ready for parameter-efficient fine-tuning experiments.

## ONNX Runtime

The project exports the FP32 model to ONNX and runs greedy decoding with ONNX Runtime. This provides a clean baseline for discussing framework portability and inference engine tradeoffs.

## Results and observations

Expected observations after running on a CUDA GPU:

- FP16 should reduce memory usage significantly versus FP32.
- INT8 should reduce memory further and may improve throughput when bitsandbytes kernels are available.
- Larger batch sizes usually improve throughput until memory bandwidth or VRAM becomes the bottleneck.
- Pruning can reduce the parameter footprint, but unstructured pruning does not always improve latency unless kernels are sparsity-aware.
- LoRA is mainly a fine-tuning efficiency technique rather than an inference acceleration technique.
- ONNX Runtime can provide stable deployment behavior and may outperform eager PyTorch in some environments.

Fill in your measured numbers after execution using the generated summary table:

| Precision | Latency (ms) | Memory (MB) | Throughput (tok/s) |
|-----------|--------------|-------------|--------------------|
| FP32      | run project  | run project | run project        |
| FP16      | run project  | run project | run project        |
| INT8      | run project  | run project | run project        |

## Interview talking points

- Quantization is a practical way to reduce VRAM usage and improve throughput for transformer inference.
- Benchmarking must include both latency and throughput because they can move in opposite directions as batch size changes.
- INT8 quantization and ONNX export are deployment-oriented optimizations.
- Pruning and LoRA solve different problems: pruning targets model sparsity, while LoRA targets efficient adaptation.