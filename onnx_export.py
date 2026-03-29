from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch


class CausalLMLogitsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_model_to_onnx(model: torch.nn.Module, tokenizer, output_path: str) -> str:
    export_path = Path(output_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    # Export a logits-only wrapper so ONNX Runtime can drive decoding outside PyTorch.
    wrapper = CausalLMLogitsWrapper(model.cpu()).eval()
    sample = tokenizer("ONNX export validation prompt.", return_tensors="pt")
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            export_path.as_posix(),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size", 1: "sequence_length"},
            },
            opset_version=18,
        )
    return str(export_path)


def run_onnx_generation(
    onnx_path: str,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)
    encoded = tokenizer(prompt, return_tensors="np")
    input_ids = encoded["input_ids"].astype(np.int64)
    attention_mask = encoded["attention_mask"].astype(np.int64)

    # Run a simple greedy loop so the ONNX path mirrors the PyTorch generation demo.
    for _ in range(max_new_tokens):
        logits = session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        next_token = np.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(np.int64)
        input_ids = np.concatenate([input_ids, next_token], axis=1)
        attention_mask = np.concatenate(
            [attention_mask, np.ones((attention_mask.shape[0], 1), dtype=np.int64)],
            axis=1,
        )

    return {
        "providers": session.get_providers(),
        "generated_text": tokenizer.batch_decode(input_ids, skip_special_tokens=True),
    }