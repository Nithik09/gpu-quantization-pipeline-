from __future__ import annotations

from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from utils import check_precision_support, get_default_device


def load_model_and_tokenizer(
    model_name: str,
    precision: str = "fp32",
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    support = check_precision_support(precision)
    if not support.supported:
        raise RuntimeError(support.reason)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if precision == "int8":
        # bitsandbytes uses quantized linear layers and expects a CUDA device map.
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=quantization_config,
            dtype=torch.float16,
        )
    else:
        # FP32 and FP16 stay as standard PyTorch models so they can be pruned or exported.
        torch_dtype = torch.float16 if precision == "fp16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
        model.to(get_default_device())

    model.eval()
    return model, tokenizer