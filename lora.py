from __future__ import annotations

from peft import LoraConfig, TaskType, get_peft_model


def _resolve_target_modules(model) -> list[str]:
    model_type = getattr(model.config, "model_type", "")
    if model_type == "gpt2":
        return ["c_attn", "c_proj"]
    if model_type == "opt":
        return ["q_proj", "v_proj"]
    return ["q_proj", "v_proj"]


def attach_lora_adapter(model, rank: int = 8, alpha: int = 16, dropout: float = 0.05):
    # The adapter targets differ slightly by architecture, so keep the mapping close to setup.
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=_resolve_target_modules(model),
    )
    return get_peft_model(model, config)


def summarize_lora_parameters(model) -> dict[str, float]:
    trainable = 0
    total = 0
    for parameter in model.parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return {
        "trainable_parameters": float(trainable),
        "total_parameters": float(total),
        "trainable_ratio": trainable / total if total else 0.0,
    }