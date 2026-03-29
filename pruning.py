from __future__ import annotations

import torch
import torch.nn.utils.prune as prune


def magnitude_prune_model(model: torch.nn.Module, amount: float = 0.2) -> dict[str, float]:
    parameters_to_prune = []
    for module in model.modules():
        if hasattr(module, "weight") and isinstance(module.weight, torch.nn.Parameter) and module.weight.dim() >= 2:
            parameters_to_prune.append((module, "weight"))

    if not parameters_to_prune:
        raise RuntimeError("No prunable weight tensors were found in the model.")

    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    # Count zeros before removing the pruning reparameterization so the reported sparsity is explicit.
    zero_count = 0
    total_count = 0
    for module, parameter_name in parameters_to_prune:
        tensor = getattr(module, parameter_name)
        zero_count += int(torch.count_nonzero(tensor == 0).item())
        total_count += tensor.numel()
        prune.remove(module, parameter_name)

    return {
        "amount_requested": amount,
        "global_sparsity": zero_count / total_count if total_count else 0.0,
        "zero_parameters": float(zero_count),
        "total_parameters": float(total_count),
    }