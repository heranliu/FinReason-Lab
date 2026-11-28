"""Frozen-teacher forward helper and LoRA weight-space interpolation (W0 + gamma * DeltaW)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


@contextmanager
def disabled_lora_eval(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily disable PEFT LoRA adapters and dropout for frozen-teacher forward."""
    was_training = model.training
    model.eval()
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
        if was_training:
            model.train()
    else:
        # Fallback for PEFT models supporting disable_adapter_layers()
        has_toggle = hasattr(model, "disable_adapter_layers") and hasattr(model, "enable_adapter_layers")
        if has_toggle:
            model.disable_adapter_layers()
        try:
            yield
        finally:
            if has_toggle:
                model.enable_adapter_layers()
            if was_training:
                model.train()


@torch.no_grad()
def teacher_forward_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute frozen initial-model logits with LoRA adapters disabled and zero gradient tracking."""
    with disabled_lora_eval(model):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return outputs.logits.detach()


def interpolate_lora_state_dict(
    adapter_state_dict: dict[str, torch.Tensor],
    gamma: float,
) -> dict[str, torch.Tensor]:
    """Scale effective LoRA update `DeltaW = (alpha/r) * B @ A` by `gamma`.

    Crucial: scales ONLY `lora_B` tensors by `gamma` (leaving `lora_A` intact) so that
    `B_scaled @ A = gamma * (B @ A)` rather than `gamma^2 * (B @ A)`.
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")

    out: dict[str, torch.Tensor] = {}
    for k, v in adapter_state_dict.items():
        if "lora_B" in k:
            out[k] = v.clone() * float(gamma)
        else:
            out[k] = v.clone()
    return out


def apply_lora_interpolation(model: torch.nn.Module, gamma: float) -> int:
    """In-place scale ONLY `lora_B` weights on a PEFT model by `gamma`."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")

    scaled_count = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.mul_(float(gamma))
                scaled_count += 1
    return scaled_count


def compute_lora_delta_norm(model: torch.nn.Module) -> float:
    """Compute Frobenius norm of effective DeltaW = sum_modules ||(alpha/r) * B @ A||_F."""
    sq_sum = 0.0
    for module in model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "scaling"):
            for adapter_name in getattr(module, "active_adapters", ["default"]):
                if adapter_name in module.lora_A and adapter_name in module.lora_B:
                    a = module.lora_A[adapter_name].weight.detach().float()
                    b = module.lora_B[adapter_name].weight.detach().float()
                    scale = float(module.scaling.get(adapter_name, 1.0))
                    delta = scale * (b @ a)
                    sq_sum += float((delta * delta).sum().item())
    return sq_sum ** 0.5


def select_best_gamma(
    dev_grid_results: list[dict[str, float]],
    non_inferiority_tol: float = 0.02,
) -> dict[str, object]:
    """Pre-registered E05 dev selection rule for LoRA interpolation coefficient gamma.

    Expects entries with: `gamma`, `finqa_acc`, `gsm8k_retention_R`, `gsm8k_acc`.
    Rule:
      1. Identify baseline `gsm8k_acc` at `gamma == 0.0` (if present; else max over grid)
         and `max_finqa_acc` across the grid.
      2. Filter candidates satisfying FinQA non-inferiority (`finqa_acc >= max_finqa_acc - tol`)
         AND GSM8K overall non-degradation (`gsm8k_acc >= base_gsm8k_acc - tol`).
      3. If no candidate passes both, fall back to FinQA non-inferiority only; if still empty, use full grid.
      4. Pick highest `gsm8k_retention_R` (treating None as -1.0), breaking ties by highest `finqa_acc`,
         then smaller `gamma` (closer to base model).
    """
    if not dev_grid_results:
        raise ValueError("dev_grid_results cannot be empty")

    max_finqa = max(float(r["finqa_acc"]) for r in dev_grid_results)
    g0_rows = [r for r in dev_grid_results if abs(float(r["gamma"]) - 0.0) < 1e-9]
    base_gsm8k = float(g0_rows[0]["gsm8k_acc"]) if g0_rows else max(float(r["gsm8k_acc"]) for r in dev_grid_results)

    both_ok = [
        r
        for r in dev_grid_results
        if float(r["finqa_acc"]) >= max_finqa - non_inferiority_tol - 1e-12
        and float(r["gsm8k_acc"]) >= base_gsm8k - non_inferiority_tol - 1e-12
    ]
    if both_ok:
        pool = both_ok
        rationale = "passed_finqa_non_inferiority_and_gsm8k_non_degradation"
    else:
        finqa_ok = [
            r for r in dev_grid_results if float(r["finqa_acc"]) >= max_finqa - non_inferiority_tol - 1e-12
        ]
        if finqa_ok:
            pool = finqa_ok
            rationale = "fallback_finqa_non_inferiority_only"
        else:
            pool = list(dev_grid_results)
            rationale = "fallback_full_grid"

    best = max(
        pool,
        key=lambda r: (
            float(r["gsm8k_retention_R"]) if r.get("gsm8k_retention_R") is not None else -1.0,
            float(r["finqa_acc"]),
            -float(r["gamma"]),
        ),
    )
    return {
        "selected_gamma": float(best["gamma"]),
        "selected_metrics": best,
        "non_inferiority_tol": non_inferiority_tol,
        "max_finqa_acc": max_finqa,
        "baseline_gsm8k_acc": base_gsm8k,
        "selection_rationale": rationale,
        "eligible_gammas": [float(r["gamma"]) for r in pool],
        "candidates": dev_grid_results,
    }

