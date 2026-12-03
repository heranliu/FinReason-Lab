"""Explicit masked Cross-Entropy, FP32-chunked Forward KL, and Conflict-Aware Token-Level Self-Distillation losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LossOutput:
    """Structured output for fixed or token-selective self-distillation loss."""

    total_loss: torch.Tensor
    ce_loss: torch.Tensor
    kd_loss: torch.Tensor
    num_valid_tokens: int
    effective_kd_weight: float | None = None
    high_conflict_tokens: int | None = None
    mean_teacher_surprise: float | None = None


def masked_cross_entropy_per_token(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute per-supervised-token NLL vector in FP32 with explicit causal shift.

    Returns:
        (nll_vector_1d, num_valid_tokens)
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels.ne(ignore_index)
    num_valid = int(valid_mask.sum().item())

    if num_valid == 0:
        return (shift_logits.sum() * 0.0).float().reshape(0), 0

    flat_logits = shift_logits[valid_mask].float()
    flat_labels = shift_labels[valid_mask]
    log_probs = F.log_softmax(flat_logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=flat_labels.unsqueeze(-1)).squeeze(-1)
    return nll, num_valid


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute next-token masked cross-entropy loss with explicit causal shift."""
    nll, num_valid = masked_cross_entropy_per_token(logits, labels, ignore_index=ignore_index)
    if num_valid == 0:
        return logits[:, :-1, :].sum() * 0.0, 0
    return nll.mean(), num_valid


def masked_kl_divergence_per_token(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute per-supervised-token forward KL tau^2 * sum_vocab(p_T * (log p_T - log p_S)) in FP32 chunks."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

    shift_s = student_logits[:, :-1, :]
    shift_t = teacher_logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    valid_mask = shift_labels.ne(ignore_index)
    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        return (shift_s.sum() * 0.0).float().reshape(0), 0

    valid_s = shift_s[valid_mask]
    valid_t = shift_t[valid_mask].detach()

    inv_tau = 1.0 / float(temperature)
    tau_sq = float(temperature) ** 2
    chunks: list[torch.Tensor] = []

    for start in range(0, num_valid, chunk_size):
        end = min(start + chunk_size, num_valid)
        s_chunk = valid_s[start:end].float() * inv_tau
        t_chunk = valid_t[start:end].float() * inv_tau

        log_p_s = F.log_softmax(s_chunk, dim=-1)
        log_p_t = F.log_softmax(t_chunk, dim=-1)
        p_t = log_p_t.exp()

        token_kl = tau_sq * (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        chunks.append(token_kl)

    return torch.cat(chunks, dim=0), num_valid


def masked_kl_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute forward KL divergence tau^2 * mean_valid(sum_vocab(p_T * (log p_T - log p_S))) in FP32 chunks."""
    kl_vec, num_valid = masked_kl_divergence_per_token(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
        temperature=temperature,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    if num_valid == 0:
        return student_logits[:, :-1, :].sum() * 0.0, 0
    return kl_vec.mean(), num_valid


@torch.no_grad()
def compute_teacher_surprise_per_token(
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute detached teacher-forcing conditional surprise c_t = -log p_T(y_t | x, y_<t) at tau=1.0."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

    shift_t = teacher_logits[:, :-1, :].detach()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels.ne(ignore_index)
    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        return torch.empty((0,), dtype=torch.float32, device=teacher_logits.device), 0

    valid_t = shift_t[valid_mask]
    valid_y = shift_labels[valid_mask]
    chunks: list[torch.Tensor] = []

    for start in range(0, num_valid, chunk_size):
        end = min(start + chunk_size, num_valid)
        t_chunk = valid_t[start:end].float()
        y_chunk = valid_y[start:end]
        log_p_t = F.log_softmax(t_chunk, dim=-1)
        c_chunk = -log_p_t.gather(dim=-1, index=y_chunk.unsqueeze(-1)).squeeze(-1)
        chunks.append(c_chunk)

    return torch.cat(chunks, dim=0).detach(), num_valid


@torch.no_grad()
def compute_conflict_aware_kd_weights(
    teacher_surprise: torch.Tensor,
    valid_counts_per_sample: Sequence[int] | None = None,
    threshold: float = 1.07576,
    high_conflict_weight: float = 0.2,
    low_conflict_weight: float = 0.8,
    random_permute: bool = False,
    permute_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Assign detached token-level lambda_t weights from teacher-forcing surprise c_t.

    When ``c_t > threshold`` -> ``high_conflict_weight``, else ``low_conflict_weight``.
    If ``random_permute=True``, randomly permutes weights strictly within each sample's
    supervised token slice (for the E04r position control), preserving exact high/low counts.
    """
    if not (0.0 <= high_conflict_weight <= 1.0) or not (0.0 <= low_conflict_weight <= 1.0):
        raise ValueError("KD weights must be in [0, 1]")

    high_w = torch.tensor(float(high_conflict_weight), dtype=torch.float32, device=teacher_surprise.device)
    low_w = torch.tensor(float(low_conflict_weight), dtype=torch.float32, device=teacher_surprise.device)
    weights = torch.where(teacher_surprise > float(threshold), high_w, low_w).detach()

    if not random_permute or weights.numel() <= 1:
        return weights

    counts = list(valid_counts_per_sample) if valid_counts_per_sample is not None else [int(weights.numel())]
    if sum(counts) != int(weights.numel()):
        raise ValueError(f"valid_counts_per_sample sum {sum(counts)} != num_valid {weights.numel()}")

    permuted = weights.clone()
    offset = 0
    for cnt in counts:
        if cnt > 1:
            perm = torch.randperm(cnt, generator=permute_generator).to(weights.device)
            permuted[offset : offset + cnt] = weights[offset : offset + cnt][perm]
        offset += cnt
    return permuted.detach()


def self_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    kd_weight: float = 0.8,
    temperature: float = 1.0,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> LossOutput:
    """Compute (1 - lambda) * L_SFT + lambda * L_KD over identical supervised positions."""
    if not (0.0 <= kd_weight <= 1.0):
        raise ValueError(f"kd_weight must be in [0, 1], got {kd_weight}")

    ce_loss, num_valid = masked_cross_entropy(student_logits, labels, ignore_index=ignore_index)
    if kd_weight == 0.0:
        kd_loss = ce_loss.detach() * 0.0
        total_loss = ce_loss
    else:
        kd_loss, kd_valid = masked_kl_divergence(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
            temperature=temperature,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
        )
        assert kd_valid == num_valid
        total_loss = (1.0 - kd_weight) * ce_loss + kd_weight * kd_loss

    return LossOutput(
        total_loss=total_loss,
        ce_loss=ce_loss,
        kd_loss=kd_loss,
        num_valid_tokens=num_valid,
        effective_kd_weight=float(kd_weight) if num_valid > 0 else None,
    )


def conflict_aware_self_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 1.07576,
    high_conflict_weight: float = 0.2,
    low_conflict_weight: float = 0.8,
    temperature: float = 1.0,
    chunk_size: int = 512,
    ignore_index: int = -100,
    random_permute: bool = False,
    permute_generator: torch.Generator | None = None,
) -> LossOutput:
    """Compute Mean_t[(1 - lambda_t) * CE_t + lambda_t * KL_t] with token-level weighting before reduction."""
    ce_vec, num_valid = masked_cross_entropy_per_token(student_logits, labels, ignore_index=ignore_index)
    if num_valid == 0:
        zero = student_logits[:, :-1, :].sum() * 0.0
        return LossOutput(
            total_loss=zero,
            ce_loss=zero.detach(),
            kd_loss=zero.detach(),
            num_valid_tokens=0,
            effective_kd_weight=None,
            high_conflict_tokens=0,
            mean_teacher_surprise=None,
        )

    kl_vec, kl_valid = masked_kl_divergence_per_token(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
        temperature=temperature,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    assert kl_valid == num_valid

    surprise_vec, sur_valid = compute_teacher_surprise_per_token(
        teacher_logits=teacher_logits,
        labels=labels,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    assert sur_valid == num_valid

    valid_counts_per_sample = labels[:, 1:].ne(ignore_index).sum(dim=1).tolist()
    lambda_t = compute_conflict_aware_kd_weights(
        teacher_surprise=surprise_vec,
        valid_counts_per_sample=valid_counts_per_sample,
        threshold=threshold,
        high_conflict_weight=high_conflict_weight,
        low_conflict_weight=low_conflict_weight,
        random_permute=random_permute,
        permute_generator=permute_generator,
    )

    per_token_loss = (1.0 - lambda_t) * ce_vec + lambda_t * kl_vec
    total_loss = per_token_loss.mean()

    return LossOutput(
        total_loss=total_loss,
        ce_loss=ce_vec.mean().detach(),
        kd_loss=kl_vec.mean().detach(),
        num_valid_tokens=num_valid,
        effective_kd_weight=float(lambda_t.mean().item()),
        high_conflict_tokens=int((surprise_vec > float(threshold)).sum().item()),
        mean_teacher_surprise=float(surprise_vec.mean().item()),
    )
