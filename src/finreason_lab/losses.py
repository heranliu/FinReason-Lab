"""Explicit masked Cross-Entropy and FP32-chunked Forward KL self-distillation losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LossOutput:
    """Structured output for self-distillation loss."""

    total_loss: torch.Tensor
    ce_loss: torch.Tensor
    kd_loss: torch.Tensor
    num_valid_tokens: int


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute next-token masked cross-entropy loss with explicit causal shift.

    Args:
        logits: Model logits of shape (batch, seq_len, vocab).
        labels: Target token IDs of shape (batch, seq_len), with prompt/pad positions set to ignore_index.
        ignore_index: Label ID excluded from supervision (default -100).

    Returns:
        (loss_scalar, num_valid_tokens)
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels.ne(ignore_index)
    num_valid = int(valid_mask.sum().item())

    if num_valid == 0:
        return shift_logits.sum() * 0.0, 0

    flat_logits = shift_logits[valid_mask].float()
    flat_labels = shift_labels[valid_mask]
    log_probs = F.log_softmax(flat_logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=flat_labels.unsqueeze(-1)).squeeze(-1)
    return nll.mean(), num_valid


def masked_kl_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute forward KL divergence tau^2 * mean_valid(sum_vocab(p_T * (log p_T - log p_S))) in FP32 chunks.

    Direction matches Kaplan et al. (arXiv:2604.15574) Eq. 2: KL(p_teacher || p_student).
    Paper 3 (arXiv:2609.10113) uses tau=1.0 and 512-token FP32 chunks.

    Args:
        student_logits: (batch, seq_len, vocab)
        teacher_logits: (batch, seq_len, vocab) detached teacher logits
        labels: (batch, seq_len) supervision mask matching L_SFT
        temperature: Softmax temperature tau > 0
        chunk_size: Number of valid token positions per FP32 chunk
        ignore_index: Masked label value (default -100)
    """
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
        return shift_s.sum() * 0.0, 0

    valid_s = shift_s[valid_mask]
    valid_t = shift_t[valid_mask].detach()

    kl_sum = torch.zeros((), dtype=torch.float32, device=student_logits.device)
    inv_tau = 1.0 / float(temperature)

    for start in range(0, num_valid, chunk_size):
        end = min(start + chunk_size, num_valid)
        s_chunk = valid_s[start:end].float() * inv_tau
        t_chunk = valid_t[start:end].float() * inv_tau

        log_p_s = F.log_softmax(s_chunk, dim=-1)
        log_p_t = F.log_softmax(t_chunk, dim=-1)
        p_t = log_p_t.exp()

        # Forward KL per token: sum_v p_T(v) * (log p_T(v) - log p_S(v))
        token_kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        kl_sum = kl_sum + token_kl.sum()

    kl_mean = (float(temperature) ** 2) * (kl_sum / float(num_valid))
    return kl_mean, num_valid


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
    )
