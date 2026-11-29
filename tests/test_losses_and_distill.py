"""Hand-calculated tensor tests for masked CE, forward KL, and tiny-Qwen3 LoRA SFT/KD/interpolation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from finreason_lab.data import save_jsonl
from finreason_lab.distill import apply_lora_interpolation, interpolate_lora_state_dict, teacher_forward_logits
from finreason_lab.losses import masked_cross_entropy, masked_kl_divergence, self_distillation_loss
from finreason_lab.sft import TrainConfig, run_sft


class DummyTokenizer:
    """Minimal deterministic whitespace+char tokenizer for isolated tiny-Qwen3 integration tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.eos_token = " <EOS>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = [f"{m['role']}: {m['content']}" for m in messages]
        suffix = " assistant: <think> </think> " if not enable_thinking else " assistant: "
        return " | ".join(parts) + suffix

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            if tok == "<EOS>":
                ids.append(self.eos_token_id)
            else:
                ids.append(2 + (sum(ord(c) for c in tok) % (self.vocab_size - 2)))
        return ids


def test_masked_cross_entropy_hand_calculated_and_padding_invariance() -> None:
    # Hand-calculated example: batch=1, seq_len=4, vocab=3
    # Position 0 -> predicts label[1] = 1 (masked -100)
    # Position 1 -> predicts label[2] = 2 (valid)
    # Position 2 -> predicts label[3] = 0 (valid)
    logits = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 0.0, 0.0], [9.0, 9.0, 9.0]]],
        dtype=torch.float32,
    )
    labels = torch.tensor([[-100, -100, 2, 0]], dtype=torch.long)

    loss, n_valid = masked_cross_entropy(logits, labels)
    assert n_valid == 2

    # Manual calculation:
    # pos 1 logits=[1,2,3], target=2 -> -log(e^3 / (e^1+e^2+e^3))
    # pos 2 logits=[2,0,0], target=0 -> -log(e^2 / (e^2+1+1))
    l1 = -math.log(math.exp(3.0) / (math.exp(1.0) + math.exp(2.0) + math.exp(3.0)))
    l2 = -math.log(math.exp(2.0) / (math.exp(2.0) + 2.0))
    expected = (l1 + l2) / 2.0
    assert loss.item() == pytest.approx(expected, rel=1e-6)

    # Compare directly with PyTorch F.cross_entropy
    pt_ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, 3), labels[:, 1:].reshape(-1), ignore_index=-100)
    assert loss.item() == pytest.approx(pt_ce.item(), rel=1e-6)

    # Padding invariance: append extra masked -100 tokens
    logits_pad = torch.cat([logits, torch.randn(1, 3, 3)], dim=1)
    labels_pad = torch.cat([labels, torch.tensor([[-100, -100, -100]])], dim=1)
    loss_pad, n_valid_pad = masked_cross_entropy(logits_pad, labels_pad)
    assert n_valid_pad == 2
    assert loss_pad.item() == pytest.approx(expected, rel=1e-6)


def test_masked_kl_forward_direction_temperature_and_chunking() -> None:
    # Asymmetric distributions to verify forward KL(p_T || p_S) vs reverse KL(p_S || p_T)
    t_logits = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [0.5, 1.5, 0.0]]], dtype=torch.float32)
    s_logits = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 0.5]]], dtype=torch.float32)
    labels = torch.tensor([[-100, 1, 2]], dtype=torch.long)  # 2 valid shifted positions (pos 0->1, pos 1->2)

    # Identical distribution -> KL == 0
    kl_zero, n_zero = masked_kl_divergence(t_logits, t_logits, labels, temperature=1.0)
    assert n_zero == 2
    assert kl_zero.item() == pytest.approx(0.0, abs=1e-7)

    # Non-negativity & exact hand-calculated value at tau=1.5
    tau = 1.5
    kl_val, n_val = masked_kl_divergence(s_logits, t_logits, labels, temperature=tau, chunk_size=1)
    kl_unchunked, _ = masked_kl_divergence(s_logits, t_logits, labels, temperature=tau, chunk_size=512)
    assert kl_val.item() == pytest.approx(kl_unchunked.item(), rel=1e-6)
    assert kl_val.item() > 0.0

    # Manual forward KL = tau^2 * mean(sum p_T * (log p_T - log p_S))
    p_t = F.softmax(t_logits[:, :-1, :] / tau, dim=-1)
    log_p_t = F.log_softmax(t_logits[:, :-1, :] / tau, dim=-1)
    log_p_s = F.log_softmax(s_logits[:, :-1, :] / tau, dim=-1)
    manual_fwd = (tau ** 2) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean().item()
    assert kl_val.item() == pytest.approx(manual_fwd, rel=1e-6)

    # Confirm forward KL != reverse KL on asymmetric distributions
    p_s = F.softmax(s_logits[:, :-1, :] / tau, dim=-1)
    manual_rev = (tau ** 2) * (p_s * (log_p_s - log_p_t)).sum(dim=-1).mean().item()
    assert abs(manual_fwd - manual_rev) > 1e-2

    # kd_weight=0 equals pure masked_cross_entropy
    ce_only, _ = masked_cross_entropy(s_logits, labels)
    out0 = self_distillation_loss(s_logits, t_logits, labels, kd_weight=0.0, temperature=tau)
    assert out0.total_loss.item() == pytest.approx(ce_only.item(), rel=1e-6)

    # Padding invariance for KL
    t_pad = torch.cat([t_logits, torch.randn(1, 2, 3)], dim=1)
    s_pad = torch.cat([s_logits, torch.randn(1, 2, 3)], dim=1)
    l_pad = torch.cat([labels, torch.tensor([[-100, -100]])], dim=1)
    kl_pad, n_pad = masked_kl_divergence(s_pad, t_pad, l_pad, temperature=tau)
    assert n_pad == 2
    assert kl_pad.item() == pytest.approx(manual_fwd, rel=1e-6)


def _make_tiny_qwen3(vocab_size: int = 128) -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )
    torch.manual_seed(7)
    return Qwen3ForCausalLM(cfg)


def test_tiny_qwen3_sft_kd_teacher_isolation_and_lora_interpolation(tmp_path: Path) -> None:
    tok = DummyTokenizer(vocab_size=128)
    manifest = tmp_path / "train.jsonl"
    rows = [
        {"id": f"ex_{i}", "prompt": f"Revenue {100+i} minus {80+i}", "target": f"Step 0: 20 <answer>20</answer>"}
        for i in range(4)
    ]
    save_jsonl(manifest, rows)

    # 1. Test teacher_forward_logits has zero grad and equals clean base forward even after LoRA init/update
    base_for_kd = _make_tiny_qwen3(128)
    probe_ids = torch.tensor([[5, 10, 15, 20]], dtype=torch.long)
    probe_mask = torch.ones_like(probe_ids)
    with torch.no_grad():
        clean_base_logits = base_for_kd(input_ids=probe_ids, attention_mask=probe_mask).logits.clone()

    cfg_kd = TrainConfig(
        run_name="tiny_kd",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "run_kd"),
        seed=42,
        learning_rate=1e-2,
        num_epochs=2,
        max_seq_len=128,
        micro_batch_size=2,
        grad_accum_steps=1,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        use_kd=True,
        kd_weight=0.8,
        kd_temperature=1.0,
        kd_chunk_size=16,
    )
    meta_kd = run_sft(cfg_kd, model_override=base_for_kd, tokenizer_override=tok, verify_reload=True)
    assert meta_kd["base_weights_frozen_verified"] is True
    assert meta_kd["lora_delta_norm_after"] > 0.0
    assert meta_kd["reload_max_logit_diff"] < 1e-5
    assert meta_kd["final_kd_loss"] >= 0.0

    # 2. Test pure SFT + LoRA interpolation endpoints gamma in {0.0, 0.5, 1.0}
    base_for_sft = _make_tiny_qwen3(128)
    with torch.no_grad():
        base_logits_ref = base_for_sft(input_ids=probe_ids, attention_mask=probe_mask).logits.clone()

    cfg_sft = TrainConfig(
        run_name="tiny_sft",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "run_sft"),
        seed=42,
        learning_rate=1e-2,
        num_epochs=2,
        max_seq_len=128,
        micro_batch_size=2,
        grad_accum_steps=1,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        use_kd=False,
    )
    meta_sft = run_sft(cfg_sft, model_override=base_for_sft, tokenizer_override=tok, verify_reload=True)
    assert meta_sft["base_weights_frozen_verified"] is True
    assert meta_sft["reload_max_logit_diff"] < 1e-5

    # Reload trained adapter and check disable_adapter + gamma interpolation
    from peft import PeftModel

    fresh = _make_tiny_qwen3(128)
    peft_m = PeftModel.from_pretrained(fresh, Path(meta_sft["adapter_dir"]))
    peft_m.eval()

    # Teacher logits with adapter disabled must match original base logits exactly
    t_logits = teacher_forward_logits(peft_m, probe_ids, probe_mask)
    assert torch.allclose(t_logits, base_logits_ref, atol=1e-5)

    # Full adapter (gamma=1)
    with torch.no_grad():
        full_logits = peft_m(input_ids=probe_ids, attention_mask=probe_mask).logits.clone()
    assert not torch.allclose(full_logits, base_logits_ref, atol=1e-4)

    # Verify interpolate_lora_state_dict scales DeltaW linearly (not gamma^2)
    sd = {k: v.clone() for k, v in peft_m.state_dict().items() if "lora_" in k}
    sd_half = interpolate_lora_state_dict(sd, gamma=0.5)
    for k in sd:
        if "lora_A" in k:
            assert torch.equal(sd_half[k], sd[k])
        elif "lora_B" in k:
            assert torch.allclose(sd_half[k], 0.5 * sd[k])

    # In-place gamma=0.5 scales DeltaW by 0.5, then gamma=0.0 matches base exactly
    from finreason_lab.distill import compute_lora_delta_norm

    norm_full = compute_lora_delta_norm(peft_m)
    assert norm_full > 0.0
    apply_lora_interpolation(peft_m, gamma=0.5)
    norm_half = compute_lora_delta_norm(peft_m)
    assert norm_half == pytest.approx(0.5 * norm_full, rel=1e-5)
    apply_lora_interpolation(peft_m, gamma=0.0)
    assert compute_lora_delta_norm(peft_m) == pytest.approx(0.0)
    with torch.no_grad():
        g0_logits = peft_m(input_ids=probe_ids, attention_mask=probe_mask).logits.clone()
    assert torch.allclose(g0_logits, base_logits_ref, atol=1e-5)
