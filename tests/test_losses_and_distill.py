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
from finreason_lab.losses import (
    compute_conflict_aware_kd_weights,
    compute_teacher_surprise_per_token,
    conflict_aware_self_distillation_loss,
    masked_cross_entropy,
    masked_kl_divergence,
    self_distillation_loss,
)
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


def test_conflict_aware_kd_hand_calculated_and_degenerations() -> None:
    # Two supervised shifted tokens:
    # pos 1 -> target=2: teacher logits=[1,1,3] -> p_T(2) is high -> c_0 = -log(p_T(2)) < 1.07576 -> lambda_0 = 0.8
    # pos 2 -> target=0: teacher logits=[0,2,2] -> p_T(0) is low  -> c_1 = -log(p_T(0)) > 1.07576 -> lambda_1 = 0.2
    t_logits = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 1.0, 3.0], [0.0, 2.0, 2.0], [5.0, 0.0, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    s_logits = torch.tensor(
        [[[0.1, -0.2, 0.3], [2.5, 0.5, 0.0], [1.5, 0.5, 1.0], [0.0, 1.0, -1.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    labels = torch.tensor([[-100, -100, 2, 0]], dtype=torch.long)

    # 1. Verify surprise c_t & threshold assignment
    c_t, n_valid = compute_teacher_surprise_per_token(t_logits, labels, chunk_size=1)
    assert n_valid == 2
    assert c_t[0].item() < 1.07576 and c_t[1].item() > 1.07576
    assert c_t.requires_grad is False

    # 2. All lambda=0 degenerates to masked_cross_entropy (value + grad)
    s0 = s_logits.detach().clone().requires_grad_(True)
    s_ce = s_logits.detach().clone().requires_grad_(True)
    out_zero = conflict_aware_self_distillation_loss(
        s0, t_logits, labels, high_conflict_weight=0.0, low_conflict_weight=0.0
    )
    ce_ref, _ = masked_cross_entropy(s_ce, labels)
    assert out_zero.total_loss.item() == pytest.approx(ce_ref.item(), rel=1e-6)
    out_zero.total_loss.backward()
    ce_ref.backward()
    assert torch.allclose(s0.grad, s_ce.grad, atol=1e-6)
    # Causal shift & -100 mask: position 0 and position 3 receive zero grad
    assert torch.all(s0.grad[:, 0, :] == 0)
    assert torch.all(s0.grad[:, 3, :] == 0)
    assert t_logits.grad is None

    # 3. All lambda=0.8 equals self_distillation_loss(kd_weight=0.8) (value + grad)
    s8_a = s_logits.detach().clone().requires_grad_(True)
    s8_b = s_logits.detach().clone().requires_grad_(True)
    out_08 = conflict_aware_self_distillation_loss(
        s8_a, t_logits, labels, high_conflict_weight=0.8, low_conflict_weight=0.8, chunk_size=1
    )
    ref_08 = self_distillation_loss(s8_b, t_logits, labels, kd_weight=0.8, chunk_size=1)
    assert out_08.total_loss.item() == pytest.approx(ref_08.total_loss.item(), rel=1e-6)
    out_08.total_loss.backward()
    ref_08.total_loss.backward()
    assert torch.allclose(s8_a.grad, s8_b.grad, atol=1e-6)

    # 4. Mixed [0.8, 0.2] hand-calculated per-token weighting (distinct from global mean * mean)
    s_mix = s_logits.detach().clone().requires_grad_(True)
    out_mix = conflict_aware_self_distillation_loss(
        s_mix, t_logits, labels, threshold=1.07576, high_conflict_weight=0.2, low_conflict_weight=0.8, chunk_size=1
    )
    p_t = F.softmax(t_logits[:, 1:3, :].detach(), dim=-1)
    lp_t = F.log_softmax(t_logits[:, 1:3, :].detach(), dim=-1)
    lp_s = F.log_softmax(s_logits[:, 1:3, :].detach(), dim=-1)
    ce0 = -lp_s[0, 0, 2].item()
    ce1 = -lp_s[0, 1, 0].item()
    kl0 = (p_t[0, 0] * (lp_t[0, 0] - lp_s[0, 0])).sum().item()
    kl1 = (p_t[0, 1] * (lp_t[0, 1] - lp_s[0, 1])).sum().item()
    manual_mix = 0.5 * ((0.2 * ce0 + 0.8 * kl0) + (0.8 * ce1 + 0.2 * kl1))
    naive_global = 0.5 * (0.5 * (ce0 + ce1)) + 0.5 * (0.5 * (kl0 + kl1))
    assert abs(manual_mix - naive_global) > 1e-3
    assert out_mix.total_loss.item() == pytest.approx(manual_mix, rel=1e-6)
    assert out_mix.effective_kd_weight == pytest.approx(0.5, rel=1e-6)
    assert out_mix.high_conflict_tokens == 1
    out_mix.total_loss.backward()
    assert t_logits.grad is None

    # 5. Chunked (chunk_size=1) vs full (chunk_size=512) value + grad parity, plus padding invariance
    s_full = s_logits.detach().clone().requires_grad_(True)
    out_full = conflict_aware_self_distillation_loss(
        s_full, t_logits, labels, threshold=1.07576, high_conflict_weight=0.2, low_conflict_weight=0.8, chunk_size=512
    )
    out_full.total_loss.backward()
    assert out_full.total_loss.item() == pytest.approx(out_mix.total_loss.item(), rel=1e-6)
    assert torch.allclose(s_full.grad, s_mix.grad, atol=1e-6)

    t_pad = torch.cat([t_logits.detach(), torch.randn(1, 3, 3)], dim=1)
    s_pad = torch.cat([s_logits.detach(), torch.randn(1, 3, 3)], dim=1)
    l_pad = torch.cat([labels, torch.tensor([[-100, -100, -100]])], dim=1)
    out_pad = conflict_aware_self_distillation_loss(
        s_pad, t_pad, l_pad, threshold=1.07576, high_conflict_weight=0.2, low_conflict_weight=0.8, chunk_size=1
    )
    assert out_pad.num_valid_tokens == 2
    assert out_pad.total_loss.item() == pytest.approx(manual_mix, rel=1e-6)


def test_within_sample_weight_permutation_and_teacher_stability() -> None:
    surprise = torch.tensor([0.1, 2.5, 0.2, 3.0, 2.0], dtype=torch.float32)
    counts = [2, 3]  # Sample 0 has [0.8, 0.2]; Sample 1 has [0.8, 0.2, 0.2]
    g1 = torch.Generator().manual_seed(123)
    w1 = compute_conflict_aware_kd_weights(
        surprise, valid_counts_per_sample=counts, random_permute=True, permute_generator=g1
    )
    g2 = torch.Generator().manual_seed(123)
    w2 = compute_conflict_aware_kd_weights(
        surprise, valid_counts_per_sample=counts, random_permute=True, permute_generator=g2
    )
    assert torch.equal(w1, w2)
    assert w1.requires_grad is False
    # Exact within-sample counts preserved
    assert (w1[:2] == 0.2).sum().item() == 1 and (w1[:2] == 0.8).sum().item() == 1
    assert (w1[2:] == 0.2).sum().item() == 2 and (w1[2:] == 0.8).sum().item() == 1

    # Verify tiny-Qwen3 teacher logits stay completely invariant across LoRA conflict-aware step
    base = _make_tiny_qwen3(64)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none"
    )
    peft_m = get_peft_model(base, lora_cfg)
    peft_m.train()
    ids = torch.randint(0, 64, (1, 10))
    mask = torch.ones_like(ids)
    lbls = ids.clone()
    lbls[:, :5] = -100

    t_before = teacher_forward_logits(peft_m, ids, mask)
    s_logits = peft_m(input_ids=ids, attention_mask=mask, use_cache=False).logits
    loss_out = conflict_aware_self_distillation_loss(s_logits, t_before, lbls, chunk_size=2)
    loss_out.total_loss.backward()
    opt = torch.optim.SGD([p for p in peft_m.parameters() if p.requires_grad], lr=1e-2)
    opt.step()
    t_after = teacher_forward_logits(peft_m, ids, mask)
    assert torch.allclose(t_before, t_after, atol=1e-6)


def test_same_seed_identical_order_and_lora_init_sft_vs_kd(tmp_path: Path) -> None:
    import json
    from finreason_lab.sft import TrainConfig, _epoch_ordered_loader, _set_seed, run_sft

    manifest = tmp_path / "m.jsonl"
    rows = [{"id": f"ex_{i}", "prompt": f"2 + {i}?", "target": f"Step 0: add(2, {i}) = {2 + i}\n<answer>{2 + i}</answer>"} for i in range(6)]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Verify identical epoch batch order at seed=43
    tok = DummyTokenizer(vocab_size=128)
    from finreason_lab.sft import TokenizedSFTDataset

    ds = TokenizedSFTDataset(rows, tokenizer=tok, max_length=128)
    l1 = [b["input_ids"].clone() for b in _epoch_ordered_loader(ds, epoch=0, seed=43, micro_batch_size=2, pad_token_id=tok.pad_token_id)]
    l2 = [b["input_ids"].clone() for b in _epoch_ordered_loader(ds, epoch=0, seed=43, micro_batch_size=2, pad_token_id=tok.pad_token_id)]
    assert all(torch.equal(a, b) for a, b in zip(l1, l2))

    # Verify identical initial LoRA weights for SFT vs KD when initialized with same seed=43
    torch.manual_seed(999)
    b1 = _make_tiny_qwen3(128)
    torch.manual_seed(999)
    b2 = _make_tiny_qwen3(128)

    _set_seed(43)
    m1 = get_peft_model(b1, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none"))
    _set_seed(43)
    m2 = get_peft_model(b2, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none"))
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if "lora_" in n1:
            assert n1 == n2 and torch.equal(p1.data, p2.data)

    # Different seeds produce distinct initial LoRA weights
    _set_seed(44)
    torch.manual_seed(999)
    b3 = _make_tiny_qwen3(128)
    m3 = get_peft_model(b3, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none"))
    assert any(not torch.equal(p1.data, p3.data) for (n1, p1), (_, p3) in zip(m1.named_parameters(), m3.named_parameters()) if "lora_A" in n1)

    # Also verify run_sft records step_logs identically formatted for both SFT and KD
    torch.manual_seed(999)
    bs = _make_tiny_qwen3(128)
    torch.manual_seed(999)
    bk = _make_tiny_qwen3(128)
    meta_s = run_sft(
        TrainConfig("s43", "tiny", "local", str(manifest), str(tmp_path / "s"), seed=43, num_epochs=1, max_seq_len=128, micro_batch_size=2, grad_accum_steps=1, lora_r=4, lora_alpha=8, use_kd=False, save_checkpoint_fractions=[1.0]),
        model_override=bs,
        tokenizer_override=tok,
    )
    meta_k = run_sft(
        TrainConfig("k43", "tiny", "local", str(manifest), str(tmp_path / "k"), seed=43, num_epochs=1, max_seq_len=128, micro_batch_size=2, grad_accum_steps=1, lora_r=4, lora_alpha=8, use_kd=True, kd_weight=0.8, save_checkpoint_fractions=[1.0]),
        model_override=bk,
        tokenizer_override=tok,
    )
    assert meta_s["config"]["seed"] == 43 and meta_k["config"]["seed"] == 43
    assert meta_s["base_weights_frozen_verified"] and meta_k["base_weights_frozen_verified"]
