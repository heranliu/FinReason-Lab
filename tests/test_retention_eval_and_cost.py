"""Tests for GSM8K/MC verifiers, MMLU log-likelihood, intermediate checkpoints, E05 gamma selection, and cost projection."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from finreason_lab.cost_model import project_budget
from finreason_lab.data import save_jsonl
from finreason_lab.distill import select_best_gamma
from finreason_lab.evaluate import enforce_split_guard, score_multiple_choice_loglik
from finreason_lab.sft import TrainConfig, run_sft
from finreason_lab.verify import compare_gsm8k_answer, compare_mc_answer, extract_gsm8k_gold
from tests.test_losses_and_distill import DummyTokenizer


def test_gsm8k_and_finesse_mc_verifiers() -> None:
    gold_num, gold_raw = extract_gsm8k_gold("Step 1: 12 + 30 = 42\n#### 42,000")
    assert gold_num == pytest.approx(42000.0)
    assert gold_raw == "42,000"

    assert compare_gsm8k_answer("Thinking...\n<answer>$42,000</answer>", 42000.0).correct
    assert not compare_gsm8k_answer("The answer is 42000.", 42000.0).correct  # strict <answer> required
    assert compare_gsm8k_answer("The answer is 42000.", 42000.0).parse_status == "parse_failure"

    assert compare_mc_answer("<think>\n\n</think>\n\n<answer>B</answer>", "B").correct
    assert compare_mc_answer("<answer>(c)</answer>", "C").correct
    assert not compare_mc_answer("<answer>Option 2</answer>", "B").correct
    assert compare_mc_answer("<answer>Option 2</answer>", "B").parse_status == "invalid_unit"


def test_split_guard_blocks_supplement_holdout() -> None:
    with pytest.raises(PermissionError):
        enforce_split_guard("supplement_holdout")
    enforce_split_guard("supplement_holdout", allow_confirmatory_test=True, frozen_config_hash="frozen123")


def test_score_multiple_choice_loglik_on_tiny_qwen3() -> None:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    tok = DummyTokenizer(vocab_size=128)
    res_norm = score_multiple_choice_loglik(model, tok, "Question: X\nAnswer:", [" A", " B", " C", " D"], normalize_by_length=True)
    res_raw = score_multiple_choice_loglik(model, tok, "Question: X\nAnswer:", [" A", " B", " C", " D"], normalize_by_length=False)
    assert 0 <= res_norm["pred_idx"] < 4
    assert len(res_norm["scores"]) == 4
    # Single-token choices give identical scores with/without length normalization
    assert res_norm["scores"] == pytest.approx(res_raw["scores"], rel=1e-6)


def test_intermediate_checkpoint_saving(tmp_path: Path) -> None:
    cfg_model = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    torch.manual_seed(11)
    model = Qwen3ForCausalLM(cfg_model)
    tok = DummyTokenizer(vocab_size=128)
    manifest = tmp_path / "train.jsonl"
    save_jsonl(
        manifest,
        [{"id": f"ex_{i}", "prompt": f"Q {i}", "target": f"<answer>{i}</answer>"} for i in range(8)],
    )
    tcfg = TrainConfig(
        run_name="ckpt_test",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "out"),
        micro_batch_size=2,
        grad_accum_steps=1,
        num_epochs=1,
        lora_r=4,
        lora_alpha=8,
        save_checkpoint_fractions=[0.5, 1.0],
    )
    meta = run_sft(tcfg, model_override=model, tokenizer_override=tok, verify_reload=False)
    assert len(meta["intermediate_checkpoints"]) == 1
    ckpt = meta["intermediate_checkpoints"][0]
    assert ckpt["step"] == 2
    assert Path(ckpt["path"]).exists()
    assert ckpt["lora_delta_norm"] > 0.0


def test_select_best_gamma_pre_registered_rule() -> None:
    grid = [
        {"gamma": 0.0, "finqa_acc": 0.30, "gsm8k_retention_R": 1.00, "gsm8k_acc": 0.60},
        {"gamma": 0.25, "finqa_acc": 0.44, "gsm8k_retention_R": 0.96, "gsm8k_acc": 0.59},
        {"gamma": 0.50, "finqa_acc": 0.49, "gsm8k_retention_R": 0.94, "gsm8k_acc": 0.58},
        {"gamma": 0.75, "finqa_acc": 0.50, "gsm8k_retention_R": 0.90, "gsm8k_acc": 0.55},
        {"gamma": 1.00, "finqa_acc": 0.50, "gsm8k_retention_R": 0.85, "gsm8k_acc": 0.52},
    ]
    # max_finqa = 0.50; non-inferiority >= 0.48 -> eligible: 0.50, 0.75, 1.00
    # gsm8k_acc >= 0.58 -> eligible: 0.50 (0.58) only! Highest R is 0.50.
    res = select_best_gamma(grid, non_inferiority_tol=0.02)
    assert res["selected_gamma"] == pytest.approx(0.50)
    assert res["selection_rationale"] == "passed_finqa_non_inferiority_and_gsm8k_non_degradation"


def test_project_budget_tiers() -> None:
    fast_gpu = {
        "sft_100_d2_wall_time_sec": 30.0,
        "hf_eval_50_cold_start_sec": 10.0,
        "hf_eval_50_gen_time_sec": 20.0,
        "vllm_check": {"supported": True, "comparison": {"hf_tokens_per_sec": 100.0, "vllm_tokens_per_sec": 400.0}},
    }
    p_fast = project_budget(fast_gpu, cu_per_hour=5.0, remaining_cu=190.0)
    assert "Tier 0" in p_fast["recommended_degradation_tier"]

    slow_gpu = {
        "sft_100_d2_wall_time_sec": 600.0,
        "hf_eval_50_cold_start_sec": 30.0,
        "hf_eval_50_gen_time_sec": 300.0,
        "vllm_check": {"supported": False},
    }
    p_slow = project_budget(slow_gpu, cu_per_hour=11.0, remaining_cu=190.0)
    assert "Tier 3" in p_slow["recommended_degradation_tier"]
