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
    p_free = project_budget(fast_gpu)
    assert p_free["primary_budget_metric"] == "cumulative_gpu_hours"
    assert "Free Colab T4" in p_free["recommended_degradation_tier"]
    assert "optional_reference_cu" not in p_free

    p_fast = project_budget(fast_gpu, cu_per_hour=5.0, remaining_cu=190.0)
    assert "Tier 0" in p_fast["recommended_degradation_tier"]

    slow_gpu = {
        "sft_100_d2_wall_time_sec": 600.0,
        "hf_eval_50_cold_start_sec": 30.0,
        "hf_eval_50_gen_time_sec": 300.0,
        "vllm_check": {"supported": False},
    }
    p_slow = project_budget(slow_gpu, budget_gpu_hours=5.0)
    assert "Tier 3" in p_slow["recommended_degradation_tier"]


def test_grad_accum_window_divisor_and_scaler_skip_accounting() -> None:
    from finreason_lab.sft import compute_grad_accum_window_divisor

    # Length 5 with grad_accum=4 -> window 0 has [4,4,4,4], incomplete tail window 1 has [1]
    assert [compute_grad_accum_window_divisor(i, 5, 4) for i in range(5)] == [4, 4, 4, 4, 1]
    # Length 7 with grad_accum=4 -> window 0 has [4,4,4,4], incomplete tail window 1 has [3,3,3]
    assert [compute_grad_accum_window_divisor(i, 7, 4) for i in range(7)] == [4, 4, 4, 4, 3, 3, 3]


def test_sft_checkpoint_resume_matches_uninterrupted(tmp_path: Path) -> None:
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
    manifest = tmp_path / "train.jsonl"
    save_jsonl(
        manifest,
        [{"id": f"ex_{i}", "prompt": f"Q {i}", "target": f"<answer>{i}</answer>"} for i in range(7)],
    )

    torch.manual_seed(17)
    base_full = Qwen3ForCausalLM(cfg_model)
    init_state = {k: v.clone() for k, v in base_full.state_dict().items()}
    tok = DummyTokenizer(vocab_size=128)

    # Full 2-epoch uninterrupted run with uneven batch count (7 samples / micro_bs 1, grad_accum 4 -> 2 steps/epoch)
    tcfg_full = TrainConfig(
        run_name="full_run",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "full"),
        seed=42,
        micro_batch_size=1,
        grad_accum_steps=4,
        num_epochs=2,
        lora_r=4,
        lora_alpha=8,
        save_checkpoint_epochs=[0.5, 1.0, 2.0],
    )
    meta_full = run_sft(tcfg_full, model_override=base_full, tokenizer_override=tok, verify_reload=False)
    assert meta_full["attempted_steps"] == 4
    assert meta_full["completed_optimizer_steps"] == 4
    assert meta_full["skipped_optimizer_steps"] == 0
    assert len(meta_full["intermediate_checkpoints"]) == 3

    # Resume from step 2 (epoch 1.0 checkpoint) on an identical initial base model -> exact same final step loss & LoRA norm
    base_res = Qwen3ForCausalLM(cfg_model)
    base_res.load_state_dict(init_state)
    ckpt_mid = meta_full["intermediate_checkpoints"][1]["path"]
    tcfg_res = TrainConfig(
        run_name="res_run",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "resumed"),
        seed=42,
        micro_batch_size=1,
        grad_accum_steps=4,
        num_epochs=2,
        lora_r=4,
        lora_alpha=8,
        save_checkpoint_epochs=[2.0],
        resume_from_checkpoint=ckpt_mid,
    )
    meta_res = run_sft(tcfg_res, model_override=base_res, tokenizer_override=tok, verify_reload=False)
    assert meta_res["steps"] == meta_full["steps"] == 4
    assert meta_res["completed_optimizer_steps"] == 4
    assert meta_res["final_loss"] == pytest.approx(meta_full["final_loss"], rel=1e-5, abs=1e-6)
    assert meta_res["lora_delta_norm_after"] == pytest.approx(meta_full["lora_delta_norm_after"], rel=1e-5, abs=1e-6)


def test_partial_eval_cache_load(tmp_path: Path) -> None:
    import json
    from finreason_lab.evaluate import _load_partial_eval_items

    partial = tmp_path / "eval.json.partial.jsonl"
    partial.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "cache_key": "k1", "raw_output": "<answer>1</answer>"}),
                json.dumps({"id": "b", "cache_key": "stale", "raw_output": "<answer>2</answer>"}),
                "{corrupt_json_tail",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = _load_partial_eval_items(partial, {"a": "k1", "b": "k2"})
    assert list(loaded.keys()) == ["a"]


def test_conflict_aware_sft_effective_lambda_accounting_and_resume(tmp_path: Path) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from finreason_lab.data import save_jsonl
    from finreason_lab.sft import TrainConfig, run_sft
    from tests.test_losses_and_distill import DummyTokenizer

    tok = DummyTokenizer(vocab_size=64)
    manifest = tmp_path / "train_varlen.jsonl"
    # Variable target lengths to test sample-mean vs global-token-mean lambda divergence + resume parity
    rows = [
        {"id": "short_1", "prompt": "A is 10", "target": "<answer>10</answer>"},
        {"id": "long_1", "prompt": "B is 20 and 5", "target": "Step 0: add(20, 5) = 25 Step 1: multiply(#0, 2) = 50 <answer>50</answer>"},
        {"id": "short_2", "prompt": "C is 30", "target": "<answer>30</answer>"},
        {"id": "long_2", "prompt": "D is 40 and 8", "target": "Step 0: subtract(40, 8) = 32 Step 1: divide(#0, 2) = 16 <answer>16</answer>"},
    ]
    save_jsonl(manifest, rows)

    cfg_model = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
    )
    torch.manual_seed(17)
    base_full = Qwen3ForCausalLM(cfg_model)
    init_state = {k: v.clone() for k, v in base_full.state_dict().items()}

    # 1. Conflict-aware SFT with grad_accum_steps=2 and checkpoints at 1.0 & 2.0 epochs
    cfg_full = TrainConfig(
        run_name="e04s_tiny_full",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "e04s_full"),
        seed=42,
        micro_batch_size=1,
        grad_accum_steps=2,
        num_epochs=2,
        lora_r=4,
        lora_alpha=8,
        use_kd=True,
        kd_mode="conflict_aware",
        kd_surprise_threshold=1.07576,
        kd_high_conflict_weight=0.2,
        kd_low_conflict_weight=0.8,
        kd_chunk_size=4,
        save_checkpoint_epochs=[1.0, 2.0],
    )
    meta_full = run_sft(cfg_full, model_override=base_full, tokenizer_override=tok, verify_reload=False)
    assert meta_full["steps"] == 4
    assert 0.2 <= meta_full["effective_kd_weight_sample_mean"] <= 0.8
    assert 0.2 <= meta_full["effective_kd_weight_global_token"] <= 0.8

    # Resume from epoch 1.0 checkpoint matches uninterrupted E04s run identically
    base_res = Qwen3ForCausalLM(cfg_model)
    base_res.load_state_dict(init_state)
    cfg_res = TrainConfig(
        run_name="e04s_tiny_res",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "e04s_res"),
        seed=42,
        micro_batch_size=1,
        grad_accum_steps=2,
        num_epochs=2,
        lora_r=4,
        lora_alpha=8,
        use_kd=True,
        kd_mode="conflict_aware",
        kd_surprise_threshold=1.07576,
        kd_high_conflict_weight=0.2,
        kd_low_conflict_weight=0.8,
        kd_chunk_size=4,
        save_checkpoint_epochs=[2.0],
        resume_from_checkpoint=meta_full["intermediate_checkpoints"][0]["path"],
    )
    meta_res = run_sft(cfg_res, model_override=base_res, tokenizer_override=tok, verify_reload=False)
    assert meta_res["final_loss"] == pytest.approx(meta_full["final_loss"], rel=1e-5, abs=1e-6)
    assert meta_res["effective_kd_weight_sample_mean"] == pytest.approx(meta_full["effective_kd_weight_sample_mean"], rel=1e-6)
    assert meta_res["effective_kd_weight_global_token"] == pytest.approx(meta_full["effective_kd_weight_global_token"], rel=1e-6)

    # 2. Random-permuted mode (E04r) preserves exact per-sample & global high/low weights when seed is deterministic
    base_perm = Qwen3ForCausalLM(cfg_model)
    base_perm.load_state_dict(init_state)
    cfg_perm = TrainConfig(
        run_name="e04r_tiny",
        model_name_or_path="tiny",
        model_revision="local",
        manifest_path=str(manifest),
        output_dir=str(tmp_path / "e04r"),
        seed=42,
        micro_batch_size=1,
        grad_accum_steps=2,
        num_epochs=2,
        lora_r=4,
        lora_alpha=8,
        use_kd=True,
        kd_mode="random_permuted",
        kd_surprise_threshold=1.07576,
        kd_high_conflict_weight=0.2,
        kd_low_conflict_weight=0.8,
        kd_permute_seed=42,
        kd_chunk_size=4,
        save_checkpoint_epochs=[2.0],
    )
    meta_perm = run_sft(cfg_perm, model_override=base_perm, tokenizer_override=tok, verify_reload=False)
    assert meta_perm["high_conflict_token_fraction"] == pytest.approx(meta_full["high_conflict_token_fraction"], rel=1e-5)
    assert meta_perm["effective_kd_weight_sample_mean"] == pytest.approx(meta_full["effective_kd_weight_sample_mean"], rel=1e-5)


