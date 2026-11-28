"""Compute budget projector & Section 10.3 degradation-tier planner from measured GPU throughput."""

from __future__ import annotations

from typing import Any


def project_budget(
    measured_gpu_profile: dict[str, Any],
    cu_per_hour: float,
    remaining_cu: float = 190.0,
    safety_buffer: float = 1.25,
    stage1_train_size: int = 1000,
) -> dict[str, Any]:
    """Project Stages 1-5 CU requirements strictly from Stage 0 measured GPU timing/throughput.

    Expects `measured_gpu_profile` fields from `compute_profile.json["measured_gpu"]`:
      - `sft_100_d2_wall_time_sec`
      - `hf_eval_50_cold_start_sec`
      - `hf_eval_50_gen_time_sec` (and optionally `vllm_check.comparison.vllm_tokens_per_sec` / `vllm_eval_sec`)
    """
    if cu_per_hour <= 0:
        raise ValueError(f"cu_per_hour must be > 0, got {cu_per_hour}")

    sft_100_sec = float(measured_gpu_profile["sft_100_d2_wall_time_sec"])
    cold_sec = float(measured_gpu_profile.get("hf_eval_50_cold_start_sec", 20.0))
    eval_50_hf_sec = float(measured_gpu_profile["hf_eval_50_gen_time_sec"])

    # Use vLLM throughput speedup if verified compatible, else HF batched generation
    vllm_info = measured_gpu_profile.get("vllm_check") or {}
    eval_50_sec = eval_50_hf_sec
    eval_backend = "hf"
    if vllm_info.get("supported") and vllm_info.get("comparison"):
        hf_tps = float(vllm_info["comparison"].get("hf_tokens_per_sec") or 0.0)
        vllm_tps = float(vllm_info["comparison"].get("vllm_tokens_per_sec") or 0.0)
        if hf_tps > 0 and vllm_tps > 0:
            eval_50_sec = eval_50_hf_sec * (hf_tps / vllm_tps)
            eval_backend = "vllm"

    scale = stage1_train_size / 100.0
    # E02 (D2) 1 epoch baseline; E01 (D1) shorter outputs (~0.75x tokens/time); E03 same steps as E02
    e02_hours = (sft_100_sec * scale * safety_buffer) / 3600.0
    e01_hours = (sft_100_sec * scale * 0.8 * safety_buffer) / 3600.0
    e03_hours = e02_hours
    # E04 KD runs frozen teacher + student forward (~1.85x SFT wall time)
    e04_hours = e02_hours * 1.85

    def _eval_cu(num_models: int, items_per_model: int) -> float:
        gen_hours = (num_models * (items_per_model / 50.0) * eval_50_sec + num_models * cold_sec) / 3600.0
        return gen_hours * safety_buffer * cu_per_hour

    stage1_cu = (e01_hours + e02_hours) * cu_per_hour + _eval_cu(3, 350)  # E00, E01, E02 on FinQA200+GSM150
    stage2_cu = e03_hours * cu_per_hour + _eval_cu(4, 350)  # E03 + checkpoints + thinking dev check
    stage3_seed42_cu = e04_hours * cu_per_hour + _eval_cu(6, 350)  # E04 + E05 gamma grid (5 gammas)
    stage3_extra_2seeds_cu = 2.0 * (e02_hours + e04_hours) * cu_per_hour

    # Confirmatory Core: 7 models (E00 + 3xE02 + 3xE04) * (1147 + 1319 = 2466)
    confirmatory_core_3seed_cu = _eval_cu(7, 2466)
    confirmatory_core_1seed_cu = _eval_cu(3, 2466)  # E00, E02(42), E04(42)
    confirmatory_controls_cu = _eval_cu(3, 2466)  # E01, E03, E05
    supplement_cu = _eval_cu(3, 450)  # FINESSE-clean 200 + MMLU/thinking subset

    total_full_3seed = (
        stage1_cu
        + stage2_cu
        + stage3_seed42_cu
        + stage3_extra_2seeds_cu
        + confirmatory_core_3seed_cu
        + confirmatory_controls_cu
        + supplement_cu
    )
    total_1seed_plus_controls = (
        stage1_cu
        + stage2_cu
        + stage3_seed42_cu
        + confirmatory_core_1seed_cu
        + confirmatory_controls_cu
        + supplement_cu
    )
    total_1seed_core_only = stage1_cu + stage2_cu + stage3_seed42_cu + confirmatory_core_1seed_cu

    if total_full_3seed <= remaining_cu:
        tier = "Tier 0: Full 3-seed Core + Confirmatory Controls + Supplement feasible"
    elif total_1seed_plus_controls <= remaining_cu:
        tier = "Tier 1/2: Run 1-seed Core + Confirmatory Controls + Supplement; defer extra 2 seeds or P1 stress/Replay"
    elif total_1seed_core_only <= remaining_cu:
        tier = "Tier 2: Protect 1-seed Confirmatory Core (E00, E02-42, E04-42) on full FinQA+GSM8K; drop extra diagnostics"
    else:
        tier = "Tier 3: Insufficient remaining CU for full confirmatory core — reduce train scale before freeze or request additional CU"

    return {
        "inputs": {
            "cu_per_hour": cu_per_hour,
            "remaining_cu": remaining_cu,
            "safety_buffer": safety_buffer,
            "stage1_train_size": stage1_train_size,
            "eval_backend_assumed": eval_backend,
        },
        "projected_cu": {
            "stage1_e01_e02_and_dev": round(stage1_cu, 2),
            "stage2_e03_and_dev": round(stage2_cu, 2),
            "stage3_e04_seed42_and_e05_grid": round(stage3_seed42_cu, 2),
            "stage3_extra_2_paired_seeds": round(stage3_extra_2seeds_cu, 2),
            "confirmatory_core_3seed_7x2466": round(confirmatory_core_3seed_cu, 2),
            "confirmatory_core_1seed_3x2466": round(confirmatory_core_1seed_cu, 2),
            "confirmatory_controls_3x2466": round(confirmatory_controls_cu, 2),
            "supplement_finesse_mmlu_thinking": round(supplement_cu, 2),
            "total_full_3seed_plan": round(total_full_3seed, 2),
            "total_1seed_plus_controls_plan": round(total_1seed_plus_controls, 2),
            "total_1seed_core_only_plan": round(total_1seed_core_only, 2),
        },
        "recommended_degradation_tier": tier,
    }
