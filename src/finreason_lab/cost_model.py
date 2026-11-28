"""GPU-hour primary compute budget projector with per-task throughputs & degradation-tier planner."""

from __future__ import annotations

from typing import Any


def project_budget(
    measured_gpu_profile: dict[str, Any],
    cu_per_hour: float | None = None,
    remaining_cu: float | None = None,
    safety_buffer: float = 1.25,
    stage1_train_size: int = 1000,
    num_train_epochs: int = 2,
    budget_gpu_hours: float | None = None,
) -> dict[str, Any]:
    """Project GPU hours (primary) and optional CU equivalents from measured Stage 0+ T4 timings.

    Removes hardcoded paid-CU balance assumptions (e.g. no assumed 190 CU wallet) so free Colab T4
    runs are planned primarily by cumulative GPU hours with per-task/model throughputs.
    """
    if cu_per_hour is not None and cu_per_hour <= 0:
        raise ValueError(f"cu_per_hour must be > 0 when supplied, got {cu_per_hour}")

    sft_100_d2_sec = float(measured_gpu_profile["sft_100_d2_wall_time_sec"])
    sft_100_d1_sec = float(measured_gpu_profile.get("sft_100_d1_wall_time_sec", sft_100_d2_sec * 0.80))
    cold_sec = float(measured_gpu_profile.get("hf_eval_50_cold_start_sec", 20.0))

    # Support separate measured throughputs for base HF, merged LoRA HF, unmerged PEFT HF, and FinQA vs GSM8K
    eval_50_base_sec = float(measured_gpu_profile["hf_eval_50_gen_time_sec"])
    merge_bench = measured_gpu_profile.get("merge_benchmark") or {}
    merged_50_sec = float(merge_bench.get("merged_gen_time_sec", eval_50_base_sec * 1.10))
    unmerged_50_sec = float(merge_bench.get("unmerged_gen_time_sec", measured_gpu_profile.get("peft_eval_50_gen_time_sec", eval_50_base_sec * 2.5)))

    use_merged = bool(merge_bench.get("speedup_ratio", 1.0) >= 1.10 or "merged_gen_time_sec" not in merge_bench)
    eval_50_lora_sec = merged_50_sec if use_merged else unmerged_50_sec
    eval_backend = "hf_merged" if use_merged else "hf_peft"

    vllm_info = measured_gpu_profile.get("vllm_check") or {}
    if vllm_info.get("supported") and vllm_info.get("comparison"):
        hf_tps = float(vllm_info["comparison"].get("hf_tokens_per_sec") or 0.0)
        vllm_tps = float(vllm_info["comparison"].get("vllm_tokens_per_sec") or 0.0)
        if hf_tps > 0 and vllm_tps > 0:
            eval_50_base_sec = eval_50_base_sec * (hf_tps / vllm_tps)
            eval_50_lora_sec = eval_50_base_sec
            eval_backend = "vllm"

    gsm8k_eval_scale = float(measured_gpu_profile.get("gsm8k_vs_finqa_time_ratio", 1.15))

    scale = stage1_train_size / 100.0
    e02_1ep_hours = (sft_100_d2_sec * scale * safety_buffer) / 3600.0
    e01_1ep_hours = (sft_100_d1_sec * scale * safety_buffer) / 3600.0
    e02_hours = e02_1ep_hours * num_train_epochs
    e01_hours = e01_1ep_hours * num_train_epochs
    e03_hours = e02_hours
    e04_hours = e02_hours * 1.85

    def _eval_hours(num_models: int, finqa_items: int, gsm8k_items: int = 0, is_base: bool = False) -> float:
        per50 = eval_50_base_sec if is_base else eval_50_lora_sec
        gen_sec = num_models * ((finqa_items / 50.0) * per50 + (gsm8k_items / 50.0) * per50 * gsm8k_eval_scale)
        tot_sec = (gen_sec + num_models * cold_sec) * safety_buffer
        return tot_sec / 3600.0

    # Stage 1: E00 (zero-shot + 3-shot FinQA 200 + GSM8K 150 + thinking 80) + E01/E02 (2 ep, 4 ckpts each)
    e00_eval_hours = _eval_hours(1, 400, 150, is_base=True) + _eval_hours(1, 50, 30, is_base=True) * 2.0
    e01_e02_eval_hours = _eval_hours(8, 200, 150, is_base=False) + _eval_hours(2, 50, 30, is_base=False) * 2.0
    stage1_hours = e01_hours + e02_hours + e00_eval_hours + e01_e02_eval_hours
    stage2_hours = e03_hours + _eval_hours(4, 200, 150, is_base=False)
    stage3_seed42_hours = e04_hours + _eval_hours(6, 200, 150, is_base=False)
    stage3_extra_2seeds_hours = 2.0 * (e02_hours + e04_hours)

    confirmatory_core_3seed_hours = _eval_hours(6, 1147, 1319, is_base=False) + _eval_hours(1, 1147, 1319, is_base=True)
    confirmatory_core_1seed_hours = _eval_hours(2, 1147, 1319, is_base=False) + _eval_hours(1, 1147, 1319, is_base=True)
    confirmatory_controls_hours = _eval_hours(3, 1147, 1319, is_base=False)
    supplement_hours = _eval_hours(3, 250, 200, is_base=False)

    total_full_3seed_h = (
        stage1_hours
        + stage2_hours
        + stage3_seed42_hours
        + stage3_extra_2seeds_hours
        + confirmatory_core_3seed_hours
        + confirmatory_controls_hours
        + supplement_hours
    )
    total_1seed_plus_controls_h = (
        stage1_hours
        + stage2_hours
        + stage3_seed42_hours
        + confirmatory_core_1seed_hours
        + confirmatory_controls_hours
        + supplement_hours
    )
    total_1seed_core_only_h = stage1_hours + stage2_hours + stage3_seed42_hours + confirmatory_core_1seed_hours

    effective_hours_budget = budget_gpu_hours
    if effective_hours_budget is None and remaining_cu is not None and cu_per_hour is not None:
        effective_hours_budget = remaining_cu / cu_per_hour

    if effective_hours_budget is None:
        tier = "Free Colab T4 session-paced schedule (no CU wallet ceiling; track cumulative GPU hours per stage)"
    elif total_full_3seed_h <= effective_hours_budget:
        tier = "Tier 0: Full 3-seed Core + Confirmatory Controls + Supplement feasible"
    elif total_1seed_plus_controls_h <= effective_hours_budget:
        tier = "Tier 1/2: Run 1-seed Core + Confirmatory Controls + Supplement; defer extra 2 seeds or P1 stress/Replay"
    elif total_1seed_core_only_h <= effective_hours_budget:
        tier = "Tier 2: Protect 1-seed Confirmatory Core (E00, E02-42, E04-42) on full FinQA+GSM8K; drop extra diagnostics"
    else:
        tier = "Tier 3: Insufficient GPU-hour budget for full confirmatory core — reduce train scale or prioritize Stage 1 first"

    out: dict[str, Any] = {
        "primary_budget_metric": "cumulative_gpu_hours",
        "inputs": {
            "stage1_train_size": stage1_train_size,
            "num_train_epochs": num_train_epochs,
            "safety_buffer": safety_buffer,
            "eval_backend_assumed": eval_backend,
            "budget_gpu_hours": effective_hours_budget,
            "cu_per_hour_reference": cu_per_hour,
            "remaining_cu_reference": remaining_cu,
        },
        "per_task_throughput_basis": {
            "sft_100_d1_sec": round(sft_100_d1_sec, 2),
            "sft_100_d2_sec": round(sft_100_d2_sec, 2),
            "eval_50_base_hf_sec": round(eval_50_base_sec, 2),
            "eval_50_lora_sec": round(eval_50_lora_sec, 2),
            "cold_start_sec": round(cold_sec, 2),
            "gsm8k_vs_finqa_time_ratio": gsm8k_eval_scale,
        },
        "projected_gpu_hours": {
            "stage1_e00_e01_e02_and_dev": round(stage1_hours, 2),
            "stage2_e03_and_dev": round(stage2_hours, 2),
            "stage3_e04_seed42_and_e05_grid": round(stage3_seed42_hours, 2),
            "stage3_extra_2_paired_seeds": round(stage3_extra_2seeds_hours, 2),
            "confirmatory_core_3seed_7x2466": round(confirmatory_core_3seed_hours, 2),
            "confirmatory_core_1seed_3x2466": round(confirmatory_core_1seed_hours, 2),
            "confirmatory_controls_3x2466": round(confirmatory_controls_hours, 2),
            "supplement_finesse_mmlu_thinking": round(supplement_hours, 2),
            "total_full_3seed_plan": round(total_full_3seed_h, 2),
            "total_1seed_plus_controls_plan": round(total_1seed_plus_controls_h, 2),
            "total_1seed_core_only_plan": round(total_1seed_core_only_h, 2),
        },
        "recommended_degradation_tier": tier,
    }
    if cu_per_hour is not None:
        out["optional_reference_cu"] = {
            k: round(v * cu_per_hour, 2) for k, v in out["projected_gpu_hours"].items()
        }
    return out
