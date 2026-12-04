"""Freeze V1.0 confirmatory protocol registry BEFORE downloading or reading official test splits."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finreason_lab.data import (  # noqa: E402
    PAIRED_USER_INSTRUCTION,
    SYSTEM_PROMPT,
    USER_INSTRUCTION_D1,
    USER_INSTRUCTION_D2,
    sha256_file,
)


def _sha_optional(rel: str) -> str | None:
    p = ROOT / rel
    return sha256_file(p) if p.exists() else None


def main() -> None:
    s0_cfg = yaml.safe_load((ROOT / "configs/stage0.yaml").read_text(encoding="utf-8"))

    multiseed_cfg_paths = [
        "configs/stage1_e01_d1.yaml",
        "configs/stage1_e02_d2.yaml",
        "configs/stage2_e03_lowlr.yaml",
        "configs/stage3_e04_kd.yaml",
        "configs/stage4_e04b_kd05.yaml",
        "configs/stage4c2_e04m.yaml",
        "configs/stage4c2_e04s.yaml",
        "configs/stage5_e02_d2_seed43.yaml",
        "configs/stage5_e02_d2_seed44.yaml",
        "configs/stage5_e04_kd_seed43.yaml",
        "configs/stage5_e04_kd_seed44.yaml",
    ]
    configs_locked = {}
    for rel in multiseed_cfg_paths:
        p = ROOT / rel
        configs_locked[rel] = {
            "sha256": sha256_file(p),
            "parsed": yaml.safe_load(p.read_text(encoding="utf-8")),
        }

    adapter_specs = [
        ("E01", "experiments/stage1_e01_d1_seed42/adapter", "experiments/stage1_e01_d1_seed42/run_metadata.json"),
        ("E02_seed42", "experiments/stage1_e02_d2_seed42/adapter", "experiments/stage1_e02_d2_seed42/run_metadata.json"),
        ("E03", "experiments/stage2_e03_d2_lowlr_seed42/adapter", "experiments/stage2_e03_d2_lowlr_seed42/run_metadata.json"),
        ("E04_seed42", "experiments/stage3_e04_kd_d2_seed42/adapter", "experiments/stage3_e04_kd_d2_seed42/run_metadata.json"),
        ("E04b_seed42", "experiments/stage4_e04b_kd05_d2_seed42/adapter", "experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json"),
        ("E04m_seed42", "experiments/stage4c2_e04m_d2_seed42/adapter", "experiments/stage4c2_e04m_d2_seed42/run_metadata.json"),
        ("E04s_seed42", "experiments/stage4c2_e04s_d2_seed42/adapter", "experiments/stage4c2_e04s_d2_seed42/run_metadata.json"),
    ]
    existing_adapters: dict[str, Any] = {}
    for key, adir, meta_rel in adapter_specs:
        meta = json.loads((ROOT / meta_rel).read_text(encoding="utf-8"))
        local_sha = _sha_optional(f"{adir}/adapter_model.safetensors")
        recorded_sha = meta.get("adapter_sha256")
        if local_sha is None or local_sha != recorded_sha:
            raise RuntimeError(f"Adapter hash check failed for {key}: local={local_sha}, recorded={recorded_sha}")
        existing_adapters[key] = {
            "adapter_dir": adir,
            "run_id": meta.get("run_id"),
            "adapter_sha256": recorded_sha,
            "run_metadata_sha256": sha256_file(ROOT / meta_rel),
            "lora_delta_norm_after": meta.get("lora_delta_norm_after"),
            "seed": meta.get("seed", 42),
        }

    train_manifests = {
        "d1_train_1000": {
            "path": "data/manifests/stage1/finqa_stage1_train_1000_d1.jsonl",
            "sha256": sha256_file(ROOT / "data/manifests/stage1/finqa_stage1_train_1000_d1.jsonl"),
        },
        "d2_train_1000": {
            "path": "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl",
            "sha256": sha256_file(ROOT / "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl"),
        },
        "finqa_dev_200": {
            "path": "data/manifests/stage1/finqa_dev_quick_200.jsonl",
            "sha256": sha256_file(ROOT / "data/manifests/stage1/finqa_dev_quick_200.jsonl"),
        },
        "gsm8k_dev_150": {
            "path": "data/manifests/stage1/gsm8k_dev_quick_150.jsonl",
            "sha256": sha256_file(ROOT / "data/manifests/stage1/gsm8k_dev_quick_150.jsonl"),
        },
    }

    registry = {
        "protocol_version": "finreason_v1_confirmatory_registry_v1",
        "frozen_pre_test_open": True,
        "baseline_commit": "cbecabfaaaf73c0e05038ce76fd783bd967537dd",
        "base_model": {
            "name_or_path": s0_cfg["model"]["name_or_path"],
            "revision": s0_cfg["model"]["revision"],
            "dtype_policy": "fp16_on_t4",
        },
        "datasets": {
            "finqa_test": {
                "repo_url": s0_cfg["datasets"]["finqa"]["repo_url"],
                "revision": s0_cfg["datasets"]["finqa"]["revision"],
                "source_file": "dataset/test.json",
                "expected_count": 1147,
                "evidence_mode": "oracle_gold_inds_matching_dev200",
                "manifest_target": "data/manifests/v1_confirmatory/finqa_test_1147.jsonl",
            },
            "gsm8k_test": {
                "hf_id": s0_cfg["datasets"]["gsm8k"]["hf_id"],
                "config": "main",
                "split": "test",
                "revision": s0_cfg["datasets"]["gsm8k"]["revision"],
                "expected_count": 1319,
                "manifest_target": "data/manifests/v1_confirmatory/gsm8k_test_1319.jsonl",
            },
        },
        "train_and_dev_manifests": train_manifests,
        "configs_locked": configs_locked,
        "existing_adapters_locked": existing_adapters,
        "multiseed_schedule": {
            "seeds": [42, 43, 44],
            "pairs": [
                {"seed": 42, "e02_config": "configs/stage1_e02_d2.yaml", "e04_config": "configs/stage3_e04_kd.yaml", "status": "trained_in_stage1_3"},
                {"seed": 43, "e02_config": "configs/stage5_e02_d2_seed43.yaml", "e04_config": "configs/stage5_e04_kd_seed43.yaml", "status": "scheduled"},
                {"seed": 44, "e02_config": "configs/stage5_e02_d2_seed44.yaml", "e04_config": "configs/stage5_e04_kd_seed44.yaml", "status": "scheduled"},
            ],
            "invariants": [
                "identical_base_revision_70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "identical_d2_train_manifest_1000",
                "identical_lora_r16_alpha32_dropout0_fp16_lr5e-5_mbs1_ga8_steps250",
                "same_seed_identical_epoch_order_and_lora_initialization",
                "final_checkpoint_ep2p0_step250_selected_without_tuning",
            ],
        },
        "eval_protocol": {
            "enable_thinking": False,
            "system_prompt": SYSTEM_PROMPT,
            "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "finqa_user_instruction": PAIRED_USER_INSTRUCTION,
            "d1_user_instruction": USER_INSTRUCTION_D1,
            "d2_user_instruction": USER_INSTRUCTION_D2,
            "gsm8k_prompt_prefix": "Solve the grade-school math problem carefully and wrap the final numeric answer in <answer>...</answer>.",
            "decoding": {"do_sample": False, "temperature": 0.0, "max_new_tokens": 512, "batch_size": 8, "merge_adapter": True},
            "scorer_version": "stage4_p0_v1_strict_and_semantic_locked",
            "reasoning_style_taxonomy": "6_class_comparable_separate_grounding_and_nl_overlap",
        },
        "statistical_protocol": {
            "finqa_bootstrap": {"method": "cluster_paired", "cluster_key": "doc_id", "n_resamples": 10000, "seed": 42, "alpha": 0.05},
            "gsm8k_bootstrap": {"method": "item_paired", "n_resamples": 10000, "seed": 42, "alpha": 0.05},
            "discordant_pairs_test": "exact_two_sided_mcnemar",
            "finqa_non_inferiority": {"margin": 0.02, "threshold": -0.02, "criterion": "one_sided_95_lower_bound >= -0.02"},
            "multiseed_aggregation": "report_per_seed_plus_mean_sd_without_pooling_identical_test_items_across_seeds",
        },
        "priority_tiers": {
            "tier1_mandatory_core_seed42": ["E00", "E02_seed42", "E04_seed42", "E04m_seed42"],
            "tier2_multiseed_seed43": ["E02_seed43", "E04_seed43"],
            "tier3_multiseed_seed44": ["E02_seed44", "E04_seed44"],
            "tier4_supplementary_controls": ["E01_seed42", "E03_seed42", "E05_interp_gamma0.75_seed42"],
            "excluded_from_new_training": ["E04b", "E04s"],
        },
        "governance_rules": [
            "No edits to algorithms, hyperparameters, prompts, scorers, or selection criteria after reading formal test splits.",
            "Record exact colab usage CU balance before and after every GPU session in reports/stage0/compute_ledger.csv.",
        ],
    }

    out_path = ROOT / "configs/v1_confirmatory_registry.json"
    out_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    reg_sha = sha256_file(out_path)
    print(f"Wrote {out_path} (sha256={reg_sha})")


if __name__ == "__main__":
    main()
