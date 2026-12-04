"""Unified CLI for FinReason-Lab: prepare, audit-finesse, train-sft, train-kd, evaluate, retention, interpolate."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finreason_lab.cost_model import project_budget
from finreason_lab.data import prepare_stage0_finqa, prepare_stage1_and_retention_manifests, sha256_file
from finreason_lab.distill import apply_lora_interpolation, select_best_gamma
from finreason_lab.evaluate import (
    benchmark_adapter_merge_hf,
    evaluate_finesse_mc_hf,
    evaluate_finesse_mc_vllm,
    evaluate_finqa_hf,
    evaluate_finqa_vllm,
    evaluate_gsm8k_hf,
    evaluate_gsm8k_vllm,
    evaluate_mc_loglik_hf,
    rescore_stage0_outputs,
)
from finreason_lab.retention import compute_learning_retention, mcnemar_test, paired_bootstrap_ci
from finreason_lab.sft import TrainConfig, run_sft


def audit_finesse_bench(raw_finesse_dir: Path, output_path: Path, revision: str) -> dict[str, Any]:
    """Shallow-clone FINESSE-Bench at pinned commit and audit source exclusions & objective scoring feasibility."""
    repo_url = "https://github.com/LimexAILab/FINESSE-Bench.git"
    if not raw_finesse_dir.exists():
        raw_finesse_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(raw_finesse_dir)], check=True)
        subprocess.run(["git", "-C", str(raw_finesse_dir), "fetch", "--depth", "1", "origin", revision], check=True)
        subprocess.run(["git", "-C", str(raw_finesse_dir), "checkout", revision], check=True)

    actual_head = subprocess.check_output(
        ["git", "-C", str(raw_finesse_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    all_files = sorted(
        str(p.relative_to(raw_finesse_dir)).replace("\\", "/")
        for p in raw_finesse_dir.rglob("*")
        if p.is_file() and ".git" not in p.parts
    )

    # Search files mentioning finqa or dataset/benchmark configs
    finqa_mentions: list[str] = []
    data_files: list[str] = []
    config_files: list[str] = []
    for rel in all_files:
        low = rel.lower()
        if "finqa" in low:
            finqa_mentions.append(rel)
        if low.endswith((".json", ".jsonl", ".parquet", ".csv")):
            data_files.append(rel)
        if low.endswith((".yaml", ".yml", ".toml")) or "config" in low or "benchmark" in low:
            config_files.append(rel)

    readme_text = ""
    readme_p = raw_finesse_dir / "README.md"
    if readme_p.exists():
        readme_text = readme_p.read_text(encoding="utf-8", errors="replace")

    dataset_license = ""
    dl_p = raw_finesse_dir / "DATASET_LICENSE"
    if dl_p.exists():
        dataset_license = dl_p.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()

    # Inspect actual question.jsonl subsets inside FINESSE-Bench/data
    sub_benchmarks: dict[str, Any] = {}
    finqa_train_qs: set[str] = set()
    finqa_train_p = Path("data/raw/finqa/train.json")
    if finqa_train_p.exists():
        from finreason_lab.data import normalize_question
        for r in json.loads(finqa_train_p.read_text(encoding="utf-8")):
            q = str((r.get("qa") or {}).get("question", "")).strip()
            if q:
                finqa_train_qs.add(normalize_question(q))

    data_root = raw_finesse_dir / "data"
    if data_root.exists():
        from finreason_lab.data import normalize_question
        for qf in sorted(data_root.glob("*/question.jsonl")):
            bname = qf.parent.name
            rows = [json.loads(l) for l in qf.read_text(encoding="utf-8").splitlines() if l.strip()]
            mc_count = sum(1 for r in rows if any(tok in str(r.get("prompt", "")) for tok in ["A)", "A.", "\nA ", "B)"]))
            single_letter_ans = sum(1 for r in rows if str(r.get("answer", "")).strip() in set("ABCDEFGH"))
            overlap_with_finqa_train = (
                sum(1 for r in rows if normalize_question(str(r.get("prompt", ""))) in finqa_train_qs)
                if finqa_train_qs and bname not in {"finqa", "convfinqa"}
                else None
            )
            sub_benchmarks[bname] = {
                "count": len(rows),
                "mc_prompt_detected": mc_count,
                "single_letter_answer_count": single_letter_ans,
                "exact_prompt_overlap_with_finqa_train": overlap_with_finqa_train,
                "excluded_from_ood_retention": bname in {"finqa", "convfinqa", "VLigaBench-ru", "Trading_TA", "Trading_derivatives", "tatqa"},
            }

    plan = {
        "repo_url": repo_url,
        "pinned_revision": revision,
        "checked_out_head": actual_head,
        "code_license": "Apache-2.0",
        "dataset_license_header": dataset_license or "CC BY-NC 4.0 (per repo DATASET_LICENSE)",
        "repo_file_count": len(all_files),
        "finqa_related_paths_count": len(finqa_mentions),
        "sub_benchmarks_observed": sub_benchmarks,
        "paper3_reported_778_breakdown": {
            "CFA_Level_I": 117,
            "CFA_Level_II": 110,
            "CMT_Level_II": 117,
            "VLigaBench_ru": 109,
            "Trading_TA": 96,
            "Trading_derivatives": 115,
            "FinQA": 114,
            "total": 778,
        },
        "exclusion_policy": {
            "excluded_sources": {
                "finqa": "1147 items excluded — direct FinQA domain/source overlap (114 in Paper 3's 778 subset).",
                "convfinqa": "1488 items excluded — conversational derivative of FinQA.",
                "tatqa": "1668 items held separate for optional Stage 5 OOD table+text check.",
                "VLigaBench-ru": "324 items excluded — Russian language outside English protocol scope.",
                "Trading_TA_and_Trading_derivatives": "413 + 544 items excluded from primary objective scoring (predominantly open-ended answers requiring LLM judge).",
            },
            "clean_objective_ood_candidates": {
                "cfa_like_level_1": "1069 MC items (single-letter discrete answers)",
                "cfa_like_level_2": "293 MC items (single-letter discrete answers)",
                "cmt_like_level_2": "251 MC items (single-letter discrete answers)",
                "cfa_like_level_3_and_cfte_level_1": "Pending MC/open-ended answer-key audit before Stage 1 freeze",
            },
            "reporting_label": "FINESSE-clean/objective subset (never official full FINESSE-Bench score)",
        },
        "formal_test_version_plan": {
            "finqa_public_test": {
                "source": "czyssrs/FinQA@0f16e2867befa6840783e58be38c9efb9229d742 (dataset/test.json)",
                "expected_count": 1147,
                "stage0_read_access": "BLOCKED by permission boundary",
            },
            "gsm8k_main_test": {
                "source": "openai/gsm8k@740312add88f781978c0658806c59bc2815b9866 (main test)",
                "expected_count": 1319,
                "stage0_read_access": "BLOCKED by permission boundary",
            },
            "mmlu_non_finance": {
                "source": "cais/mmlu@c30699e8356da336a370243923dbaf21066bb9fe",
                "target_count": "100-200 frozen non-finance items via conditional log-likelihood",
                "stage0_read_access": "BLOCKED by permission boundary",
            },
        },
        "readme_mentions_finqa": "finqa" in readme_text.lower(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(prog="finreason-lab", description="FinReason-Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare & audit Stage 0 FinQA manifests")
    p_prep.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
    p_prep.add_argument("--skip-tokenizer", action="store_true")

    p_fin = sub.add_parser("audit-finesse", help="Audit FINESSE-Bench exclusions and test version plan")
    p_fin.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
    p_fin.add_argument("--output", type=Path, default=Path("data/manifests/stage0/finesse_exclusion_plan.json"))

    p_pret = sub.add_parser("prepare-retention", help="Prepare Stage 1 FinQA, GSM8K train-dev, FINESSE-clean, and MMLU val manifests")
    p_pret.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
    p_pret.add_argument("--skip-tokenizer", action="store_true")

    for cmd_name in ("train-sft", "train-kd"):
        p_tr = sub.add_parser(cmd_name, help=f"Run {cmd_name}")
        p_tr.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
        p_tr.add_argument("--manifest", type=str, required=True)
        p_tr.add_argument("--output-dir", type=str, required=True)
        p_tr.add_argument("--run-name", type=str, default=None)
        p_tr.add_argument("--resume-from", type=str, default=None)

    for ev_cmd in ("evaluate", "eval-gsm8k", "eval-finesse"):
        p_ev = sub.add_parser(ev_cmd, help=f"Run {ev_cmd}")
        p_ev.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
        p_ev.add_argument("--manifest", type=Path, required=True)
        p_ev.add_argument("--output", type=Path, required=True)
        p_ev.add_argument("--split", type=str, default="dev")
        p_ev.add_argument("--adapter-dir", type=Path, default=None)
        p_ev.add_argument("--merge-adapter", action="store_true")
        p_ev.add_argument("--no-resume", action="store_true")
        p_ev.add_argument("--backend", choices=["hf", "vllm"], default="hf")
        p_ev.add_argument("--enable-thinking", action="store_true")
        p_ev.add_argument("--max-new-tokens", type=int, default=512)
        p_ev.add_argument("--batch-size", type=int, default=8)
        p_ev.add_argument("--fewshot-path", type=Path, default=None)
        p_ev.add_argument("--allow-confirmatory-test", action="store_true")
        p_ev.add_argument("--frozen-config-hash", type=str, default=None)
        p_ev.add_argument("--frozen-registry", type=Path, default=None)

    p_mm = sub.add_parser("eval-mmlu", help="Evaluate MMLU non-finance subset via conditional log-likelihood")
    p_mm.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
    p_mm.add_argument("--manifest", type=Path, required=True)
    p_mm.add_argument("--fewshot-dev-path", type=Path, required=True)
    p_mm.add_argument("--output", type=Path, required=True)
    p_mm.add_argument("--split", type=str, default="validation")
    p_mm.add_argument("--adapter-dir", type=Path, default=None)
    p_mm.add_argument("--merge-adapter", action="store_true")
    p_mm.add_argument("--allow-confirmatory-test", action="store_true")
    p_mm.add_argument("--frozen-config-hash", type=str, default=None)
    p_mm.add_argument("--frozen-registry", type=Path, default=None)

    p_ret = sub.add_parser("retention", help="Compute learning-retention 2x2 matrix and paired CIs")
    p_ret.add_argument("--baseline-eval", type=Path, required=True)
    p_ret.add_argument("--trained-eval", type=Path, required=True)
    p_ret.add_argument("--output", type=Path, required=True)
    p_ret.add_argument("--cluster-by-doc", action="store_true")
    p_ret.add_argument("--metric", choices=["strict", "semantic"], default="strict")

    p_int = sub.add_parser("interpolate", help="Save a gamma-interpolated LoRA adapter (W0 + gamma * DeltaW)")
    p_int.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
    p_int.add_argument("--adapter-dir", type=Path, required=True)
    p_int.add_argument("--gamma", type=float, required=True)
    p_int.add_argument("--output-dir", type=Path, required=True)

    p_sg = sub.add_parser("select-gamma", help="Select E05 gamma from dev grid using pre-registered non-inferiority rule")
    p_sg.add_argument("--grid-json", type=Path, required=True)
    p_sg.add_argument("--output", type=Path, required=True)
    p_sg.add_argument("--tol", type=float, default=0.02)

    p_pc = sub.add_parser("project-cost", help="Project Stages 1-5 GPU-hour budget from compute_profile.json")
    p_pc.add_argument("--profile", type=Path, default=Path("reports/stage0/compute_profile.json"))
    p_pc.add_argument("--cu-per-hour", type=float, default=None)
    p_pc.add_argument("--remaining-cu", type=float, default=None)
    p_pc.add_argument("--budget-gpu-hours", type=float, default=None)
    p_pc.add_argument("--output", type=Path, default=Path("reports/stage0/budget_projection.json"))

    p_rs = sub.add_parser("rescore-stage0", help="Zero-GPU dual rescoring of saved Stage 0 predictions")
    p_rs.add_argument("--output-dir", type=Path, default=Path("reports/stage0/rescored"))

    p_bm = sub.add_parser("benchmark-merge", help="Benchmark unmerged PEFT vs isolated merge_and_unload()")
    p_bm.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"))
    p_bm.add_argument("--manifest", type=Path, required=True)
    p_bm.add_argument("--adapter-dir", type=Path, required=True)
    p_bm.add_argument("--output-dir", type=Path, required=True)
    p_bm.add_argument("--split", type=str, default="dev")
    p_bm.add_argument("--batch-size", type=int, default=8)
    p_bm.add_argument("--max-new-tokens", type=int, default=512)

    args = parser.parse_args()

    if args.command == "prepare":
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        tok = None
        if not args.skip_tokenizer:
            tok = AutoTokenizer.from_pretrained(cfg["model"]["name_or_path"], revision=cfg["model"]["revision"])
        meta = prepare_stage0_finqa(
            raw_dir=Path("data/raw/finqa"),
            manifest_dir=Path("data/manifests/stage0"),
            finqa_revision=cfg["datasets"]["finqa"]["revision"],
            tokenizer=tok,
            stage0_train_size=int(cfg["datasets"]["finqa"]["stage0_train_size"]),
            stage0_dev_size=int(cfg["datasets"]["finqa"]["stage0_dev_size"]),
            stage1_pool_size=int(cfg["datasets"]["finqa"]["stage1_train_pool_size"]),
            rl_reserved_size=int(cfg["datasets"]["finqa"]["rl_reserved_pool_size"]),
            seed=int(cfg["training"]["seed"]),
        )
        print(json.dumps({"status": "ok", "manifests": meta["manifests"]}, indent=2))

    elif args.command == "audit-finesse":
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        plan = audit_finesse_bench(
            raw_finesse_dir=Path("data/raw/finesse_bench"),
            output_path=args.output,
            revision=cfg["datasets"]["finesse_bench"]["revision"],
        )
        print(json.dumps({"status": "ok", "repo_file_count": plan["repo_file_count"]}, indent=2))

    elif args.command == "prepare-retention":
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        tok = None
        if not args.skip_tokenizer:
            tok = AutoTokenizer.from_pretrained(cfg["model"]["name_or_path"], revision=cfg["model"]["revision"])
        summary = prepare_stage1_and_retention_manifests(
            raw_dir=Path("data/raw"),
            stage0_manifest_dir=Path("data/manifests/stage0"),
            stage1_manifest_dir=Path("data/manifests/stage1"),
            finesse_raw_dir=Path("data/raw/finesse_bench"),
            finqa_revision=cfg["datasets"]["finqa"]["revision"],
            gsm8k_revision=cfg["datasets"]["gsm8k"]["revision"],
            mmlu_revision=cfg["datasets"]["mmlu"]["revision"],
            tokenizer=tok,
            seed=int(cfg["training"]["seed"]),
        )
        print(json.dumps({"status": "ok", "manifests": summary["manifests"]}, indent=2))

    elif args.command in ("train-sft", "train-kd"):
        tc = TrainConfig.from_yaml(
            args.config,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            use_kd=(args.command == "train-kd"),
            run_name=args.run_name,
            resume_from_checkpoint=args.resume_from,
        )
        meta = run_sft(tc)
        print(json.dumps({"status": "ok", "run_id": meta["run_id"], "final_loss": meta["final_loss"]}, indent=2))

    elif args.command in ("evaluate", "eval-gsm8k", "eval-finesse"):
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        fn_map = {
            ("evaluate", "hf"): evaluate_finqa_hf,
            ("evaluate", "vllm"): evaluate_finqa_vllm,
            ("eval-gsm8k", "hf"): evaluate_gsm8k_hf,
            ("eval-gsm8k", "vllm"): evaluate_gsm8k_vllm,
            ("eval-finesse", "hf"): evaluate_finesse_mc_hf,
            ("eval-finesse", "vllm"): evaluate_finesse_mc_vllm,
        }
        fn = fn_map[(args.command, args.backend)]
        expected_hash = (
            sha256_file(args.frozen_registry if args.frozen_registry else args.config)
            if args.allow_confirmatory_test or any(t in args.split.lower() for t in ("test", "confirmatory", "holdout"))
            else None
        )
        kwargs: dict[str, Any] = dict(
            model_name_or_path=cfg["model"]["name_or_path"],
            model_revision=cfg["model"]["revision"],
            manifest_path=args.manifest,
            output_path=args.output,
            split_name=args.split,
            adapter_dir=args.adapter_dir,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
            fewshot_exemplars_path=args.fewshot_path,
            allow_confirmatory_test=args.allow_confirmatory_test,
            frozen_config_hash=args.frozen_config_hash,
            expected_config_hash=expected_hash,
        )
        if args.backend == "hf":
            kwargs["batch_size"] = args.batch_size
            kwargs["merge_adapter"] = args.merge_adapter
            kwargs["resume"] = not args.no_resume
        rep = fn(**kwargs)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "strict_accuracy": rep["strict_accuracy"],
                    "semantic_accuracy": rep["semantic_accuracy"],
                    "format_compliance_rate": rep["format_compliance_rate"],
                    "n_total": rep["n_total"],
                },
                indent=2,
            )
        )

    elif args.command == "eval-mmlu":
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        expected_hash = (
            sha256_file(args.frozen_registry if args.frozen_registry else args.config)
            if args.allow_confirmatory_test or any(t in args.split.lower() for t in ("test", "confirmatory", "holdout"))
            else None
        )
        rep = evaluate_mc_loglik_hf(
            model_name_or_path=cfg["model"]["name_or_path"],
            model_revision=cfg["model"]["revision"],
            manifest_path=args.manifest,
            output_path=args.output,
            fewshot_dev_path=args.fewshot_dev_path,
            split_name=args.split,
            adapter_dir=args.adapter_dir,
            merge_adapter=args.merge_adapter,
            allow_confirmatory_test=args.allow_confirmatory_test,
            frozen_config_hash=args.frozen_config_hash,
            expected_config_hash=expected_hash,
        )
        print(json.dumps({"status": "ok", "accuracy": rep["accuracy"], "n_total": rep["n_total"]}, indent=2))

    elif args.command == "select-gamma":
        grid = json.loads(args.grid_json.read_text(encoding="utf-8"))
        res = select_best_gamma(grid, non_inferiority_tol=args.tol)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"status": "ok", "selected_gamma": res["selected_gamma"], "rationale": res["selection_rationale"]}))

    elif args.command == "project-cost":
        prof = json.loads(args.profile.read_text(encoding="utf-8"))
        if not prof.get("measured_gpu"):
            raise RuntimeError("compute_profile.json has no measured_gpu yet (GPU validation pending).")
        proj = project_budget(
            prof["measured_gpu"],
            cu_per_hour=args.cu_per_hour,
            remaining_cu=args.remaining_cu,
            budget_gpu_hours=args.budget_gpu_hours,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(proj, indent=2), encoding="utf-8")
        print(json.dumps(proj, indent=2))

    elif args.command == "rescore-stage0":
        summary = rescore_stage0_outputs(output_dir=args.output_dir)
        print(json.dumps({"status": "ok", "reports": summary["reports"]}, indent=2))

    elif args.command == "benchmark-merge":
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        summary = benchmark_adapter_merge_hf(
            model_name_or_path=cfg["model"]["name_or_path"],
            model_revision=cfg["model"]["revision"],
            manifest_path=args.manifest,
            adapter_dir=args.adapter_dir,
            output_dir=args.output_dir,
            split_name=args.split,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        print(json.dumps(summary, indent=2))

    elif args.command == "retention":
        b = json.loads(args.baseline_eval.read_text(encoding="utf-8"))["results"]
        t = json.loads(args.trained_eval.read_text(encoding="utf-8"))["results"]
        b_map = {x["id"]: x for x in b}
        t_map = {x["id"]: x for x in t}
        ids = sorted(set(b_map.keys()) & set(t_map.keys()))
        field = "semantic_correct" if args.metric == "semantic" else "correct"
        c0 = [bool(b_map[i].get(field, b_map[i]["correct"])) for i in ids]
        c1 = [bool(t_map[i].get(field, t_map[i]["correct"])) for i in ids]
        docs = [str(b_map[i].get("doc_id", i)) for i in ids] if args.cluster_by_doc else None
        metrics = compute_learning_retention(c0, c1)
        cis = paired_bootstrap_ci(c0, c1, cluster_ids=docs)
        mc = mcnemar_test(metrics.n10, metrics.n01)
        out = {"metric": args.metric, "metrics": metrics.to_dict(), "bootstrap_ci": cis, "mcnemar": mc}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))

    elif args.command == "interpolate":
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        base = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name_or_path"], revision=cfg["model"]["revision"], torch_dtype=torch.float32
        )
        peft_m = PeftModel.from_pretrained(base, args.adapter_dir)
        scaled = apply_lora_interpolation(peft_m, gamma=args.gamma)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        peft_m.save_pretrained(args.output_dir)
        print(json.dumps({"status": "ok", "gamma": args.gamma, "scaled_tensors": scaled}))


if __name__ == "__main__":
    main()
