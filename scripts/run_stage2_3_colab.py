"""Non-interactive, subprocess-isolated Stage 2–3 Colab T4 runner.

Covers:
  - diag_thinking: Matched 30-item GSM8K Thinking vs Non-Thinking mechanism ablation (Task 1.4)
  - e05_interp:    Independent W0 + gamma * DeltaW interpolation (E05, gamma in {0.25, 0.50, 0.75})
  - e04_smoke:     GPU parity, zero-teacher-grad, KL(T||S), VRAM & throughput smoke verification (Task 4.1)
  - e03_train / e03_eval_a / e03_eval_b: Low-LR SFT (lr=2.5e-5, E03)
  - e04_train / e04_eval_a / e04_eval_b: Fixed-weight Self-Distillation (0.2 CE + 0.8 KL, E04)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if Path("/content/FinReason-Lab").exists():
    os.chdir("/content/FinReason-Lab")
    _src = "/content/FinReason-Lab/src"
    if _src not in sys.path:
        sys.path.insert(0, _src)

import torch
import yaml
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from finreason_lab.data import build_non_thinking_example, load_jsonl, sha256_file
from finreason_lab.distill import (
    apply_lora_interpolation,
    compute_lora_delta_norm,
    select_best_gamma,
    teacher_forward_logits,
)
from finreason_lab.evaluate import evaluate_gsm8k_hf, inspect_thinking_boundaries
from finreason_lab.losses import self_distillation_loss
from finreason_lab.retention import compute_learning_retention
from finreason_lab.sft import TrainConfig, run_sft


PHASES = [
    "e05_interp",
    "diag_thinking",
    "e04_smoke",
    "e03_train",
    "e03_eval_a",
    "e03_eval_b",
    "e04_train",
    "e04_eval_a",
    "e04_eval_b",
]


def _run_cli(args: list[str]) -> None:
    cmd = [sys.executable, "-u", "-m", "finreason_lab.cli", *args]
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _run_self(args: list[str]) -> None:
    cmd = [sys.executable, "-u", "scripts/run_stage2_3_colab.py", *args]
    print(f"\n>>> Running helper: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _already_done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("status") == "completed"
    except Exception:
        return False


def _eval_checkpoint_suite(
    run_dir: Path,
    cfg_path: str,
    ckpt_label: str,
    adapter_dir: Path,
    *,
    run_thinking_and_retention: bool,
    force: bool = False,
) -> None:
    eval_dir = run_dir / "evals" / ckpt_label
    eval_dir.mkdir(parents=True, exist_ok=True)
    merge_args = ["--merge-adapter"]

    finqa_out = eval_dir / "finqa_dev_200.json"
    if force or not _already_done(finqa_out):
        _run_cli(
            [
                "evaluate",
                "--config", cfg_path,
                "--manifest", "data/manifests/stage1/finqa_dev_quick_200.jsonl",
                "--output", str(finqa_out),
                "--split", "dev",
                "--adapter-dir", str(adapter_dir),
                "--max-new-tokens", "512",
                "--batch-size", "8",
                *merge_args,
            ]
        )

    gsm_out = eval_dir / "gsm8k_dev_150.json"
    if force or not _already_done(gsm_out):
        _run_cli(
            [
                "eval-gsm8k",
                "--config", cfg_path,
                "--manifest", "data/manifests/stage1/gsm8k_dev_quick_150.jsonl",
                "--output", str(gsm_out),
                "--split", "dev",
                "--adapter-dir", str(adapter_dir),
                "--max-new-tokens", "512",
                "--batch-size", "8",
                *merge_args,
            ]
        )

    if run_thinking_and_retention:
        finqa_th = eval_dir / "finqa_dev_50_thinking.json"
        if force or not _already_done(finqa_th):
            _run_cli(
                [
                    "evaluate",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/finqa_stage0_dev_50.jsonl",
                    "--output", str(finqa_th),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--enable-thinking",
                    "--max-new-tokens", "1024",
                    "--batch-size", "4",
                    *merge_args,
                ]
            )
        gsm_th = eval_dir / "gsm8k_dev_30_thinking.json"
        if force or not _already_done(gsm_th):
            _run_cli(
                [
                    "eval-gsm8k",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/gsm8k_stage0_dev_30.jsonl",
                    "--output", str(gsm_th),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--enable-thinking",
                    "--max-new-tokens", "1024",
                    "--batch-size", "4",
                    *merge_args,
                ]
            )
        fin_ret = eval_dir / "finesse_dev_30.json"
        if force or not _already_done(fin_ret):
            _run_cli(
                [
                    "eval-finesse",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/finesse_clean_dev_30.jsonl",
                    "--output", str(fin_ret),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--max-new-tokens", "128",
                    "--batch-size", "8",
                    *merge_args,
                ]
            )
        mmlu_ret = eval_dir / "mmlu_val_50.json"
        if force or not _already_done(mmlu_ret):
            _run_cli(
                [
                    "eval-mmlu",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/mmlu_nonfin_val_50.jsonl",
                    "--fewshot-dev-path", "data/manifests/stage0/mmlu_nonfin_fewshot_dev.json",
                    "--output", str(mmlu_ret),
                    "--split", "validation",
                    "--adapter-dir", str(adapter_dir),
                    *merge_args,
                ]
            )


def _helper_interpolate(cfg_path: Path, src_adapter: Path, gamma: float, out_dir: Path) -> None:
    """Construct W0 + gamma * DeltaW independently from `src_adapter` and record ||DeltaW(gamma)||_F."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name_or_path"],
        revision=cfg["model"]["revision"],
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    peft_m = PeftModel.from_pretrained(base, src_adapter)
    full_norm = compute_lora_delta_norm(peft_m)
    scaled_tensors = apply_lora_interpolation(peft_m, gamma=gamma)
    scaled_norm = compute_lora_delta_norm(peft_m)
    adapter_out = out_dir / "adapter"
    adapter_out.mkdir(parents=True, exist_ok=True)
    peft_m.save_pretrained(adapter_out)
    meta = {
        "gamma": float(gamma),
        "source_adapter_dir": str(src_adapter),
        "source_adapter_hash": sha256_file(src_adapter / "adapter_model.safetensors"),
        "full_lora_delta_norm": float(full_norm),
        "interpolated_lora_delta_norm": float(scaled_norm),
        "expected_linear_norm": float(abs(gamma) * full_norm),
        "scaled_tensors": int(scaled_tensors),
    }
    (out_dir / "interp_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


def _helper_eval_gsm8k_custom(
    cfg_path: Path,
    manifest: Path,
    output: Path,
    adapter_dir: Path | None,
    enable_thinking: bool,
    max_new_tokens: int,
    batch_size: int,
    system_prompt: str | None,
) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rep = evaluate_gsm8k_hf(
        model_name_or_path=cfg["model"]["name_or_path"],
        model_revision=cfg["model"]["revision"],
        manifest_path=manifest,
        output_path=output,
        split_name="dev",
        adapter_dir=adapter_dir,
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        merge_adapter=(adapter_dir is not None),
        system_prompt_override=system_prompt,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "strict_accuracy": rep["strict_accuracy"],
                "semantic_accuracy": rep["semantic_accuracy"],
                "truncation_rate": rep["truncation_rate"],
            },
            indent=2,
        ),
        flush=True,
    )


def _helper_e04_smoke(cfg_path: Path, output_path: Path) -> None:
    """Verify Task 4.1 KD invariants on GPU before launching full 250-step E04."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_name = cfg["model"]["name_or_path"]
    rev = cfg["model"]["revision"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "e04_smoke requires CUDA T4 GPU"

    tok = AutoTokenizer.from_pretrained(model_name, revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    records = load_jsonl(Path("data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl"))[:16]
    ex0 = build_non_thinking_example(
        tokenizer=tok,
        user_prompt=records[0]["prompt"],
        assistant_target=records[0]["target"],
        max_length=2048,
    )
    probe_ids = torch.tensor([ex0["input_ids"]], dtype=torch.long, device=device)
    probe_mask = torch.tensor([ex0["attention_mask"]], dtype=torch.long, device=device)
    probe_labels = torch.tensor([ex0["labels"]], dtype=torch.long, device=device)

    # 1. Standalone fresh base model logits (ground truth teacher reference)
    fresh_base = AutoModelForCausalLM.from_pretrained(model_name, revision=rev, dtype=torch.float16, low_cpu_mem_usage=True).to(device)
    fresh_base.eval()
    with torch.no_grad():
        ref_logits = fresh_base(input_ids=probe_ids, attention_mask=probe_mask).logits.detach().cpu()
    del fresh_base
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load PEFT model sharing same frozen base + verify disable_adapter parity & zero teacher grads
    base_m = AutoModelForCausalLM.from_pretrained(model_name, revision=rev, dtype=torch.float16, low_cpu_mem_usage=True)
    lcfg = cfg["lora"]
    peft_m = get_peft_model(
        base_m,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lcfg["r"]),
            lora_alpha=int(lcfg["alpha"]),
            lora_dropout=float(lcfg["dropout"]),
            target_modules=list(lcfg["target_modules"]),
            bias="none",
        ),
    ).to(device)

    t_logits_before = teacher_forward_logits(peft_m, probe_ids, probe_mask)
    parity_before_max_diff = float((t_logits_before.cpu() - ref_logits).abs().max().item())

    # Check frozen base params & single backward zero teacher grad
    base_requires_grad_any = any(
        p.requires_grad for n, p in peft_m.named_parameters() if "lora_" not in n
    )
    peft_m.train()
    peft_m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        t_out = teacher_forward_logits(peft_m, probe_ids, probe_mask)
        s_out = peft_m(input_ids=probe_ids, attention_mask=probe_mask).logits
        l_out = self_distillation_loss(
            s_out,
            t_out,
            probe_labels,
            kd_weight=float(cfg["distillation"]["kd_weight"]),
            temperature=float(cfg["distillation"]["temperature"]),
            chunk_size=int(cfg["distillation"]["chunk_size"]),
        )
    l_out.total_loss.backward()
    non_lora_grads = sum(
        1 for n, p in peft_m.named_parameters() if "lora_" not in n and p.grad is not None
    )
    lora_grads = sum(
        1 for n, p in peft_m.named_parameters() if "lora_" in n and p.grad is not None
    )
    # Verify ignored prompt mask (-100) count
    n_ignored = int((probe_labels == -100).sum().item())
    n_supervised = int((probe_labels != -100).sum().item())
    del t_logits_before, t_out, s_out, l_out
    del peft_m, base_m
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Real 2-step run_sft KD smoke test on 16 D2 samples (grad_accum=8, micro_batch=1 -> 2 optimizer steps)
    with tempfile.TemporaryDirectory() as tmpd:
        smoke_manifest = Path(tmpd) / "d2_smoke_16.jsonl"
        smoke_manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        smoke_out = Path(tmpd) / "e04_smoke_run"
        tc = TrainConfig.from_yaml(
            cfg_path,
            manifest_path=str(smoke_manifest),
            output_dir=str(smoke_out),
            use_kd=True,
            run_name="e04_smoke_16",
        )
        tc.save_checkpoint_epochs = [1.0]
        torch.cuda.reset_peak_memory_stats()
        meta = run_sft(tc, verify_reload=True)

        # Post-training disable_adapter parity against original ref_logits
        fresh2 = AutoModelForCausalLM.from_pretrained(model_name, revision=rev, dtype=torch.float16, low_cpu_mem_usage=True)
        reloaded = PeftModel.from_pretrained(fresh2, Path(meta["adapter_dir"])).to(device)
        t_logits_after = teacher_forward_logits(reloaded, probe_ids, probe_mask)
        parity_after_max_diff = float((t_logits_after.cpu() - ref_logits).abs().max().item())
        del reloaded, fresh2, t_logits_after
        gc.collect()
        torch.cuda.empty_cache()

    steps_done = int(meta["steps"])
    wall = float(meta["wall_time_sec"])
    est_250_sec = (wall / max(1, steps_done)) * 250.0
    report = {
        "status": "completed",
        "hardware": torch.cuda.get_device_name(0),
        "probe_ignored_mask_tokens": n_ignored,
        "probe_supervised_tokens": n_supervised,
        "base_requires_grad_any": base_requires_grad_any,
        "non_lora_grads_after_kd_backward": non_lora_grads,
        "lora_grads_after_kd_backward": lora_grads,
        "teacher_parity_before_max_diff": parity_before_max_diff,
        "teacher_parity_after_max_diff": parity_after_max_diff,
        "base_weights_frozen_verified": meta["base_weights_frozen_verified"],
        "lora_delta_norm_after": meta["lora_delta_norm_after"],
        "reload_max_logit_diff": meta["reload_max_logit_diff"],
        "final_loss": meta["final_loss"],
        "final_ce_loss": meta["final_ce_loss"],
        "final_kd_loss": meta["final_kd_loss"],
        "losses_finite": bool(
            math.isfinite(meta["final_loss"])
            and math.isfinite(meta["final_ce_loss"])
            and math.isfinite(meta["final_kd_loss"])
        ),
        "attempted_steps": meta["attempted_steps"],
        "completed_optimizer_steps": meta["completed_optimizer_steps"],
        "skipped_optimizer_steps": meta["skipped_optimizer_steps"],
        "peak_vram_mb": meta["peak_vram_mb"],
        "smoke_wall_time_sec": wall,
        "tokens_per_sec": meta["tokens_per_sec"],
        "projected_250step_wall_min": est_250_sec / 60.0,
        "kd_config": {
            "kd_weight": float(cfg["distillation"]["kd_weight"]),
            "temperature": float(cfg["distillation"]["temperature"]),
            "chunk_size": int(cfg["distillation"]["chunk_size"]),
        },
        "all_invariants_passed": bool(
            (not base_requires_grad_any)
            and non_lora_grads == 0
            and lora_grads > 0
            and parity_before_max_diff == 0.0
            and parity_after_max_diff == 0.0
            and meta["base_weights_frozen_verified"]
            and meta["lora_delta_norm_after"] > 0.0
            and meta["reload_max_logit_diff"] == 0.0
            and math.isfinite(meta["final_ce_loss"])
            and math.isfinite(meta["final_kd_loss"])
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["all_invariants_passed"]:
        raise RuntimeError("e04_smoke failed one or more Task 4.1 invariants!")


def _run_e05_interp(force: bool) -> None:
    cfg_path = Path("configs/stage1_e02_d2.yaml")
    src_adapter = Path("experiments/stage1_e02_d2_seed42/checkpoint_step_250")
    out_root = Path("experiments/stage2_e05_interp_e02_ep2")
    out_root.mkdir(parents=True, exist_ok=True)

    gammas = [("0p25", 0.25), ("0p50", 0.50), ("0p75", 0.75)]
    for tag, gamma in gammas:
        g_dir = out_root / f"gamma_{tag}"
        adapter_dir = g_dir / "adapter"
        meta_file = g_dir / "interp_meta.json"
        if force or not (adapter_dir.exists() and meta_file.exists()):
            _run_self(
                [
                    "--helper", "interpolate",
                    "--helper-cfg", str(cfg_path),
                    "--helper-adapter", str(src_adapter),
                    "--helper-gamma", str(gamma),
                    "--helper-output", str(g_dir),
                ]
            )
        eval_dir = g_dir / "evals"
        eval_dir.mkdir(parents=True, exist_ok=True)
        finqa_out = eval_dir / "finqa_dev_200.json"
        if force or not _already_done(finqa_out):
            _run_cli(
                [
                    "evaluate",
                    "--config", str(cfg_path),
                    "--manifest", "data/manifests/stage1/finqa_dev_quick_200.jsonl",
                    "--output", str(finqa_out),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--max-new-tokens", "512",
                    "--batch-size", "8",
                    "--merge-adapter",
                ]
            )
        gsm_out = eval_dir / "gsm8k_dev_150.json"
        if force or not _already_done(gsm_out):
            _run_cli(
                [
                    "eval-gsm8k",
                    "--config", str(cfg_path),
                    "--manifest", "data/manifests/stage1/gsm8k_dev_quick_150.jsonl",
                    "--output", str(gsm_out),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--max-new-tokens", "512",
                    "--batch-size", "8",
                    "--merge-adapter",
                ]
            )

    # Assemble full 5-point gamma grid {0.0, 0.25, 0.50, 0.75, 1.0} reusing Stage 1 E00 and E02 ep2.0
    e00_fin = json.loads(Path("reports/stage1/e00/finqa_dev_200_zeroshot.json").read_text(encoding="utf-8"))
    e00_gsm = json.loads(Path("reports/stage1/e00/gsm8k_dev_150.json").read_text(encoding="utf-8"))
    e02_fin = json.loads(Path("experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json").read_text(encoding="utf-8"))
    e02_gsm = json.loads(Path("experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json").read_text(encoding="utf-8"))
    e02_meta = json.loads(Path("experiments/stage1_e02_d2_seed42/run_metadata.json").read_text(encoding="utf-8"))

    base_fin_sem = [bool(r["semantic_correct"]) for r in e00_fin["results"]]
    base_gsm_sem = [bool(r["semantic_correct"]) for r in e00_gsm["results"]]

    def _entry(gamma: float, tag: str, fin_rep: dict[str, Any], gsm_rep: dict[str, Any], norm: float, reused: bool) -> dict[str, Any]:
        f_sem = [bool(r["semantic_correct"]) for r in fin_rep["results"]]
        g_sem = [bool(r["semantic_correct"]) for r in gsm_rep["results"]]
        lr_fin = compute_learning_retention(base_fin_sem, f_sem).to_dict()
        lr_gsm = compute_learning_retention(base_gsm_sem, g_sem).to_dict()
        return {
            "gamma": gamma,
            "tag": tag,
            "reused_stage1": reused,
            "lora_delta_norm": norm,
            "finqa_strict_acc": fin_rep["strict_accuracy"],
            "finqa_semantic_acc": fin_rep["semantic_accuracy"],
            "finqa_format_compliance": fin_rep["format_compliance_rate"],
            "finqa_truncation_rate": fin_rep["truncation_rate"],
            "finqa_acc": fin_rep["semantic_accuracy"],  # primary score for select_best_gamma
            "finqa_lr_vs_e00": lr_fin,
            "gsm8k_strict_acc": gsm_rep["strict_accuracy"],
            "gsm8k_semantic_acc": gsm_rep["semantic_accuracy"],
            "gsm8k_format_compliance": gsm_rep["format_compliance_rate"],
            "gsm8k_truncation_rate": gsm_rep["truncation_rate"],
            "gsm8k_acc": gsm_rep["semantic_accuracy"],
            "gsm8k_retention_R": lr_gsm["retention_rate_R"],
            "gsm8k_degradation_F": lr_gsm["degradation_rate_F"],
            "gsm8k_lr_vs_e00": lr_gsm,
            "finqa_gen_sec": fin_rep.get("gen_time_sec", 0.0),
            "gsm8k_gen_sec": gsm_rep.get("gen_time_sec", 0.0),
        }

    grid: list[dict[str, Any]] = [
        _entry(0.0, "gamma_0p00_e00", e00_fin, e00_gsm, 0.0, True),
    ]
    for tag, gamma in gammas:
        g_dir = out_root / f"gamma_{tag}"
        im = json.loads((g_dir / "interp_meta.json").read_text(encoding="utf-8"))
        f_rep = json.loads((g_dir / "evals" / "finqa_dev_200.json").read_text(encoding="utf-8"))
        g_rep = json.loads((g_dir / "evals" / "gsm8k_dev_150.json").read_text(encoding="utf-8"))
        grid.append(_entry(gamma, f"gamma_{tag}", f_rep, g_rep, float(im["interpolated_lora_delta_norm"]), False))
    grid.append(
        _entry(1.0, "gamma_1p00_e02_ep2", e02_fin, e02_gsm, float(e02_meta["lora_delta_norm_after"]), True)
    )

    sel = select_best_gamma(grid, non_inferiority_tol=0.02)
    e02_fin_acc = grid[-1]["finqa_acc"]
    e00_gsm_acc = grid[0]["gsm8k_acc"]
    passes_both_tol = [
        c for c in grid if c["finqa_acc"] >= e02_fin_acc - 0.02 and (c["gsm8k_retention_R"] or 0.0) >= 0.98
    ]
    summary = {
        "status": "completed",
        "source_adapter": str(src_adapter),
        "primary_metric": "semantic_accuracy",
        "grid_results": grid,
        "selection": sel,
        "passes_both_finqa_noninf_and_gsm8k_retention_ge_98pct": [c["gamma"] for c in passes_both_tol],
        "any_non_fallback_retention_compliant": bool(passes_both_tol),
        "e02_finqa_acc": e02_fin_acc,
        "e00_gsm8k_acc": e00_gsm_acc,
    }
    (out_root / "e05_grid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[e05_interp] Selected gamma={sel['selected_gamma']} ({sel['selection_rationale']})", flush=True)


def _run_diag_thinking(force: bool) -> None:
    cfg_path = Path("configs/stage1_e02_d2.yaml")
    manifest = Path("data/manifests/stage0/gsm8k_stage0_dev_30.jsonl")
    out_dir = Path("reports/stage2_3/task1_4_mechanism")
    out_dir.mkdir(parents=True, exist_ok=True)
    e02_adapter = Path("experiments/stage1_e02_d2_seed42/checkpoint_step_250")

    neutral_sys = (
        "You are a helpful math problem solver. Solve the word problem carefully and put the final numerical answer inside <answer>...</answer>."
    )
    cot_sys = (
        "You are a careful math tutor. Solve the problem step by step in plain English, showing each calculation clearly, then write the final numeric answer inside <answer>...</answer>."
    )

    jobs = [
        ("e00_neutral_nt_512", None, False, 512, 8, neutral_sys),
        ("e02_neutral_nt_512", e02_adapter, False, 512, 8, neutral_sys),
        ("e00_cot_nt_512", None, False, 512, 8, cot_sys),
        ("e02_cot_nt_512", e02_adapter, False, 512, 8, cot_sys),
        ("e00_think_512", None, True, 512, 8, None),
        ("e02_think_512", e02_adapter, True, 512, 8, None),
        ("e00_think_2048", None, True, 2048, 4, None),
        ("e02_think_2048", e02_adapter, True, 2048, 4, None),
    ]

    for tag, ad, th, max_tok, bs, sys_p in jobs:
        out_p = out_dir / f"{tag}.json"
        if not force and _already_done(out_p):
            continue
        cmd_args = [
            "--helper", "eval-gsm8k-custom",
            "--helper-cfg", str(cfg_path),
            "--helper-manifest", str(manifest),
            "--helper-output", str(out_p),
            "--helper-max-tok", str(max_tok),
            "--helper-batch-size", str(bs),
        ]
        if ad is not None:
            cmd_args.extend(["--helper-adapter", str(ad)])
        if th:
            cmd_args.append("--helper-thinking")
        if sys_p is not None:
            cmd_args.extend(["--helper-sys-prompt", sys_p])
        _run_self(cmd_args)

    # Load 30 target IDs & collate all 12 conditions (8 new + 4 Stage 1 slices)
    ids_30 = [r["id"] for r in load_jsonl(manifest)]
    id_set = set(ids_30)

    def _summarize_rows(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        matched = [r for r in rows if r["id"] in id_set]
        n = len(matched)
        n_strict = sum(1 for r in matched if r.get("strict_correct", r.get("correct", False)))
        n_sem = sum(1 for r in matched if r.get("semantic_correct", r.get("correct", False)))
        n_fmt = sum(1 for r in matched if r.get("format_compliant", False))
        n_trunc = sum(1 for r in matched if r.get("truncated", False))
        bounds = [inspect_thinking_boundaries(r["raw_output"], bool(r.get("truncated", False))) for r in matched]
        avg_gen_tok = sum(float(r.get("gen_tokens", 0)) for r in matched) / max(1, n)
        return {
            "label": label,
            "n_items": n,
            "strict_acc": n_strict / max(1, n),
            "semantic_acc": n_sem / max(1, n),
            "n_strict_correct": n_strict,
            "n_semantic_correct": n_sem,
            "format_compliance_rate": n_fmt / max(1, n),
            "truncation_rate": n_trunc / max(1, n),
            "avg_gen_tokens": avg_gen_tok,
            "has_think_open_count": sum(1 for b in bounds if b["has_think_open"]),
            "has_think_close_count": sum(1 for b in bounds if b["has_think_close"]),
            "truncated_inside_think_count": sum(1 for b in bounds if b["truncated_inside_think"]),
            "answer_after_think_count": sum(1 for b in bounds if b["answer_after_think"]),
            "answer_only_inside_think_count": sum(1 for b in bounds if b["answer_only_inside_think"]),
        }

    cells: dict[str, Any] = {}
    # Stage 1 slices
    s1_map = {
        "e00_orig_nt_512": Path("reports/stage1/e00/gsm8k_dev_150.json"),
        "e02_orig_nt_512": Path("experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        "e00_think_1024": Path("reports/stage1/e00/gsm8k_dev_30_thinking.json"),
        "e02_think_1024": Path("experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json"),
    }
    for k, p in s1_map.items():
        if p.exists():
            cells[k] = _summarize_rows(k, json.loads(p.read_text(encoding="utf-8"))["results"])
    for tag, *_ in jobs:
        rows = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))["results"]
        cells[tag] = _summarize_rows(tag, rows)

    summary = {"status": "completed", "n_matched_items": len(ids_30), "conditions": cells}
    (out_dir / "mechanism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[diag_thinking] Saved mechanism_summary.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2–3 Colab Runner")
    parser.add_argument("--phase", choices=PHASES, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--helper", choices=["interpolate", "eval-gsm8k-custom", "e04-smoke"], default=None)
    parser.add_argument("--helper-cfg", type=Path, default=None)
    parser.add_argument("--helper-adapter", type=Path, default=None)
    parser.add_argument("--helper-gamma", type=float, default=None)
    parser.add_argument("--helper-manifest", type=Path, default=None)
    parser.add_argument("--helper-output", type=Path, default=None)
    parser.add_argument("--helper-thinking", action="store_true")
    parser.add_argument("--helper-max-tok", type=int, default=512)
    parser.add_argument("--helper-batch-size", type=int, default=8)
    parser.add_argument("--helper-sys-prompt", type=str, default=None)
    args = parser.parse_args()

    if args.helper == "interpolate":
        assert args.helper_cfg and args.helper_adapter and args.helper_gamma is not None and args.helper_output
        _helper_interpolate(args.helper_cfg, args.helper_adapter, args.helper_gamma, args.helper_output)
        return
    if args.helper == "eval-gsm8k-custom":
        assert args.helper_cfg and args.helper_manifest and args.helper_output
        _helper_eval_gsm8k_custom(
            args.helper_cfg,
            args.helper_manifest,
            args.helper_output,
            args.helper_adapter,
            args.helper_thinking,
            args.helper_max_tok,
            args.helper_batch_size,
            args.helper_sys_prompt,
        )
        return
    if args.helper == "e04-smoke":
        assert args.helper_cfg and args.helper_output
        _helper_e04_smoke(args.helper_cfg, args.helper_output)
        return

    assert args.phase is not None, "Must provide --phase or --helper"
    print(f"=== Stage 2–3 Runner phase={args.phase} cuda={torch.cuda.is_available()} ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    if args.phase == "e05_interp":
        _run_e05_interp(force=args.force)
    elif args.phase == "diag_thinking":
        _run_diag_thinking(force=args.force)
    elif args.phase == "e04_smoke":
        _run_self(
            [
                "--helper", "e04-smoke",
                "--helper-cfg", "configs/stage3_e04_kd.yaml",
                "--helper-output", "reports/stage2_3/e04_smoke_report.json",
            ]
        )
    elif args.phase == "e03_train":
        run_dir = Path("experiments/stage2_e03_d2_lowlr_seed42")
        cfg = "configs/stage2_e03_lowlr.yaml"
        if args.force or not (run_dir / "run_metadata.json").exists():
            _run_cli(
                [
                    "train-sft",
                    "--config", cfg,
                    "--manifest", "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl",
                    "--output-dir", str(run_dir),
                ]
            )
        _eval_checkpoint_suite(run_dir, cfg, "ep0p5_step62", run_dir / "checkpoint_step_62", run_thinking_and_retention=False, force=args.force)
    elif args.phase == "e03_eval_a":
        run_dir = Path("experiments/stage2_e03_d2_lowlr_seed42")
        cfg = "configs/stage2_e03_lowlr.yaml"
        ck125 = run_dir / "checkpoint_step_125"
        ck188 = run_dir / "checkpoint_step_188"
        if not ((ck125 / "adapter_model.safetensors").exists() and (ck188 / "adapter_model.safetensors").exists()):
            print("[e03_eval_a] Intermediate checkpoints not bundled locally; regenerating exact seed=42 E03 run on GPU...", flush=True)
            replay_dir = Path("/tmp/e03_replay")
            _run_cli(
                [
                    "train-sft",
                    "--config", cfg,
                    "--manifest", "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl",
                    "--output-dir", str(replay_dir),
                ]
            )
            ck125 = replay_dir / "checkpoint_step_125"
            ck188 = replay_dir / "checkpoint_step_188"
        _eval_checkpoint_suite(run_dir, cfg, "ep1p0_step125", ck125, run_thinking_and_retention=False, force=args.force)
        _eval_checkpoint_suite(run_dir, cfg, "ep1p5_step188", ck188, run_thinking_and_retention=False, force=args.force)
    elif args.phase == "e03_eval_b":
        run_dir = Path("experiments/stage2_e03_d2_lowlr_seed42")
        cfg = "configs/stage2_e03_lowlr.yaml"
        _eval_checkpoint_suite(run_dir, cfg, "ep2p0_step250", run_dir / "checkpoint_step_250", run_thinking_and_retention=True, force=args.force)
    elif args.phase == "e04_train":
        run_dir = Path("experiments/stage3_e04_kd_d2_seed42")
        cfg = "configs/stage3_e04_kd.yaml"
        if args.force or not (run_dir / "run_metadata.json").exists():
            _run_cli(
                [
                    "train-kd",
                    "--config", cfg,
                    "--manifest", "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl",
                    "--output-dir", str(run_dir),
                ]
            )
    elif args.phase == "e04_eval_a":
        run_dir = Path("experiments/stage3_e04_kd_d2_seed42")
        cfg = "configs/stage3_e04_kd.yaml"
        ck62 = run_dir / "checkpoint_step_62"
        ck125 = run_dir / "checkpoint_step_125"
        ck188 = run_dir / "checkpoint_step_188"
        if not (
            (ck62 / "adapter_model.safetensors").exists()
            and (ck125 / "adapter_model.safetensors").exists()
            and (ck188 / "adapter_model.safetensors").exists()
        ):
            print("[e04_eval_a] Missing intermediate KD checkpoints locally; regenerating exact seed=42 E04 run on GPU...", flush=True)
            replay_dir = Path("/tmp/e04_replay")
            _run_cli(
                [
                    "train-kd",
                    "--config", cfg,
                    "--manifest", "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl",
                    "--output-dir", str(replay_dir),
                ]
            )
            if not (ck62 / "adapter_model.safetensors").exists():
                ck62 = replay_dir / "checkpoint_step_62"
            if not (ck125 / "adapter_model.safetensors").exists():
                ck125 = replay_dir / "checkpoint_step_125"
            if not (ck188 / "adapter_model.safetensors").exists():
                ck188 = replay_dir / "checkpoint_step_188"
        _eval_checkpoint_suite(run_dir, cfg, "ep0p5_step62", ck62, run_thinking_and_retention=False, force=args.force)
        _eval_checkpoint_suite(run_dir, cfg, "ep1p0_step125", ck125, run_thinking_and_retention=False, force=args.force)
        _eval_checkpoint_suite(run_dir, cfg, "ep1p5_step188", ck188, run_thinking_and_retention=False, force=args.force)
    elif args.phase == "e04_eval_b":
        run_dir = Path("experiments/stage3_e04_kd_d2_seed42")
        cfg = "configs/stage3_e04_kd.yaml"
        _eval_checkpoint_suite(run_dir, cfg, "ep2p0_step250", run_dir / "checkpoint_step_250", run_thinking_and_retention=True, force=args.force)

    print(f"\n=== Stage 2–3 phase={args.phase} completed cleanly! ===", flush=True)


if __name__ == "__main__":
    main()
