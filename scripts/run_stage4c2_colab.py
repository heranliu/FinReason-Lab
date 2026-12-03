"""Non-interactive, subprocess-isolated Stage 4C.2 Colab T4 runner (E04s, E04m, conditional E04r).

Phases:
  - e04s_smoke:  GPU invariants test (parity, zero-base/gate-grad, chunk128 vs 1024, finite loss)
  - e04s_train:  2-epoch E04s training + 1,000-item token-role weight distribution audit
  - e04s_eval:   E04s ep2.0 eval (FinQA-200, GSM8K-150, Thinking 50/30, Stage 4B P1/P2 50)
  - e04m_train:  2-epoch E04m training (sample-mean effective lambda matched to E04s)
  - e04m_eval:   E04m ep2.0 eval (FinQA-200, GSM8K-150, Thinking 50/30, Stage 4B P1/P2 50)
  - e04r_train:  Conditional 2-epoch E04r within-sample permuted control training
  - e04r_eval:   Conditional E04r ep2.0 eval
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

if Path("/content/FinReason-Lab").exists():
    os.chdir("/content/FinReason-Lab")
    for _p in ("/content/FinReason-Lab/src", "/content/FinReason-Lab"):
        if _p not in sys.path:
            sys.path.insert(0, _p)

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from finreason_lab.data import build_non_thinking_example, load_jsonl, sha256_file
from finreason_lab.distill import compute_lora_delta_norm, teacher_forward_logits
from finreason_lab.evaluate import evaluate_finqa_hf
from finreason_lab.losses import (
    compute_conflict_aware_kd_weights,
    compute_teacher_surprise_per_token,
    conflict_aware_self_distillation_loss,
)
from finreason_lab.sft import collate_sft_batch
from scripts.run_stage4_colab import PROMPT_P1_NL, PROMPT_P2_DSL, _classify_target_tokens

PHASES = [
    "e04s_smoke",
    "e04s_train",
    "e04s_eval",
    "e04m_train",
    "e04m_eval",
    "e04r_train",
    "e04r_eval",
]

TRAIN_D2_MANIFEST = Path("data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl")
COND_50_MANIFEST = Path("data/manifests/stage4/finqa_stage4b_cond_50.jsonl")
GSM_30_MANIFEST = Path("data/manifests/stage0/gsm8k_stage0_dev_30.jsonl")

E04S_CFG = "configs/stage4c2_e04s.yaml"
E04S_DIR = Path("experiments/stage4c2_e04s_d2_seed42")
E04M_CFG = "configs/stage4c2_e04m.yaml"
E04M_DIR = Path("experiments/stage4c2_e04m_d2_seed42")
E04R_CFG = "configs/stage4c2_e04r.yaml"
E04R_DIR = Path("experiments/stage4c2_e04r_d2_seed42")


def _run_cli(args: list[str]) -> None:
    cmd = [sys.executable, "-u", "-m", "finreason_lab.cli", *args]
    print(f"\n>>> Running CLI: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _run_self(args: list[str]) -> None:
    cmd = [sys.executable, "-u", "scripts/run_stage4c2_colab.py", *args]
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
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def _helper_e04s_smoke(cfg_path: Path, out_path: Path) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_id = cfg["model"]["name_or_path"]
    rev = cfg["model"]["revision"]
    d_cfg = cfg["distillation"]
    l_cfg = cfg["lora"]
    threshold = float(d_cfg["surprise_threshold"])
    hi_w = float(d_cfg["high_conflict_weight"])
    lo_w = float(d_cfg["low_conflict_weight"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = load_jsonl(TRAIN_D2_MANIFEST)[:8]
    examples = [build_non_thinking_example(tokenizer, r["prompt"], r["target"], max_length=2048) for r in rows]

    standalone = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dtype, low_cpu_mem_usage=True).to(device)
    standalone.eval()
    probe = collate_sft_batch(examples[:1], tokenizer.pad_token_id)
    p_ids = probe["input_ids"][:, :64].to(device)
    p_mask = probe["attention_mask"][:, :64].to(device)
    with torch.no_grad():
        standalone_logits = standalone(input_ids=p_ids, attention_mask=p_mask, use_cache=False).logits.detach().cpu()

    if device.type == "cuda":
        standalone.gradient_checkpointing_enable()
        standalone.enable_input_require_grads()
        standalone.config.use_cache = False
        torch.cuda.reset_peak_memory_stats(device)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["alpha"]),
        lora_dropout=float(l_cfg["dropout"]),
        target_modules=list(l_cfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(standalone, lora_cfg)
    if device.type == "cuda" and dtype == torch.float16:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    t_before = teacher_forward_logits(model, p_ids, p_mask).detach().cpu()
    diff_before = float((standalone_logits.float() - t_before.float()).abs().max().item())

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)

    batch = collate_sft_batch(examples[:1], tokenizer.pad_token_id)
    ids = batch["input_ids"].to(device)
    attn = batch["attention_mask"].to(device)
    lbls = batch["labels"].to(device)

    with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        t_logits = teacher_forward_logits(model, ids, attn)
        s_logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        out_128 = conflict_aware_self_distillation_loss(
            s_logits, t_logits, lbls, threshold=threshold, high_conflict_weight=hi_w, low_conflict_weight=lo_w, chunk_size=128
        )
        out_1024 = conflict_aware_self_distillation_loss(
            s_logits.detach(), t_logits, lbls, threshold=threshold, high_conflict_weight=hi_w, low_conflict_weight=lo_w, chunk_size=1024
        )
        c_vec, _ = compute_teacher_surprise_per_token(t_logits, lbls, chunk_size=128)
        w_vec = compute_conflict_aware_kd_weights(c_vec, threshold=threshold, high_conflict_weight=hi_w, low_conflict_weight=lo_w)

    chunk_parity_diff = abs(float(out_128.total_loss.detach().item()) - float(out_1024.total_loss.detach().item()))
    out_128.total_loss.backward()

    non_lora_grads = sum(
        1 for n, p in model.named_parameters() if ("lora_" not in n) and (p.grad is not None) and (p.grad.abs().max().item() > 0)
    )
    lora_grads = sum(1 for n, p in model.named_parameters() if ("lora_" in n) and (p.grad is not None))
    opt.step()
    opt.zero_grad(set_to_none=True)

    t_after = teacher_forward_logits(model, p_ids, p_mask).detach().cpu()
    diff_after = float((standalone_logits.float() - t_after.float()).abs().max().item())
    delta_norm = compute_lora_delta_norm(model)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0

    all_ok = bool(
        diff_before == 0.0
        and diff_after == 0.0
        and non_lora_grads == 0
        and lora_grads > 0
        and delta_norm > 0.0
        and not c_vec.requires_grad
        and not w_vec.requires_grad
        and chunk_parity_diff < 1e-4
        and math.isfinite(float(out_128.total_loss.item()))
    )

    rep = {
        "status": "completed",
        "all_invariants_passed": all_ok,
        "standalone_vs_disable_adapter_max_diff_before": diff_before,
        "standalone_vs_disable_adapter_max_diff_after": diff_after,
        "non_lora_grads_count": non_lora_grads,
        "lora_grads_count": lora_grads,
        "teacher_surprise_requires_grad": bool(c_vec.requires_grad),
        "lambda_t_requires_grad": bool(w_vec.requires_grad),
        "chunk128_vs_chunk1024_loss_diff": chunk_parity_diff,
        "sample_total_loss": float(out_128.total_loss.item()),
        "sample_ce_loss": float(out_128.ce_loss.item()),
        "sample_kd_loss": float(out_128.kd_loss.item()),
        "sample_effective_kd_weight": out_128.effective_kd_weight,
        "sample_high_conflict_tokens": out_128.high_conflict_tokens,
        "sample_num_valid_tokens": out_128.num_valid_tokens,
        "lora_delta_norm_after_1step": delta_norm,
        "peak_vram_mb": round(peak_vram, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[e04s_smoke] Invariants passed={all_ok}: {json.dumps(rep)}", flush=True)
    if not all_ok:
        raise RuntimeError(f"E04s smoke invariant failed: {rep}")

    del model, standalone, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _helper_weight_dist(cfg_path: Path, out_path: Path) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_id = cfg["model"]["name_or_path"]
    rev = cfg["model"]["revision"]
    d_cfg = cfg["distillation"]
    threshold = float(d_cfg["surprise_threshold"])
    hi_w = float(d_cfg["high_conflict_weight"])
    lo_w = float(d_cfg["low_conflict_weight"])

    rows = load_jsonl(TRAIN_D2_MANIFEST)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dtype, low_cpu_mem_usage=True).to(device)
    base.eval()

    examples = []
    ex_roles = []
    for rec in rows:
        ex = build_non_thinking_example(tokenizer, rec["prompt"], rec["target"], max_length=2048)
        target_ids = [tid for tid, lbl in zip(ex["input_ids"], ex["labels"]) if lbl != -100]
        examples.append({"id": rec["id"], **ex})
        ex_roles.append(_classify_target_tokens(tokenizer, target_ids))

    role_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "high_conflict_count": 0, "sum_lambda": 0.0, "sum_c_t": 0.0})
    total_toks = 0
    total_hi = 0
    sum_tok_lam = 0.0
    sum_sample_lam = 0.0
    sum_sample_hi_frac = 0.0

    batch_size = 4
    for bi in range(0, len(examples), batch_size):
        b_slice = examples[bi : bi + batch_size]
        r_slice = ex_roles[bi : bi + batch_size]
        batch = collate_sft_batch(b_slice, tokenizer.pad_token_id)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.no_grad():
            t_logits = base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            shift_lbl = labels[:, 1:]
            for j, tok_roles in enumerate(r_slice):
                c_j, n_j = compute_teacher_surprise_per_token(t_logits[j : j + 1], labels[j : j + 1], chunk_size=128)
                assert n_j == len(tok_roles), f"Mismatch on {b_slice[j]['id']}: {n_j} vs {len(tok_roles)}"
                lam_j = compute_conflict_aware_kd_weights(c_j, threshold=threshold, high_conflict_weight=hi_w, low_conflict_weight=lo_w)
                c_list = c_j.cpu().tolist()
                l_list = lam_j.cpu().tolist()
                hi_j = sum(1 for cv in c_list if cv > threshold)
                total_toks += n_j
                total_hi += hi_j
                sum_tok_lam += sum(l_list)
                sum_sample_lam += sum(l_list) / n_j
                sum_sample_hi_frac += hi_j / n_j
                for (_, role), cv, lv in zip(tok_roles, c_list, l_list):
                    rs = role_stats[role]
                    rs["count"] += 1
                    rs["high_conflict_count"] += 1 if cv > threshold else 0
                    rs["sum_lambda"] += lv
                    rs["sum_c_t"] += cv

    by_role = {}
    for role in ["dsl_operator", "structure_marker", "step_result", "operand_or_ref", "final_answer", "other"]:
        rs = role_stats[role]
        cnt = int(rs["count"])
        by_role[role] = {
            "count": cnt,
            "share": round(cnt / total_toks, 5) if total_toks else 0.0,
            "high_conflict_count": int(rs["high_conflict_count"]),
            "high_conflict_share": round(rs["high_conflict_count"] / cnt, 5) if cnt else 0.0,
            "mean_lambda_t": round(rs["sum_lambda"] / cnt, 5) if cnt else 0.0,
            "mean_teacher_surprise_c_t": round(rs["sum_c_t"] / cnt, 5) if cnt else 0.0,
        }

    out = {
        "status": "completed",
        "manifest": str(TRAIN_D2_MANIFEST),
        "manifest_sha256": sha256_file(TRAIN_D2_MANIFEST),
        "threshold": threshold,
        "high_conflict_weight": hi_w,
        "low_conflict_weight": lo_w,
        "n_examples": len(examples),
        "total_supervised_tokens": total_toks,
        "global_token_high_conflict_fraction": round(total_hi / total_toks, 6),
        "sample_mean_high_conflict_fraction": round(sum_sample_hi_frac / len(examples), 6),
        "effective_kd_weight_global_token": round(sum_tok_lam / total_toks, 6),
        "effective_kd_weight_sample_mean": round(sum_sample_lam / len(examples), 6),
        "by_token_role": by_role,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[weight_dist] sample_mean_lambda={out['effective_kd_weight_sample_mean']}, "
        f"global_tok_lambda={out['effective_kd_weight_global_token']}",
        flush=True,
    )


def _helper_eval_cond(cfg_path: Path, manifest_path: Path, out_path: Path, adapter_dir: Path, sys_prompt: str) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    m = cfg["model"]
    evaluate_finqa_hf(
        model_name_or_path=m["name_or_path"],
        model_revision=m["revision"],
        manifest_path=manifest_path,
        output_path=out_path,
        split_name="dev",
        adapter_dir=adapter_dir,
        merge_adapter=True,
        enable_thinking=False,
        max_new_tokens=512,
        do_sample=False,
        batch_size=8,
        system_prompt_override=sys_prompt,
    )


def _eval_s4c2_suite(
    run_dir: Path,
    cfg_path: str,
    force: bool = False,
    subset: str = "all",
) -> None:
    adapter_dir = run_dir / "checkpoint_step_250"
    eval_dir = run_dir / "evals" / "ep2p0_step250"
    eval_dir.mkdir(parents=True, exist_ok=True)

    core_jobs = [
        ("finqa_dev_200.json", "evaluate", "data/manifests/stage1/finqa_dev_quick_200.jsonl", [], "512", "8"),
        ("gsm8k_dev_150.json", "eval-gsm8k", "data/manifests/stage1/gsm8k_dev_quick_150.jsonl", [], "512", "8"),
    ]
    think_jobs = [
        ("finqa_dev_50_thinking.json", "evaluate", "data/manifests/stage0/finqa_stage0_dev_50.jsonl", ["--enable-thinking"], "1024", "4"),
        ("gsm8k_dev_30_thinking.json", "eval-gsm8k", str(GSM_30_MANIFEST), ["--enable-thinking"], "1024", "4"),
    ]
    jobs = core_jobs if subset == "core" else (think_jobs if subset == "think_cond" else (core_jobs + think_jobs))
    for fname, subcmd, manifest, extra_flags, max_tok, bsz in jobs:
        out_p = eval_dir / fname
        if force or not _already_done(out_p):
            _run_cli(
                [
                    subcmd,
                    "--config", cfg_path,
                    "--manifest", manifest,
                    "--output", str(out_p),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--merge-adapter",
                    "--max-new-tokens", max_tok,
                    "--batch-size", bsz,
                    *extra_flags,
                ]
            )

    if subset in ("all", "think_cond"):
        for p_tag, p_text in [("cond50_P1_nl_math.json", PROMPT_P1_NL), ("cond50_P2_dsl_spec.json", PROMPT_P2_DSL)]:
            out_p = eval_dir / p_tag
            if force or not _already_done(out_p):
                _run_self(
                    [
                        "--helper", "eval-finqa-cond",
                        "--helper-cfg", cfg_path,
                        "--helper-manifest", str(COND_50_MANIFEST),
                        "--helper-output", str(out_p),
                        "--helper-adapter", str(adapter_dir),
                        "--helper-sys-prompt", p_text,
                    ]
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4C.2 Colab T4 Runner")
    parser.add_argument("--phase", choices=PHASES, default=None)
    parser.add_argument("--eval-subset", choices=["all", "core", "think_cond"], default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--helper", choices=["e04s-smoke", "weight-dist", "eval-finqa-cond"], default=None)
    parser.add_argument("--helper-cfg", type=Path, default=None)
    parser.add_argument("--helper-manifest", type=Path, default=None)
    parser.add_argument("--helper-output", type=Path, default=None)
    parser.add_argument("--helper-adapter", type=Path, default=None)
    parser.add_argument("--helper-sys-prompt", type=str, default=None)
    args = parser.parse_args()

    if args.helper == "e04s-smoke":
        assert args.helper_cfg and args.helper_output
        _helper_e04s_smoke(args.helper_cfg, args.helper_output)
        return
    if args.helper == "weight-dist":
        assert args.helper_cfg and args.helper_output
        _helper_weight_dist(args.helper_cfg, args.helper_output)
        return
    if args.helper == "eval-finqa-cond":
        assert args.helper_cfg and args.helper_manifest and args.helper_output and args.helper_adapter and args.helper_sys_prompt is not None
        _helper_eval_cond(args.helper_cfg, args.helper_manifest, args.helper_output, args.helper_adapter, args.helper_sys_prompt)
        return

    assert args.phase is not None
    print(f"=== Stage 4C.2 Runner phase={args.phase} cuda={torch.cuda.is_available()} ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    if args.phase == "e04s_smoke":
        _run_self(["--helper", "e04s-smoke", "--helper-cfg", E04S_CFG, "--helper-output", "reports/stage4c2/e04s_smoke_report.json"])
    elif args.phase == "e04s_train":
        if args.force or not (E04S_DIR / "run_metadata.json").exists():
            _run_cli(["train-kd", "--config", E04S_CFG, "--manifest", str(TRAIN_D2_MANIFEST), "--output-dir", str(E04S_DIR)])
        dist_out = Path("reports/stage4c2/e04s_weight_distribution.json")
        if args.force or not _already_done(dist_out):
            _run_self(["--helper", "weight-dist", "--helper-cfg", E04S_CFG, "--helper-output", str(dist_out)])
    elif args.phase == "e04s_eval":
        _eval_s4c2_suite(E04S_DIR, E04S_CFG, force=args.force, subset=args.eval_subset)
    elif args.phase == "e04m_train":
        if args.force or not (E04M_DIR / "run_metadata.json").exists():
            _run_cli(["train-kd", "--config", E04M_CFG, "--manifest", str(TRAIN_D2_MANIFEST), "--output-dir", str(E04M_DIR)])
    elif args.phase == "e04m_eval":
        _eval_s4c2_suite(E04M_DIR, E04M_CFG, force=args.force, subset=args.eval_subset)
    elif args.phase == "e04r_train":
        if args.force or not (E04R_DIR / "run_metadata.json").exists():
            _run_cli(["train-kd", "--config", E04R_CFG, "--manifest", str(TRAIN_D2_MANIFEST), "--output-dir", str(E04R_DIR)])
    elif args.phase == "e04r_eval":
        _eval_s4c2_suite(E04R_DIR, E04R_CFG, force=args.force, subset=args.eval_subset)

    print(f"\n=== Stage 4C.2 phase={args.phase} completed cleanly! ===", flush=True)


if __name__ == "__main__":
    main()
