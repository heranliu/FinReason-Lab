"""Non-interactive, subprocess-isolated Stage 4 Colab T4 runner.

Phases:
  - e04b_train:           2-epoch FP16 LoRA KD (0.5*CE + 0.5*KL(T||S)) from fresh Qwen3-1.7B
  - e04b_eval_full:       Full Stage 1-3 dev/val eval suite on E04b ep2.0 (merged HF weights)
  - e04b_mid_and_conflict:
      (a) Intermediate E04b checkpoints (ep0.5/1.0/1.5) on fixed subset (FinQA-50 + GSM8K-30)
      (b) Stage 4C.1 Teacher-Supervision Conflict Audit over all 1,000 D2 training items
  - stage4b_cond:         4x3 Task-Conditioned Reasoning Diagnosis ({E00,E02,E04,E04b} x {P0,P1,P2})
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

if Path("/content/FinReason-Lab").exists():
    os.chdir("/content/FinReason-Lab")
    _src = "/content/FinReason-Lab/src"
    if _src not in sys.path:
        sys.path.insert(0, _src)

import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from finreason_lab.data import SYSTEM_PROMPT, build_non_thinking_example, load_jsonl, sha256_file
from finreason_lab.distill import disabled_lora_eval
from finreason_lab.evaluate import evaluate_finqa_hf
from finreason_lab.sft import collate_sft_batch
from finreason_lab.verify import evaluate_reasoning_style_comparable

PHASES = [
    "e04b_train",
    "e04b_eval_full",
    "e04b_mid_and_conflict",
    "stage4b_cond",
]

E04B_CFG = "configs/stage4_e04b_kd05.yaml"
E04B_DIR = Path("experiments/stage4_e04b_kd05_d2_seed42")
TRAIN_D2_MANIFEST = Path("data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl")
COND_50_MANIFEST = Path("data/manifests/stage4/finqa_stage4b_cond_50.jsonl")
GSM_30_MANIFEST = Path("data/manifests/stage0/gsm8k_stage0_dev_30.jsonl")

PROMPT_P1_NL = (
    "You are a careful financial reasoning assistant. "
    "Solve the problem using only the provided financial evidence. "
    "Show step-by-step natural language reasoning with explicit mathematical formulas "
    "(do not use specialized DSL function calls), then wrap the final answer in <answer>...</answer>."
)

PROMPT_P2_DSL = (
    "You are a careful financial reasoning assistant. "
    "Solve the problem using only the provided financial evidence. "
    "Express your calculation strictly as numbered steps using the syntax 'Step k: op(arg1, arg2) = result' "
    "where op is one of {add, subtract, multiply, divide, exp, greater, table_max, table_min, table_sum, table_average} "
    "and previous step outputs are referenced as #0, #1, etc., then wrap the final answer in <answer>...</answer>."
)

_DSL_OPS = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "exp",
    "greater",
    "table_max",
    "table_min",
    "table_sum",
    "table_average",
}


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
    cmd = [sys.executable, "-u", "scripts/run_stage4_colab.py", *args]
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


def _eval_full_suite(run_dir: Path, cfg_path: str, ckpt_label: str, adapter_dir: Path, force: bool = False) -> None:
    eval_dir = run_dir / "evals" / ckpt_label
    eval_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("finqa_dev_200.json", "evaluate", "data/manifests/stage1/finqa_dev_quick_200.jsonl", [], "512", "8"),
        ("gsm8k_dev_150.json", "eval-gsm8k", "data/manifests/stage1/gsm8k_dev_quick_150.jsonl", [], "512", "8"),
        ("finqa_dev_50_thinking.json", "evaluate", "data/manifests/stage0/finqa_stage0_dev_50.jsonl", ["--enable-thinking"], "1024", "4"),
        ("gsm8k_dev_30_thinking.json", "eval-gsm8k", str(GSM_30_MANIFEST), ["--enable-thinking"], "1024", "4"),
        ("finesse_dev_30.json", "eval-finesse", "data/manifests/stage0/finesse_clean_dev_30.jsonl", [], "128", "8"),
        ("mmlu_val_50.json", "eval-mmlu", "data/manifests/stage0/mmlu_nonfin_val_50.jsonl", [], "128", "8"),
    ]
    for fname, subcmd, manifest, extra_flags, max_tok, bsz in jobs:
        out_p = eval_dir / fname
        if force or not _already_done(out_p):
            split_name = "validation" if subcmd == "eval-mmlu" else "dev"
            cmd = [
                subcmd,
                "--config", cfg_path,
                "--manifest", manifest,
                "--output", str(out_p),
                "--split", split_name,
                "--adapter-dir", str(adapter_dir),
                "--merge-adapter",
                *extra_flags,
            ]
            if subcmd == "eval-mmlu":
                cmd.extend(["--fewshot-dev-path", "data/manifests/stage0/mmlu_nonfin_fewshot_dev.json"])
            else:
                cmd.extend(["--max-new-tokens", max_tok, "--batch-size", bsz])
            _run_cli(cmd)


def _eval_subset_pair(run_dir: Path, cfg_path: str, ckpt_label: str, adapter_dir: Path, force: bool = False) -> None:
    eval_dir = run_dir / "evals" / ckpt_label
    eval_dir.mkdir(parents=True, exist_ok=True)
    fin_out = eval_dir / "finqa_dev_50_sub.json"
    if force or not _already_done(fin_out):
        _run_cli(
            [
                "evaluate",
                "--config", cfg_path,
                "--manifest", str(COND_50_MANIFEST),
                "--output", str(fin_out),
                "--split", "dev",
                "--adapter-dir", str(adapter_dir),
                "--max-new-tokens", "512",
                "--batch-size", "8",
                "--merge-adapter",
            ]
        )
    gsm_out = eval_dir / "gsm8k_dev_30_sub.json"
    if force or not _already_done(gsm_out):
        _run_cli(
            [
                "eval-gsm8k",
                "--config", cfg_path,
                "--manifest", str(GSM_30_MANIFEST),
                "--output", str(gsm_out),
                "--split", "dev",
                "--adapter-dir", str(adapter_dir),
                "--max-new-tokens", "512",
                "--batch-size", "8",
                "--merge-adapter",
            ]
        )


def _build_char_role_map(target_text: str) -> list[str]:
    """Assign each character index in target_text to one of 6 descriptive Stage 4C.1 roles."""
    n = len(target_text)
    roles = ["other"] * n

    def _paint(start: int, end: int, label: str) -> None:
        for i in range(max(0, start), min(n, end)):
            roles[i] = label

    # 1. Special trailing tokens like <|im_end|>
    for m in re.finditer(r"<\|[^|>]+\|>", target_text):
        _paint(m.start(), m.end(), "structure_marker")

    # 2. <answer>...</answer> span
    for m in re.finditer(r"(<answer>)(.*?)(</answer>)", target_text, flags=re.S):
        _paint(m.start(1), m.end(1), "structure_marker")
        _paint(m.start(2), m.end(2), "final_answer")
        _paint(m.start(3), m.end(3), "structure_marker")

    # 3. Line-by-line DSL "Step k: op(args) = result"
    offset = 0
    for line in target_text.splitlines(keepends=True):
        line_len = len(line)
        if "<answer>" not in line and "</answer>" not in line:
            m = re.match(r"^(\s*Step\s+\d+:\s*)([A-Za-z_][A-Za-z0-9_]*)\((.*)\)(\s*=\s*)(.*?)(\s*)$", line)
            if m:
                _paint(offset + m.start(1), offset + m.end(1), "structure_marker")
                op_name = m.group(2)
                op_label = "dsl_operator" if op_name in _DSL_OPS else "other"
                _paint(offset + m.start(2), offset + m.end(2), op_label)
                # '(' immediately after op
                _paint(offset + m.end(2), offset + m.start(3), "dsl_operator")
                # args inside (...)
                args_s = m.group(3)
                _paint(offset + m.start(3), offset + m.end(3), "operand_or_ref")
                for cm in re.finditer(r",", args_s):
                    _paint(offset + m.start(3) + cm.start(), offset + m.start(3) + cm.end(), "dsl_operator")
                # ')' before '='
                _paint(offset + m.end(3), offset + m.start(4), "dsl_operator")
                _paint(offset + m.start(4), offset + m.end(4), "structure_marker")
                _paint(offset + m.start(5), offset + m.end(5), "step_result")
                _paint(offset + m.start(6), offset + m.end(6), "structure_marker")
            elif line.strip() in ("", "Steps:", "Reasoning:"):
                _paint(offset, offset + line_len, "structure_marker")
        offset += line_len
    return roles


def _classify_target_tokens(tokenizer: Any, target_ids: list[int]) -> list[tuple[str, str]]:
    """Return list of (token_text, role) matching len(target_ids)."""
    decoded_full = tokenizer.decode(target_ids, clean_up_tokenization_spaces=False)
    char_roles = _build_char_role_map(decoded_full)
    out: list[tuple[str, str]] = []
    prev_len = 0
    for k in range(len(target_ids)):
        curr = tokenizer.decode(target_ids[: k + 1], clean_up_tokenization_spaces=False)
        piece = curr[prev_len:]
        span_roles = char_roles[prev_len : len(curr)]
        prev_len = len(curr)
        tid_str = tokenizer.decode([target_ids[k]], clean_up_tokenization_spaces=False)
        tok_txt = piece if piece else tid_str

        if "<|im_end|>" in tok_txt or "<|endoftext|>" in tok_txt:
            out.append((tok_txt, "structure_marker"))
            continue
        if not span_roles:
            out.append((tok_txt, "structure_marker" if not tok_txt.strip() else "other"))
            continue
        # Ignore whitespace characters when picking dominant role if non-ws exists
        non_ws = [r for ch, r in zip(piece, span_roles) if not ch.isspace()]
        candidates = non_ws if non_ws else span_roles
        # Prioritize semantic content if a token straddles punctuation/space + value
        counts: dict[str, int] = defaultdict(int)
        for r in candidates:
            counts[r] += 1
        role = max(counts.items(), key=lambda kv: (kv[1], kv[0] != "structure_marker"))[0]
        out.append((tok_txt, role))
    return out


def _helper_stage4c_conflict(output_path: Path) -> None:
    cfg = yaml.safe_load(Path(E04B_CFG).read_text(encoding="utf-8"))
    model_id = cfg["model"]["name_or_path"]
    rev = cfg["model"]["revision"]
    e04_adapter = Path("experiments/stage3_e04_kd_d2_seed42/checkpoint_step_250")
    e04b_adapter = E04B_DIR / "checkpoint_step_250"

    assert e04_adapter.exists(), f"Missing E04 adapter: {e04_adapter}"
    assert e04b_adapter.exists(), f"Missing E04b adapter: {e04b_adapter}"

    rows = load_jsonl(TRAIN_D2_MANIFEST)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    t0 = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dtype, low_cpu_mem_usage=True).to(device)
    model = PeftModel.from_pretrained(base, e04_adapter, adapter_name="e04").to(device)
    model.load_adapter(str(e04b_adapter), adapter_name="e04b")
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    examples: list[dict[str, Any]] = []
    example_roles: list[list[tuple[str, str]]] = []
    for rec in rows:
        ex = build_non_thinking_example(tokenizer, rec["prompt"], rec["target"], max_length=2048)
        target_ids = [tid for tid, lbl in zip(ex["input_ids"], ex["labels"]) if lbl != -100]
        examples.append({"id": rec["id"], **ex})
        example_roles.append(_classify_target_tokens(tokenizer, target_ids))

    # Flat accumulators (float lists over ~50k supervised tokens)
    all_ct: list[float] = []
    all_pt: list[float] = []
    all_ht: list[float] = []
    all_ce_e04: list[float] = []
    all_kl_e04: list[float] = []
    all_ce_e04b: list[float] = []
    all_kl_e04b: list[float] = []
    all_role: list[str] = []
    top_candidates: list[tuple[float, str, str, str, float, float, float]] = []
    per_example_summaries: list[dict[str, Any]] = []

    batch_size = 4
    total_batches = (len(examples) + batch_size - 1) // batch_size
    for bi in range(0, len(examples), batch_size):
        if (bi // batch_size) % 25 == 0:
            print(f"  [stage4c] batch {bi // batch_size + 1}/{total_batches} ({bi}/{len(examples)} items)", flush=True)
        b_slice = examples[bi : bi + batch_size]
        r_slice = example_roles[bi : bi + batch_size]
        batch = collate_sft_batch(b_slice, tokenizer.pad_token_id)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.no_grad():
            with disabled_lora_eval(model):
                t_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :]
            model.set_adapter("e04")
            e04_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :]
            model.set_adapter("e04b")
            e04b_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :]

            shift_lbl = labels[:, 1:]
            mask = shift_lbl != -100

            for j, (ex_row, tok_roles) in enumerate(zip(b_slice, r_slice)):
                m_j = mask[j]
                y_j = shift_lbl[j][m_j]
                assert len(y_j) == len(tok_roles), f"Token alignment mismatch on {ex_row['id']}: {len(y_j)} vs {len(tok_roles)}"

                tl = F.log_softmax(t_out[j][m_j].float(), dim=-1)
                tp = tl.exp()
                ct_j = -tl.gather(-1, y_j[:, None]).squeeze(-1)
                pt_j = (-ct_j).exp()
                ht_j = -(tp * tl).sum(dim=-1)

                l04 = F.log_softmax(e04_out[j][m_j].float(), dim=-1)
                ce04_j = -l04.gather(-1, y_j[:, None]).squeeze(-1)
                kl04_j = (tp * (tl - l04)).sum(dim=-1)

                l04b = F.log_softmax(e04b_out[j][m_j].float(), dim=-1)
                ce04b_j = -l04b.gather(-1, y_j[:, None]).squeeze(-1)
                kl04b_j = (tp * (tl - l04b)).sum(dim=-1)

                ct_list = ct_j.cpu().tolist()
                pt_list = pt_j.cpu().tolist()
                ht_list = ht_j.cpu().tolist()
                ce04_list = ce04_j.cpu().tolist()
                kl04_list = kl04_j.cpu().tolist()
                ce04b_list = ce04b_j.cpu().tolist()
                kl04b_list = kl04b_j.cpu().tolist()

                per_example_summaries.append(
                    {
                        "id": ex_row["id"],
                        "n_sup_tokens": len(ct_list),
                        "mean_c_t": round(sum(ct_list) / len(ct_list), 5),
                        "max_c_t": round(max(ct_list), 5),
                        "mean_H_T": round(sum(ht_list) / len(ht_list), 5),
                        "mean_KL_E04": round(sum(kl04_list) / len(kl04_list), 5),
                        "mean_KL_E04b": round(sum(kl04b_list) / len(kl04b_list), 5),
                    }
                )

                for (tok_txt, role), cval, pval, hval, ce4, kl4, ce4b, kl4b in zip(
                    tok_roles, ct_list, pt_list, ht_list, ce04_list, kl04_list, ce04b_list, kl04b_list
                ):
                    all_ct.append(cval)
                    all_pt.append(pval)
                    all_ht.append(hval)
                    all_ce_e04.append(ce4)
                    all_kl_e04.append(kl4)
                    all_ce_e04b.append(ce4b)
                    all_kl_e04b.append(kl4b)
                    all_role.append(role)
                    if len(top_candidates) < 200 or cval > top_candidates[0][0]:
                        top_candidates.append((cval, ex_row["id"], tok_txt, role, hval, kl4, ce4))
                        top_candidates.sort(key=lambda x: x[0])
                        if len(top_candidates) > 200:
                            top_candidates.pop(0)

    import numpy as np

    ct_arr = np.asarray(all_ct, dtype=np.float64)
    pt_arr = np.asarray(all_pt, dtype=np.float64)
    ht_arr = np.asarray(all_ht, dtype=np.float64)
    ce04_arr = np.asarray(all_ce_e04, dtype=np.float64)
    kl04_arr = np.asarray(all_kl_e04, dtype=np.float64)
    ce04b_arr = np.asarray(all_ce_e04b, dtype=np.float64)
    kl04b_arr = np.asarray(all_kl_e04b, dtype=np.float64)
    role_arr = np.asarray(all_role)

    def _stats_block(mask_idx: np.ndarray) -> dict[str, Any]:
        sub_n = int(mask_idx.sum())
        if sub_n == 0:
            return {"count": 0}
        return {
            "count": sub_n,
            "share": round(sub_n / len(all_ct), 5),
            "mean_c_t": round(float(ct_arr[mask_idx].mean()), 5),
            "median_c_t": round(float(np.median(ct_arr[mask_idx])), 5),
            "p90_c_t": round(float(np.percentile(ct_arr[mask_idx], 90)), 5),
            "mean_p_T": round(float(pt_arr[mask_idx].mean()), 5),
            "mean_H_T": round(float(ht_arr[mask_idx].mean()), 5),
            "mean_CE_E04": round(float(ce04_arr[mask_idx].mean()), 5),
            "mean_KL_E04": round(float(kl04_arr[mask_idx].mean()), 5),
            "mean_CE_E04b": round(float(ce04b_arr[mask_idx].mean()), 5),
            "mean_KL_E04b": round(float(kl04b_arr[mask_idx].mean()), 5),
        }

    roles_order = ["structure_marker", "dsl_operator", "operand_or_ref", "step_result", "final_answer", "other"]
    by_role = {r: _stats_block(role_arr == r) for r in roles_order}

    def _corrs(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        pr = stats.pearsonr(x, y)
        sr = stats.spearmanr(x, y)
        return {"pearson_r": round(float(pr.statistic), 5), "spearman_rho": round(float(sr.statistic), 5)}

    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    top_20 = [
        {
            "c_t": round(x[0], 5),
            "id": x[1],
            "token_text": x[2],
            "role": x[3],
            "H_T": round(x[4], 5),
            "KL_E04": round(x[5], 5),
            "CE_E04": round(x[6], 5),
        }
        for x in sorted(top_candidates, key=lambda t: t[0], reverse=True)[:20]
    ]

    report = {
        "status": "completed",
        "stage": "stage4c_1_teacher_conflict",
        "manifest": str(TRAIN_D2_MANIFEST),
        "manifest_sha256": sha256_file(TRAIN_D2_MANIFEST),
        "n_examples": len(examples),
        "total_supervised_tokens": len(all_ct),
        "overall": {
            "mean_c_t": round(float(ct_arr.mean()), 5),
            "median_c_t": round(float(np.median(ct_arr)), 5),
            "p75_c_t": round(float(np.percentile(ct_arr, 75)), 5),
            "p90_c_t": round(float(np.percentile(ct_arr, 90)), 5),
            "p95_c_t": round(float(np.percentile(ct_arr, 95)), 5),
            "mean_p_T": round(float(pt_arr.mean()), 5),
            "mean_H_T": round(float(ht_arr.mean()), 5),
            "mean_CE_E04": round(float(ce04_arr.mean()), 5),
            "mean_KL_E04": round(float(kl04_arr.mean()), 5),
            "mean_CE_E04b": round(float(ce04b_arr.mean()), 5),
            "mean_KL_E04b": round(float(kl04b_arr.mean()), 5),
        },
        "correlations": {
            "c_t_vs_CE_E04": _corrs(ct_arr, ce04_arr),
            "c_t_vs_KL_E04": _corrs(ct_arr, kl04_arr),
            "c_t_vs_CE_E04b": _corrs(ct_arr, ce04b_arr),
            "c_t_vs_KL_E04b": _corrs(ct_arr, kl04b_arr),
            "H_T_vs_KL_E04": _corrs(ht_arr, kl04_arr),
        },
        "by_token_role": by_role,
        "top_20_conflict_tokens": top_20,
        "per_example_summary": per_example_summaries,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram, 2),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[stage4c] Saved conflict audit -> {output_path} ({len(all_ct)} tokens, {report['wall_time_sec']}s)", flush=True)
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _helper_eval_finqa_cond(
    cfg_path: Path,
    manifest_path: Path,
    output_path: Path,
    adapter_dir: Path | None,
    sys_prompt: str,
) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    m = cfg["model"]
    evaluate_finqa_hf(
        model_name_or_path=m["name_or_path"],
        model_revision=m["revision"],
        manifest_path=manifest_path,
        output_path=output_path,
        split_name="dev",
        adapter_dir=adapter_dir,
        merge_adapter=adapter_dir is not None,
        enable_thinking=False,
        max_new_tokens=512,
        do_sample=False,
        batch_size=8,
        system_prompt_override=sys_prompt,
    )


def _run_stage4b_cond(force: bool = False) -> None:
    cond_items = load_jsonl(COND_50_MANIFEST)
    cond_by_id = {str(r["id"]): r for r in cond_items}
    cond_ids = [str(r["id"]) for r in cond_items]
    assert len(cond_ids) == 50

    cells_dir = Path("reports/stage4/stage4b_cells")
    cells_dir.mkdir(parents=True, exist_ok=True)

    models: list[tuple[str, str, Path | None, Path]] = [
        ("E00", "configs/stage1_e01_d1.yaml", None, Path("reports/stage1/e00/finqa_dev_200_zeroshot.json")),
        (
            "E02",
            "configs/stage1_e02_d2.yaml",
            Path("experiments/stage1_e02_d2_seed42/checkpoint_step_250"),
            Path("experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json"),
        ),
        (
            "E04",
            "configs/stage3_e04_kd.yaml",
            Path("experiments/stage3_e04_kd_d2_seed42/checkpoint_step_250"),
            Path("experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json"),
        ),
        (
            "E04b",
            E04B_CFG,
            E04B_DIR / "checkpoint_step_250",
            E04B_DIR / "evals/ep2p0_step250/finqa_dev_200.json",
        ),
    ]

    prompts = {
        "P0_original": SYSTEM_PROMPT,
        "P1_nl_math": PROMPT_P1_NL,
        "P2_dsl_spec": PROMPT_P2_DSL,
    }

    # Execute 8 new GPU cells ({E00,E02,E04,E04b} x {P1,P2})
    for m_name, cfg_path, adapter_dir, _ in models:
        for p_name in ("P1_nl_math", "P2_dsl_spec"):
            out_p = cells_dir / f"{m_name}_{p_name}.json"
            if force or not _already_done(out_p):
                cmd = [
                    "--helper", "eval-finqa-cond",
                    "--helper-cfg", cfg_path,
                    "--helper-manifest", str(COND_50_MANIFEST),
                    "--helper-output", str(out_p),
                    "--helper-sys-prompt", prompts[p_name],
                ]
                if adapter_dir is not None:
                    cmd.extend(["--helper-adapter", str(adapter_dir)])
                _run_self(cmd)

    # Collate & score all 12 cells comparably
    matrix: dict[str, Any] = {}
    for m_name, _, _, p0_src in models:
        p0_all = {str(r["id"]): r for r in json.loads(p0_src.read_text(encoding="utf-8"))["results"]}
        p0_rows = [p0_all[i] for i in cond_ids]
        # Save P0 50-item slice explicitly for full auditability
        p0_slice_path = cells_dir / f"{m_name}_P0_original_slice50.json"
        p0_slice_path.write_text(json.dumps({"status": "completed", "source": str(p0_src), "n_total": 50, "results": p0_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

        for p_name, src_rows in [
            ("P0_original", p0_rows),
            ("P1_nl_math", json.loads((cells_dir / f"{m_name}_P1_nl_math.json").read_text(encoding="utf-8"))["results"]),
            ("P2_dsl_spec", json.loads((cells_dir / f"{m_name}_P2_dsl_spec.json").read_text(encoding="utf-8"))["results"]),
        ]:
            by_id = {str(r["id"]): r for r in src_rows}
            eval_rows = []
            style_counts: dict[str, int] = {"dsl": 0, "natural_language_cot": 0, "answer_only": 0, "other": 0}
            for cid in cond_ids:
                rr = by_id[cid]
                rec = cond_by_id[cid]
                res = evaluate_reasoning_style_comparable(
                    raw_output=rr.get("raw_output", ""),
                    table=rec.get("table", []),
                    prompt_text=rec.get("prompt", rec.get("context_prompt", "")),
                    gold_answer=rec["gold_answer"],
                    gold_exe_ans=rec.get("gold_exe_ans"),
                    truncated=bool(rr.get("truncated", False)),
                    gen_tokens=int(rr.get("gen_tokens", 0)),
                )
                style_counts[res["reasoning_style"]] = style_counts.get(res["reasoning_style"], 0) + 1
                eval_rows.append(res)

            dsl_rows = [row for row in eval_rows if row["reasoning_style"] == "dsl"]
            nl_rows = [row for row in eval_rows if row["reasoning_style"] == "natural_language_cot"]

            def _cmean(sub: list[dict[str, Any]], key: str) -> float | None:
                vals = [x[key] for x in sub if x[key] is not None]
                return round(sum(float(v) for v in vals) / len(vals), 4) if vals else None

            n = len(eval_rows)
            key = f"{m_name}__{p_name}"
            matrix[key] = {
                "model": m_name,
                "prompt_condition": p_name,
                "n_total": n,
                "final_strict_accuracy": round(sum(1 for r in eval_rows if r["final_strict_correct"]) / n, 4),
                "final_semantic_accuracy": round(sum(1 for r in eval_rows if r["final_semantic_correct"]) / n, 4),
                "format_compliance_rate": round(sum(1 for r in eval_rows if r["format_compliant"]) / n, 4),
                "truncation_rate": round(sum(1 for r in eval_rows if r["truncated"]) / n, 4),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in eval_rows) / n, 2),
                "style_counts": style_counts,
                "style_shares": {k: round(v / n, 4) for k, v in style_counts.items()},
                "dsl_subset_n": len(dsl_rows),
                "dsl_subset_semantic_acc": _cmean(dsl_rows, "final_semantic_correct"),
                "dsl_step_accuracy": _cmean(dsl_rows, "dsl_step_accuracy"),
                "dsl_execution_accuracy": _cmean(dsl_rows, "dsl_execution_accuracy"),
                "dsl_answer_program_consistent": _cmean(dsl_rows, "dsl_answer_program_consistent"),
                "nl_cot_subset_n": len(nl_rows),
                "nl_cot_subset_semantic_acc": _cmean(nl_rows, "final_semantic_correct"),
            }

    summary = {
        "status": "completed",
        "protocol_version": "stage4b_cond_v1",
        "manifest": str(COND_50_MANIFEST),
        "manifest_sha256": sha256_file(COND_50_MANIFEST),
        "n_items": 50,
        "prompts": prompts,
        "cells": matrix,
    }
    out_summary = Path("reports/stage4/stage4b_conditioned_reasoning.json")
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[stage4b] Saved 4x3 conditioned reasoning summary -> {out_summary}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Colab T4 Runner")
    parser.add_argument("--phase", choices=PHASES, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--helper", choices=["stage4c-conflict", "eval-finqa-cond"], default=None)
    parser.add_argument("--helper-cfg", type=Path, default=None)
    parser.add_argument("--helper-manifest", type=Path, default=None)
    parser.add_argument("--helper-output", type=Path, default=None)
    parser.add_argument("--helper-adapter", type=Path, default=None)
    parser.add_argument("--helper-sys-prompt", type=str, default=None)
    args = parser.parse_args()

    if args.helper == "stage4c-conflict":
        assert args.helper_output is not None
        _helper_stage4c_conflict(args.helper_output)
        return
    if args.helper == "eval-finqa-cond":
        assert args.helper_cfg and args.helper_manifest and args.helper_output and args.helper_sys_prompt is not None
        _helper_eval_finqa_cond(args.helper_cfg, args.helper_manifest, args.helper_output, args.helper_adapter, args.helper_sys_prompt)
        return

    assert args.phase is not None, "Must provide --phase or --helper"
    print(f"=== Stage 4 Runner phase={args.phase} cuda={torch.cuda.is_available()} ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    if args.phase == "e04b_train":
        if args.force or not (E04B_DIR / "run_metadata.json").exists():
            _run_cli(
                [
                    "train-kd",
                    "--config", E04B_CFG,
                    "--manifest", str(TRAIN_D2_MANIFEST),
                    "--output-dir", str(E04B_DIR),
                ]
            )
    elif args.phase == "e04b_eval_full":
        _eval_full_suite(E04B_DIR, E04B_CFG, "ep2p0_step250", E04B_DIR / "checkpoint_step_250", force=args.force)
    elif args.phase == "e04b_mid_and_conflict":
        ck62 = E04B_DIR / "checkpoint_step_62"
        ck125 = E04B_DIR / "checkpoint_step_125"
        ck188 = E04B_DIR / "checkpoint_step_188"
        if not (
            (ck62 / "adapter_model.safetensors").exists()
            and (ck125 / "adapter_model.safetensors").exists()
            and (ck188 / "adapter_model.safetensors").exists()
        ):
            print("[e04b_mid] Intermediate checkpoints missing locally; replaying deterministic seed=42 E04b run...", flush=True)
            replay_dir = Path("/tmp/e04b_replay")
            _run_cli(
                [
                    "train-kd",
                    "--config", E04B_CFG,
                    "--manifest", str(TRAIN_D2_MANIFEST),
                    "--output-dir", str(replay_dir),
                ]
            )
            if not (ck62 / "adapter_model.safetensors").exists():
                ck62 = replay_dir / "checkpoint_step_62"
            if not (ck125 / "adapter_model.safetensors").exists():
                ck125 = replay_dir / "checkpoint_step_125"
            if not (ck188 / "adapter_model.safetensors").exists():
                ck188 = replay_dir / "checkpoint_step_188"

        _eval_subset_pair(E04B_DIR, E04B_CFG, "ep0p5_step62", ck62, force=args.force)
        _eval_subset_pair(E04B_DIR, E04B_CFG, "ep1p0_step125", ck125, force=args.force)
        _eval_subset_pair(E04B_DIR, E04B_CFG, "ep1p5_step188", ck188, force=args.force)

        conflict_out = Path("reports/stage4/stage4c_teacher_conflict.json")
        if args.force or not _already_done(conflict_out):
            _run_self(["--helper", "stage4c-conflict", "--helper-output", str(conflict_out)])
    elif args.phase == "stage4b_cond":
        _run_stage4b_cond(force=args.force)

    print(f"\n=== Stage 4 phase={args.phase} completed cleanly! ===", flush=True)


if __name__ == "__main__":
    main()
