"""Unified evaluation runner with strict dev/test guard, HF & vLLM backends, caching, and MMLU scorer."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finreason_lab.data import SYSTEM_PROMPT, build_non_thinking_prompt, load_jsonl, sha256_file
from finreason_lab.verify import compare_answers, compare_gsm8k_answer, compare_mc_answer


def enforce_split_guard(
    split_name: str,
    allow_confirmatory_test: bool = False,
    frozen_config_hash: str | None = None,
) -> None:
    """Block accidental evaluation on test, confirmatory, or holdout splits during development."""
    low = split_name.strip().lower()
    if any(tok in low for tok in ("test", "confirmatory", "holdout")):
        if not allow_confirmatory_test or not frozen_config_hash:
            raise PermissionError(
                f"Blocked evaluation on protected split '{split_name}'. "
                "Confirmatory/holdout evaluation requires allow_confirmatory_test=True and a frozen_config_hash."
            )


def build_cache_key(
    model_revision: str,
    adapter_hash: str | None,
    prompt_text: str,
    enable_thinking: bool,
    gen_config: dict[str, Any],
    backend: str,
    backend_version: str,
    dataset_revision: str,
) -> str:
    payload = json.dumps(
        {
            "model_revision": model_revision,
            "adapter_hash": adapter_hash or "base",
            "prompt_hash": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            "enable_thinking": enable_thinking,
            "gen_config": gen_config,
            "backend": backend,
            "backend_version": backend_version,
            "dataset_revision": dataset_revision,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _render_prompts(
    tokenizer: Any,
    records: list[dict[str, Any]],
    enable_thinking: bool,
    fewshot_exemplars: list[dict[str, str]] | None = None,
) -> list[str]:
    prompts: list[str] = []
    prefix_msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if fewshot_exemplars:
        for ex in fewshot_exemplars:
            prefix_msgs.append({"role": "user", "content": ex["prompt"]})
            prefix_msgs.append({"role": "assistant", "content": ex["target"]})

    for r in records:
        msgs = list(prefix_msgs) + [{"role": "user", "content": r["prompt"]}]
        p = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompts.append(p)
    return prompts


def _score_record(task_type: str, raw_output: str, rec: dict[str, Any]):
    if task_type == "finqa":
        return compare_answers(raw_output, rec["gold_answer"], rec.get("gold_exe_ans"))
    if task_type == "gsm8k":
        return compare_gsm8k_answer(raw_output, float(rec["gold_number"]))
    if task_type == "finesse_mc":
        return compare_mc_answer(raw_output, str(rec["gold_answer"]))
    raise ValueError(f"Unsupported generative eval task_type: {task_type}")


def _run_generative_eval_hf(
    task_type: str,
    model_name_or_path: str,
    model_revision: str,
    manifest_path: Path,
    output_path: Path,
    split_name: str = "dev",
    adapter_dir: Path | None = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    do_sample: bool = False,
    fewshot_exemplars_path: Path | None = None,
    allow_confirmatory_test: bool = False,
    frozen_config_hash: str | None = None,
    dataset_revision: str = "stage0",
) -> dict[str, Any]:
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash)
    records = load_jsonl(manifest_path)
    fewshot_exemplars = json.loads(fewshot_exemplars_path.read_text(encoding="utf-8")) if fewshot_exemplars_path else None

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, revision=model_revision, dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    adapter_hash = None
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir).to(device)
        w = adapter_dir / "adapter_model.safetensors"
        adapter_hash = sha256_file(w) if w.exists() else "adapter_present"
    model.eval()
    cold_start_sec = time.perf_counter() - t_load0

    prompts = _render_prompts(tokenizer, records, enable_thinking=enable_thinking, fewshot_exemplars=fewshot_exemplars)
    gen_cfg = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": 0.0 if not do_sample else 0.6,
        "fewshot": len(fewshot_exemplars) if fewshot_exemplars else 0,
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    t_gen0 = time.perf_counter()
    per_item: list[dict[str, Any]] = []
    total_prefill_tokens = 0
    total_gen_tokens = 0

    for i in range(0, len(records), batch_size):
        batch_recs = records[i : i + batch_size]
        batch_prompts = prompts[i : i + batch_size]
        print(f"  [{task_type}] batch {i // batch_size + 1}/{(len(records) + batch_size - 1) // batch_size}", flush=True)
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=False).to(device)
        input_len = enc["input_ids"].shape[1]
        total_prefill_tokens += int(enc["attention_mask"].sum().item())

        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for j, rec in enumerate(batch_recs):
            gen_slice = out_ids[j, input_len:]
            eos_positions = (gen_slice == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                gen_len = int(eos_positions[0].item()) + 1
                truncated = False
                gen_slice = gen_slice[:gen_len]
            else:
                gen_len = int(gen_slice.shape[0])
                truncated = gen_len >= max_new_tokens
            total_gen_tokens += gen_len
            raw_output = tokenizer.decode(gen_slice, skip_special_tokens=True)
            verdict = _score_record(task_type, raw_output, rec)

            per_item.append(
                {
                    "id": rec["id"],
                    "doc_id": rec.get("doc_id") or rec.get("subset"),
                    "cache_key": build_cache_key(
                        model_revision,
                        adapter_hash,
                        batch_prompts[j],
                        enable_thinking,
                        gen_cfg,
                        "hf",
                        torch.__version__,
                        dataset_revision,
                    ),
                    "raw_output": raw_output,
                    "gen_tokens": gen_len,
                    "truncated": truncated,
                    "correct": verdict.correct,
                    "parse_status": verdict.parse_status,
                    "pred_raw": verdict.pred_raw,
                    "gold_answer": rec["gold_answer"],
                    "reason": verdict.reason,
                }
            )

    gen_time_sec = time.perf_counter() - t_gen0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    )

    n = len(per_item)
    n_correct = sum(1 for x in per_item if x["correct"])
    n_parse_fail = sum(1 for x in per_item if x["parse_status"] != "ok")
    n_truncated = sum(1 for x in per_item if x["truncated"])

    report = {
        "status": "completed",
        "task_type": task_type,
        "backend": "hf",
        "model_name_or_path": model_name_or_path,
        "model_revision": model_revision,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_hash": adapter_hash,
        "split": split_name,
        "enable_thinking": enable_thinking,
        "generation_config": gen_cfg,
        "n_total": n,
        "n_correct": n_correct,
        "accuracy": n_correct / n if n else 0.0,
        "parse_failure_rate": n_parse_fail / n if n else 0.0,
        "truncation_rate": n_truncated / n if n else 0.0,
        "cold_start_sec": cold_start_sec,
        "gen_time_sec": gen_time_sec,
        "total_prefill_tokens": total_prefill_tokens,
        "total_gen_tokens": total_gen_tokens,
        "gen_tokens_per_sec": total_gen_tokens / max(gen_time_sec, 1e-6),
        "examples_per_hour": (n / max(gen_time_sec, 1e-6)) * 3600.0,
        "peak_vram_mb": peak_vram_mb,
        "results": per_item,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def _run_generative_eval_vllm(
    task_type: str,
    model_name_or_path: str,
    model_revision: str,
    manifest_path: Path,
    output_path: Path,
    split_name: str = "dev",
    adapter_dir: Path | None = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    fewshot_exemplars_path: Path | None = None,
    allow_confirmatory_test: bool = False,
    frozen_config_hash: str | None = None,
    dataset_revision: str = "stage0",
) -> dict[str, Any]:
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash)
    import vllm  # type: ignore
    from vllm import LLM, SamplingParams  # type: ignore
    from vllm.lora.request import LoRARequest  # type: ignore

    records = load_jsonl(manifest_path)
    fewshot_exemplars = json.loads(fewshot_exemplars_path.read_text(encoding="utf-8")) if fewshot_exemplars_path else None
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=model_revision)
    prompts = _render_prompts(tokenizer, records, enable_thinking=enable_thinking, fewshot_exemplars=fewshot_exemplars)
    gen_cfg = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": 0.0 if not do_sample else 0.6,
        "fewshot": len(fewshot_exemplars) if fewshot_exemplars else 0,
    }

    t_load0 = time.perf_counter()
    llm = LLM(
        model=model_name_or_path,
        revision=model_revision,
        enable_lora=adapter_dir is not None,
        max_lora_rank=64,
        dtype="auto",
    )
    cold_start_sec = time.perf_counter() - t_load0
    sampling_params = SamplingParams(
        temperature=0.0 if not do_sample else 0.6,
        max_tokens=max_new_tokens,
    )
    lora_req = LoRARequest("finreason_adapter", 1, str(adapter_dir)) if adapter_dir is not None else None
    adapter_hash = None
    if adapter_dir is not None:
        w = adapter_dir / "adapter_model.safetensors"
        adapter_hash = sha256_file(w) if w.exists() else "adapter_present"

    t_gen0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
    gen_time_sec = time.perf_counter() - t_gen0

    per_item: list[dict[str, Any]] = []
    total_gen_tokens = 0
    for rec, prompt_text, out in zip(records, prompts, outputs):
        comp = out.outputs[0]
        raw_output = comp.text
        gen_len = len(comp.token_ids)
        total_gen_tokens += gen_len
        truncated = comp.finish_reason == "length"
        verdict = _score_record(task_type, raw_output, rec)
        per_item.append(
            {
                "id": rec["id"],
                "doc_id": rec.get("doc_id") or rec.get("subset"),
                "cache_key": build_cache_key(
                    model_revision,
                    adapter_hash,
                    prompt_text,
                    enable_thinking,
                    gen_cfg,
                    "vllm",
                    getattr(vllm, "__version__", "unknown"),
                    dataset_revision,
                ),
                "raw_output": raw_output,
                "gen_tokens": gen_len,
                "truncated": truncated,
                "correct": verdict.correct,
                "parse_status": verdict.parse_status,
                "pred_raw": verdict.pred_raw,
                "gold_answer": rec["gold_answer"],
                "reason": verdict.reason,
            }
        )

    n = len(per_item)
    n_correct = sum(1 for x in per_item if x["correct"])
    report = {
        "status": "completed",
        "task_type": task_type,
        "backend": "vllm",
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "model_name_or_path": model_name_or_path,
        "model_revision": model_revision,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_hash": adapter_hash,
        "split": split_name,
        "enable_thinking": enable_thinking,
        "generation_config": gen_cfg,
        "n_total": n,
        "n_correct": n_correct,
        "accuracy": n_correct / n if n else 0.0,
        "parse_failure_rate": sum(1 for x in per_item if x["parse_status"] != "ok") / n if n else 0.0,
        "truncation_rate": sum(1 for x in per_item if x["truncated"]) / n if n else 0.0,
        "cold_start_sec": cold_start_sec,
        "gen_time_sec": gen_time_sec,
        "total_gen_tokens": total_gen_tokens,
        "gen_tokens_per_sec": total_gen_tokens / max(gen_time_sec, 1e-6),
        "examples_per_hour": (n / max(gen_time_sec, 1e-6)) * 3600.0,
        "results": per_item,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def evaluate_finqa_hf(**kwargs: Any) -> dict[str, Any]:
    return _run_generative_eval_hf(task_type="finqa", **kwargs)


def evaluate_finqa_vllm(**kwargs: Any) -> dict[str, Any]:
    return _run_generative_eval_vllm(task_type="finqa", **kwargs)


def evaluate_gsm8k_hf(**kwargs: Any) -> dict[str, Any]:
    return _run_generative_eval_hf(task_type="gsm8k", **kwargs)


def evaluate_gsm8k_vllm(**kwargs: Any) -> dict[str, Any]:
    return _run_generative_eval_vllm(task_type="gsm8k", **kwargs)


def evaluate_finesse_mc_hf(**kwargs: Any) -> dict[str, Any]:
    return _run_generative_eval_hf(task_type="finesse_mc", **kwargs)


def evaluate_finesse_mc_vllm(**kwargs: Any) -> dict[str, Any]:
    return _run_generative_eval_vllm(task_type="finesse_mc", **kwargs)


def compare_backends(hf_report: dict[str, Any], vllm_report: dict[str, Any]) -> dict[str, Any]:
    """Compare HF and vLLM evaluation consistency on identical prompts."""
    hf_map = {r["id"]: r for r in hf_report["results"]}
    v_map = {r["id"]: r for r in vllm_report["results"]}
    common_ids = sorted(set(hf_map.keys()) & set(v_map.keys()))
    exact_text = sum(1 for k in common_ids if hf_map[k]["raw_output"].strip() == v_map[k]["raw_output"].strip())
    same_correct = sum(1 for k in common_ids if hf_map[k]["correct"] == v_map[k]["correct"])
    same_parsed = sum(1 for k in common_ids if hf_map[k]["pred_raw"] == v_map[k]["pred_raw"])
    n = len(common_ids)
    return {
        "n_common": n,
        "exact_text_match_rate": exact_text / n if n else 0.0,
        "parsed_answer_agreement_rate": same_parsed / n if n else 0.0,
        "verdict_agreement_rate": same_correct / n if n else 0.0,
        "hf_accuracy": hf_report.get("accuracy"),
        "vllm_accuracy": vllm_report.get("accuracy"),
        "hf_tokens_per_sec": hf_report.get("gen_tokens_per_sec"),
        "vllm_tokens_per_sec": vllm_report.get("gen_tokens_per_sec"),
    }


def score_multiple_choice_loglik(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_text: str,
    choices: list[str],
    normalize_by_length: bool = True,
) -> dict[str, Any]:
    """Score multiple-choice options by conditional log-likelihood (MMLU protocol).

    Avoids long free-form generation. Supports single-token and multi-token options cleanly.
    """
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    scores: list[float] = []

    model.eval()
    with torch.no_grad():
        for choice in choices:
            full_ids = tokenizer.encode(prompt_text + choice, add_special_tokens=False)
            cont_len = max(1, len(full_ids) - len(prompt_ids))
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0]
            # Log-probs for continuation tokens full_ids[len(prompt_ids):]
            log_probs = F.log_softmax(logits[:-1, :].float(), dim=-1)
            start_pos = len(full_ids) - cont_len - 1
            total_lp = 0.0
            for offset in range(cont_len):
                pos = start_pos + offset
                tok_id = full_ids[pos + 1]
                total_lp += float(log_probs[pos, tok_id].item())
            scores.append(total_lp / cont_len if normalize_by_length else total_lp)

    pred_idx = max(range(len(scores)), key=lambda idx: scores[idx])
    return {"pred_idx": pred_idx, "scores": scores, "length_normalized": normalize_by_length}


def format_mmlu_prompt(question: str, choices: list[str], fewshot_items: list[dict[str, Any]] | None = None) -> str:
    letters = ["A", "B", "C", "D"]
    blocks: list[str] = []
    for ex in fewshot_items or []:
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(ex["choices"]))
        blocks.append(f"Question: {ex['question']}\n{opts}\nAnswer: {ex['answer_letter']}")
    cur_opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    blocks.append(f"Question: {question}\n{cur_opts}\nAnswer:")
    return "\n\n".join(blocks)


def evaluate_mc_loglik_hf(
    model_name_or_path: str,
    model_revision: str,
    manifest_path: Path,
    output_path: Path,
    fewshot_dev_path: Path | None = None,
    split_name: str = "validation",
    adapter_dir: Path | None = None,
    normalize_by_length: bool = True,
    allow_confirmatory_test: bool = False,
    frozen_config_hash: str | None = None,
) -> dict[str, Any]:
    """Evaluate MMLU multiple-choice accuracy via conditional log-likelihood (non-generative)."""
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash)
    records = load_jsonl(manifest_path)
    fewshot_map = json.loads(fewshot_dev_path.read_text(encoding="utf-8")) if fewshot_dev_path else {}

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=model_revision)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, revision=model_revision, dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    adapter_hash = None
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir).to(device)
        w = adapter_dir / "adapter_model.safetensors"
        adapter_hash = sha256_file(w) if w.exists() else "adapter_present"
    model.eval()
    cold_start_sec = time.perf_counter() - t_load0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    letters = ["A", "B", "C", "D"]
    candidate_strings = [f" {l}" for l in letters]
    single_token_candidates = all(len(tokenizer.encode(c, add_special_tokens=False)) == 1 for c in candidate_strings)

    t_eval0 = time.perf_counter()
    per_item: list[dict[str, Any]] = []
    subj_stats: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        if idx % 10 == 0:
            print(f"  [mmlu_loglik] item {idx + 1}/{len(records)}", flush=True)
        subj = str(rec.get("subject", "general"))
        prompt_text = format_mmlu_prompt(rec["question"], rec["choices"], fewshot_map.get(subj))
        res = score_multiple_choice_loglik(
            model, tokenizer, prompt_text, candidate_strings, normalize_by_length=normalize_by_length
        )
        pred_letter = letters[res["pred_idx"]]
        gold_letter = str(rec["answer_letter"]).strip().upper()
        ok = pred_letter == gold_letter
        subj_stats.setdefault(subj, []).append(1 if ok else 0)
        per_item.append(
            {
                "id": rec["id"],
                "subject": subj,
                "pred_letter": pred_letter,
                "gold_letter": gold_letter,
                "correct": ok,
                "scores": res["scores"],
            }
        )

    eval_time_sec = time.perf_counter() - t_eval0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    )
    n = len(per_item)
    n_correct = sum(1 for x in per_item if x["correct"])
    report = {
        "status": "completed",
        "task_type": "mmlu_loglik",
        "backend": "hf",
        "model_name_or_path": model_name_or_path,
        "model_revision": model_revision,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_hash": adapter_hash,
        "split": split_name,
        "single_token_candidates": single_token_candidates,
        "length_normalized": normalize_by_length,
        "n_total": n,
        "n_correct": n_correct,
        "accuracy": n_correct / n if n else 0.0,
        "per_subject_accuracy": {k: sum(v) / len(v) for k, v in subj_stats.items()},
        "cold_start_sec": cold_start_sec,
        "eval_time_sec": eval_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "results": per_item,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report
