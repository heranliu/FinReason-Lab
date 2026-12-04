"""Unified evaluation runner with strict dev/test guard, dual metrics, merge_and_unload, and partial resume."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finreason_lab.data import SYSTEM_PROMPT, load_jsonl, sha256_file
from finreason_lab.retention import compute_learning_retention, mcnemar_test, paired_bootstrap_ci
from finreason_lab.sft import _git_sha, compute_source_tree_sha256
from finreason_lab.verify import compare_answers, compare_gsm8k_answer, compare_mc_answer


def enforce_split_guard(
    split_name: str,
    allow_confirmatory_test: bool = False,
    frozen_config_hash: str | None = None,
    expected_config_hash: str | None = None,
) -> None:
    """Block accidental evaluation on test, confirmatory, or holdout splits during development."""
    low = split_name.strip().lower()
    if any(tok in low for tok in ("test", "confirmatory", "holdout")):
        if not allow_confirmatory_test or not frozen_config_hash:
            raise PermissionError(
                f"Blocked evaluation on protected split '{split_name}'. "
                "Confirmatory/holdout evaluation requires allow_confirmatory_test=True and a frozen_config_hash."
            )
        if expected_config_hash is not None and frozen_config_hash.strip().lower() != expected_config_hash.strip().lower():
            raise PermissionError(
                f"Blocked evaluation on protected split '{split_name}': frozen_config_hash "
                f"('{frozen_config_hash}') does not match expected frozen hash ('{expected_config_hash}')."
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
    system_prompt_override: str | None = None,
) -> list[str]:
    prompts: list[str] = []
    sys_prompt = SYSTEM_PROMPT if system_prompt_override is None else system_prompt_override
    prefix_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}] if sys_prompt else []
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


def inspect_thinking_boundaries(raw_output: str, truncated: bool) -> dict[str, Any]:
    """Classify `<think>...</think>` boundaries and answer placement for mechanism diagnosis."""
    text = str(raw_output or "")
    has_open = "<think>" in text
    has_close = "</think>" in text
    has_answer = "<answer>" in text.lower() and "</answer>" in text.lower()
    if has_close:
        after = text.split("</think>", 1)[1]
        before = text.split("</think>", 1)[0]
        answer_after_think = "<answer>" in after.lower()
        answer_only_inside_think = (not answer_after_think) and ("<answer>" in before.lower())
        truncated_inside_think = False
    else:
        answer_after_think = (not has_open) and has_answer
        answer_only_inside_think = has_open and has_answer
        truncated_inside_think = bool(truncated and (has_open or not has_answer))
    return {
        "has_think_open": has_open,
        "has_think_close": has_close,
        "truncated_inside_think": truncated_inside_think,
        "answer_after_think": answer_after_think,
        "answer_only_inside_think": answer_only_inside_think,
    }


def _score_record(task_type: str, raw_output: str, rec: dict[str, Any]):
    if task_type == "finqa":
        return compare_answers(raw_output, rec["gold_answer"], rec.get("gold_exe_ans"))
    if task_type == "gsm8k":
        return compare_gsm8k_answer(raw_output, float(rec["gold_number"]))
    if task_type == "finesse_mc":
        return compare_mc_answer(raw_output, str(rec["gold_answer"]))
    raise ValueError(f"Unsupported generative eval task_type: {task_type}")


def _aggregate_dual_metrics(per_item: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(per_item)
    n_strict = sum(1 for x in per_item if x.get("strict_correct", x.get("correct", False)))
    n_sem = sum(1 for x in per_item if x.get("semantic_correct", x.get("correct", False)))
    n_fmt = sum(1 for x in per_item if x.get("format_compliant", x.get("parse_status") == "ok"))
    n_trunc = sum(1 for x in per_item if x.get("truncated", False))
    n_ambig = sum(1 for x in per_item if x.get("semantic_status") == "ambiguous")
    strict_breakdown = dict(Counter(str(x.get("strict_status", x.get("parse_status", "unknown"))) for x in per_item))
    sem_breakdown = dict(Counter(str(x.get("semantic_status", "unknown")) for x in per_item))
    sem_sources = dict(
        Counter(str(x.get("semantic_source")) for x in per_item if x.get("semantic_status") == "ok" and x.get("semantic_source"))
    )
    return {
        "n_total": n,
        "n_correct": n_strict,
        "accuracy": n_strict / n if n else 0.0,
        "n_strict_correct": n_strict,
        "strict_accuracy": n_strict / n if n else 0.0,
        "n_semantic_correct": n_sem,
        "semantic_accuracy": n_sem / n if n else 0.0,
        "n_format_compliant": n_fmt,
        "format_compliance_rate": n_fmt / n if n else 0.0,
        "parse_failure_rate": (n - n_fmt) / n if n else 0.0,
        "truncation_rate": n_trunc / n if n else 0.0,
        "ambiguous_rate": n_ambig / n if n else 0.0,
        "strict_parse_breakdown": strict_breakdown,
        "semantic_parse_breakdown": sem_breakdown,
        "semantic_source_breakdown": sem_sources,
    }


def _partial_eval_path(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.name}.partial.jsonl"


def _load_partial_eval_items(partial_path: Path, expected_keys: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Load compatible cached items from an interrupted `.partial.jsonl` evaluation run."""
    if not partial_path.exists():
        return {}
    resumed: dict[str, dict[str, Any]] = {}
    for line in partial_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = str(row.get("id", ""))
        if rid and rid in expected_keys and row.get("cache_key") == expected_keys[rid]:
            resumed[rid] = row
    return resumed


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
    expected_config_hash: str | None = None,
    dataset_revision: str = "stage0",
    merge_adapter: bool = False,
    resume: bool = True,
    system_prompt_override: str | None = None,
) -> dict[str, Any]:
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash, expected_config_hash)
    records = load_jsonl(manifest_path)
    fewshot_exemplars = json.loads(fewshot_exemplars_path.read_text(encoding="utf-8")) if fewshot_exemplars_path else None

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    adapter_hash = None
    if adapter_dir is not None:
        w = adapter_dir / "adapter_model.safetensors"
        if not w.exists():
            w = adapter_dir / "adapter_model.bin"
        adapter_hash = sha256_file(w) if w.exists() else "adapter_present"

    prompts = _render_prompts(
        tokenizer,
        records,
        enable_thinking=enable_thinking,
        fewshot_exemplars=fewshot_exemplars,
        system_prompt_override=system_prompt_override,
    )
    gen_cfg = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": 0.0 if not do_sample else 0.6,
        "fewshot": len(fewshot_exemplars) if fewshot_exemplars else 0,
        "merge_adapter": bool(merge_adapter and adapter_dir is not None),
    }

    expected_keys = {
        rec["id"]: build_cache_key(
            model_revision,
            adapter_hash,
            prompts[idx],
            enable_thinking,
            gen_cfg,
            "hf",
            torch.__version__,
            dataset_revision,
        )
        for idx, rec in enumerate(records)
    }

    partial_path = _partial_eval_path(output_path)
    resumed_map = _load_partial_eval_items(partial_path, expected_keys) if resume else {}
    pending_indices = [idx for idx, rec in enumerate(records) if rec["id"] not in resumed_map]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    cold_start_sec = 0.0
    peak_vram_mb = 0.0
    items_by_id: dict[str, dict[str, Any]] = dict(resumed_map)

    if pending_indices:
        t_load0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, revision=model_revision, dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
        if adapter_dir is not None:
            peft_m = PeftModel.from_pretrained(model, adapter_dir).to(device)
            if merge_adapter:
                model = peft_m.merge_and_unload()
            else:
                model = peft_m
        model.eval()
        cold_start_sec = time.perf_counter() - t_load0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with partial_path.open("a" if (resume and resumed_map) else "w", encoding="utf-8", newline="\n") as pf:
            total_batches = (len(pending_indices) + batch_size - 1) // batch_size
            for b_i in range(0, len(pending_indices), batch_size):
                batch_idx_slice = pending_indices[b_i : b_i + batch_size]
                batch_recs = [records[idx] for idx in batch_idx_slice]
                batch_prompts = [prompts[idx] for idx in batch_idx_slice]
                print(
                    f"  [{task_type}] batch {b_i // batch_size + 1}/{total_batches} "
                    f"(resumed={len(resumed_map)}/{len(records)})",
                    flush=True,
                )
                enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=False).to(device)
                input_len = enc["input_ids"].shape[1]
                prefill_toks = int(enc["attention_mask"].sum().item())

                t_b0 = time.perf_counter()
                with torch.no_grad():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                batch_gen_sec = time.perf_counter() - t_b0
                per_item_gen_sec = batch_gen_sec / max(1, len(batch_recs))
                per_item_prefill = prefill_toks / max(1, len(batch_recs))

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
                    raw_output = tokenizer.decode(gen_slice, skip_special_tokens=True)
                    verdict = _score_record(task_type, raw_output, rec)

                    item_row = {
                        "id": rec["id"],
                        "doc_id": rec.get("doc_id") or rec.get("subset"),
                        "cache_key": expected_keys[rec["id"]],
                        "raw_output": raw_output,
                        "gen_tokens": gen_len,
                        "truncated": truncated,
                        "prefill_tokens": per_item_prefill,
                        "item_gen_sec": per_item_gen_sec,
                        "correct": verdict.strict_correct,
                        "strict_correct": verdict.strict_correct,
                        "semantic_correct": verdict.semantic_correct,
                        "format_compliant": verdict.format_compliant,
                        "parse_status": verdict.strict_status,
                        "strict_status": verdict.strict_status,
                        "semantic_status": verdict.semantic_status,
                        "semantic_source": verdict.semantic_source,
                        "pred_raw": verdict.pred_raw,
                        "semantic_pred_raw": verdict.semantic_pred_raw,
                        "gold_answer": rec["gold_answer"],
                        "reason": verdict.reason,
                        "semantic_reason": verdict.semantic_reason,
                    }
                    items_by_id[rec["id"]] = item_row
                    pf.write(json.dumps(item_row, ensure_ascii=False) + "\n")
                pf.flush()

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    per_item = [items_by_id[rec["id"]] for rec in records]
    total_prefill_tokens = int(round(sum(float(x.get("prefill_tokens", 0.0)) for x in per_item)))
    total_gen_tokens = sum(int(x["gen_tokens"]) for x in per_item)
    gen_time_sec = sum(float(x.get("item_gen_sec", 0.0)) for x in per_item)
    agg = _aggregate_dual_metrics(per_item)

    report = {
        "status": "completed",
        "task_type": task_type,
        "backend": "hf",
        "git_sha": _git_sha(),
        "source_tree_sha256": compute_source_tree_sha256(),
        "model_name_or_path": model_name_or_path,
        "model_revision": model_revision,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_hash": adapter_hash,
        "adapter_merged": bool(merge_adapter and adapter_dir is not None),
        "resumed_items": len(resumed_map),
        "split": split_name,
        "allow_confirmatory_test": bool(allow_confirmatory_test),
        "frozen_config_hash": frozen_config_hash,
        "expected_config_hash": expected_config_hash,
        "enable_thinking": enable_thinking,
        "generation_config": gen_cfg,
        **agg,
        "cold_start_sec": cold_start_sec,
        "gen_time_sec": gen_time_sec,
        "total_prefill_tokens": total_prefill_tokens,
        "total_gen_tokens": total_gen_tokens,
        "gen_tokens_per_sec": total_gen_tokens / max(gen_time_sec, 1e-6),
        "examples_per_hour": (len(per_item) / max(gen_time_sec, 1e-6)) * 3600.0,
        "peak_vram_mb": peak_vram_mb,
        "results": per_item,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if partial_path.exists():
        partial_path.unlink()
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
    expected_config_hash: str | None = None,
    dataset_revision: str = "stage0",
) -> dict[str, Any]:
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash, expected_config_hash)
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
                "correct": verdict.strict_correct,
                "strict_correct": verdict.strict_correct,
                "semantic_correct": verdict.semantic_correct,
                "format_compliant": verdict.format_compliant,
                "parse_status": verdict.strict_status,
                "strict_status": verdict.strict_status,
                "semantic_status": verdict.semantic_status,
                "semantic_source": verdict.semantic_source,
                "pred_raw": verdict.pred_raw,
                "semantic_pred_raw": verdict.semantic_pred_raw,
                "gold_answer": rec["gold_answer"],
                "reason": verdict.reason,
                "semantic_reason": verdict.semantic_reason,
            }
        )

    agg = _aggregate_dual_metrics(per_item)
    report = {
        "status": "completed",
        "task_type": task_type,
        "backend": "vllm",
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "git_sha": _git_sha(),
        "source_tree_sha256": compute_source_tree_sha256(),
        "model_name_or_path": model_name_or_path,
        "model_revision": model_revision,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_hash": adapter_hash,
        "split": split_name,
        "allow_confirmatory_test": bool(allow_confirmatory_test),
        "frozen_config_hash": frozen_config_hash,
        "expected_config_hash": expected_config_hash,
        "enable_thinking": enable_thinking,
        "generation_config": gen_cfg,
        **agg,
        "cold_start_sec": cold_start_sec,
        "gen_time_sec": gen_time_sec,
        "total_gen_tokens": total_gen_tokens,
        "gen_tokens_per_sec": total_gen_tokens / max(gen_time_sec, 1e-6),
        "examples_per_hour": (len(per_item) / max(gen_time_sec, 1e-6)) * 3600.0,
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


def benchmark_adapter_merge_hf(
    model_name_or_path: str,
    model_revision: str,
    manifest_path: Path,
    adapter_dir: Path,
    output_dir: Path,
    task_type: str = "finqa",
    split_name: str = "dev",
    max_new_tokens: int = 512,
    batch_size: int = 8,
    allow_confirmatory_test: bool = False,
    frozen_config_hash: str | None = None,
) -> dict[str, Any]:
    """Compare unmerged PEFT vs isolated `merge_and_unload()` on logits, answers, throughput, and VRAM."""
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash)
    output_dir.mkdir(parents=True, exist_ok=True)
    w_file = adapter_dir / "adapter_model.safetensors"
    if not w_file.exists():
        w_file = adapter_dir / "adapter_model.bin"
    hash_before = sha256_file(w_file) if w_file.exists() else None

    records = load_jsonl(manifest_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    probe_prompt = _render_prompts(tokenizer, records[:2], enable_thinking=False)
    enc = tokenizer(probe_prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    def _probe_logits(merged: bool) -> torch.Tensor:
        base = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, revision=model_revision, dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
        m = PeftModel.from_pretrained(base, adapter_dir).to(device)
        if merged:
            m = m.merge_and_unload()
        m.eval()
        with torch.no_grad():
            logits = m(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                use_cache=False,
            ).logits.detach().cpu()
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return logits

    logits_unmerged = _probe_logits(merged=False)
    logits_merged = _probe_logits(merged=True)
    logit_diff = (logits_unmerged.float() - logits_merged.float()).abs()

    unmerged_rep = _run_generative_eval_hf(
        task_type=task_type,
        model_name_or_path=model_name_or_path,
        model_revision=model_revision,
        manifest_path=manifest_path,
        output_path=output_dir / "unmerged_eval.json",
        split_name=split_name,
        adapter_dir=adapter_dir,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        merge_adapter=False,
        allow_confirmatory_test=allow_confirmatory_test,
        frozen_config_hash=frozen_config_hash,
        resume=False,
    )
    merged_rep = _run_generative_eval_hf(
        task_type=task_type,
        model_name_or_path=model_name_or_path,
        model_revision=model_revision,
        manifest_path=manifest_path,
        output_path=output_dir / "merged_eval.json",
        split_name=split_name,
        adapter_dir=adapter_dir,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        merge_adapter=True,
        allow_confirmatory_test=allow_confirmatory_test,
        frozen_config_hash=frozen_config_hash,
        resume=False,
    )
    hash_after = sha256_file(w_file) if w_file.exists() else None

    u_map = {r["id"]: r for r in unmerged_rep["results"]}
    m_map = {r["id"]: r for r in merged_rep["results"]}
    common = sorted(set(u_map) & set(m_map))
    n = len(common)
    speedup = merged_rep["gen_tokens_per_sec"] / max(unmerged_rep["gen_tokens_per_sec"], 1e-6)

    summary = {
        "manifest": str(manifest_path),
        "n_items": n,
        "adapter_dir": str(adapter_dir),
        "adapter_sha256_before": hash_before,
        "adapter_sha256_after": hash_after,
        "adapter_unchanged": hash_before == hash_after,
        "max_logit_diff": float(logit_diff.max().item()),
        "mean_logit_diff": float(logit_diff.mean().item()),
        "exact_text_match_rate": sum(1 for k in common if u_map[k]["raw_output"] == m_map[k]["raw_output"]) / max(1, n),
        "strict_verdict_agreement_rate": sum(1 for k in common if u_map[k]["strict_correct"] == m_map[k]["strict_correct"]) / max(1, n),
        "semantic_verdict_agreement_rate": sum(1 for k in common if u_map[k]["semantic_correct"] == m_map[k]["semantic_correct"]) / max(1, n),
        "unmerged_strict_accuracy": unmerged_rep["strict_accuracy"],
        "merged_strict_accuracy": merged_rep["strict_accuracy"],
        "unmerged_semantic_accuracy": unmerged_rep["semantic_accuracy"],
        "merged_semantic_accuracy": merged_rep["semantic_accuracy"],
        "unmerged_gen_time_sec": unmerged_rep["gen_time_sec"],
        "merged_gen_time_sec": merged_rep["gen_time_sec"],
        "unmerged_tokens_per_sec": unmerged_rep["gen_tokens_per_sec"],
        "merged_tokens_per_sec": merged_rep["gen_tokens_per_sec"],
        "speedup_ratio": speedup,
        "unmerged_peak_vram_mb": unmerged_rep["peak_vram_mb"],
        "merged_peak_vram_mb": merged_rep["peak_vram_mb"],
    }
    (output_dir / "merge_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def rescore_saved_report(
    saved_report_path: Path,
    manifest_path: Path,
    task_type: str,
    output_path: Path,
) -> dict[str, Any]:
    """Zero-GPU rescore of an existing evaluation report without modifying original raw predictions."""
    orig = json.loads(saved_report_path.read_text(encoding="utf-8"))
    manifest_map: dict[str, dict[str, Any]] = {}
    if task_type == "finqa":
        raw_dev = Path("data/raw/finqa/dev.json")
        if raw_dev.exists():
            for row in json.loads(raw_dev.read_text(encoding="utf-8")):
                qa = row.get("qa", {}) or {}
                manifest_map[str(row["id"])] = {
                    "id": str(row["id"]),
                    "gold_answer": qa.get("answer", ""),
                    "gold_exe_ans": qa.get("exe_ans"),
                }
    manifest_map.update({r["id"]: r for r in load_jsonl(manifest_path)})

    rescored_items: list[dict[str, Any]] = []
    for item in orig.get("results", []):
        rid = item["id"]
        ref = manifest_map.get(rid, item)
        verdict = _score_record(task_type, item["raw_output"], ref)
        rescored_items.append(
            {
                **item,
                "legacy_correct": bool(item.get("correct", False)),
                "legacy_parse_status": item.get("parse_status"),
                "correct": verdict.strict_correct,
                "strict_correct": verdict.strict_correct,
                "semantic_correct": verdict.semantic_correct,
                "format_compliant": verdict.format_compliant,
                "parse_status": verdict.strict_status,
                "strict_status": verdict.strict_status,
                "semantic_status": verdict.semantic_status,
                "semantic_source": verdict.semantic_source,
                "pred_raw": verdict.pred_raw,
                "semantic_pred_raw": verdict.semantic_pred_raw,
                "reason": verdict.reason,
                "semantic_reason": verdict.semantic_reason,
            }
        )

    agg = _aggregate_dual_metrics(rescored_items)
    n = agg["n_total"]
    legacy_acc = sum(1 for x in rescored_items if x["legacy_correct"]) / n if n else 0.0
    rescored = {
        "status": "rescored_zero_gpu",
        "source_report": str(saved_report_path),
        "task_type": task_type,
        "split": orig.get("split"),
        "adapter_dir": orig.get("adapter_dir"),
        "enable_thinking": orig.get("enable_thinking", False),
        "legacy_accuracy": legacy_acc,
        **agg,
        "gen_time_sec": orig.get("gen_time_sec"),
        "gen_tokens_per_sec": orig.get("gen_tokens_per_sec"),
        "results": rescored_items,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rescored, indent=2, ensure_ascii=False), encoding="utf-8")
    return rescored


def rescore_stage0_outputs(output_dir: Path = Path("reports/stage0/rescored")) -> dict[str, Any]:
    """Re-score saved Stage 0 baseline and smoke D2 predictions under legacy vs strict vs semantic rules."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("base_finqa", "finqa", Path("reports/stage0/baseline_dev.json"), Path("data/manifests/stage0/finqa_stage0_dev_50.jsonl")),
        ("smoke_finqa", "finqa", Path("experiments/stage0_smoke_d2_seed42/dev_eval_hf.json"), Path("data/manifests/stage0/finqa_stage0_dev_50.jsonl")),
        ("base_gsm8k", "gsm8k", Path("reports/stage0/baseline_gsm8k_dev_30.json"), Path("data/manifests/stage0/gsm8k_stage0_dev_30.jsonl")),
        ("smoke_gsm8k", "gsm8k", Path("experiments/stage0_smoke_d2_seed42/gsm8k_dev_30_hf.json"), Path("data/manifests/stage0/gsm8k_stage0_dev_30.jsonl")),
        ("base_finesse", "finesse_mc", Path("reports/stage0/baseline_finesse_dev_30.json"), Path("data/manifests/stage0/finesse_clean_dev_30.jsonl")),
        ("smoke_finesse", "finesse_mc", Path("experiments/stage0_smoke_d2_seed42/finesse_dev_30_hf.json"), Path("data/manifests/stage0/finesse_clean_dev_30.jsonl")),
    ]

    rescored_reports: dict[str, dict[str, Any]] = {}
    summaries: dict[str, Any] = {}
    for key, ttype, src_path, man_path in specs:
        if not src_path.exists():
            continue
        rep = rescore_saved_report(src_path, man_path, ttype, output_dir / f"{key}.json")
        rescored_reports[key] = rep
        summaries[key] = {
            "source": str(src_path),
            "n_total": rep["n_total"],
            "legacy_accuracy": round(rep["legacy_accuracy"], 4),
            "strict_accuracy": round(rep["strict_accuracy"], 4),
            "semantic_accuracy": round(rep["semantic_accuracy"], 4),
            "format_compliance_rate": round(rep["format_compliance_rate"], 4),
            "truncation_rate": round(rep["truncation_rate"], 4),
            "ambiguous_rate": round(rep["ambiguous_rate"], 4),
            "strict_parse_breakdown": rep["strict_parse_breakdown"],
            "semantic_parse_breakdown": rep["semantic_parse_breakdown"],
            "semantic_source_breakdown": rep["semantic_source_breakdown"],
        }

    def _matrix_pair(base_key: str, tr_key: str, mode: str) -> dict[str, Any]:
        b_map = {x["id"]: x for x in rescored_reports[base_key]["results"]}
        t_map = {x["id"]: x for x in rescored_reports[tr_key]["results"]}
        ids = sorted(set(b_map) & set(t_map))
        field = {"legacy": "legacy_correct", "strict": "strict_correct", "semantic": "semantic_correct"}[mode]
        c0 = [bool(b_map[i][field]) for i in ids]
        c1 = [bool(t_map[i][field]) for i in ids]
        docs = [str(b_map[i].get("doc_id") or i) for i in ids]
        m = compute_learning_retention(c0, c1)
        cis = paired_bootstrap_ci(c0, c1, cluster_ids=docs)
        mc = mcnemar_test(m.n10, m.n01)
        return {"metrics": m.to_dict(), "bootstrap_ci": cis, "mcnemar": mc}

    matrices = {
        domain: {mode: _matrix_pair(f"base_{domain}", f"smoke_{domain}", mode) for mode in ("legacy", "strict", "semantic")}
        for domain in ("finqa", "gsm8k", "finesse")
        if f"base_{domain}" in rescored_reports and f"smoke_{domain}" in rescored_reports
    }

    summary_payload = {
        "protocol_note": "Zero-GPU rescore; original Stage 0 raw prediction JSONs remain untouched.",
        "reports": summaries,
        "learning_forgetting_matrices": matrices,
    }
    Path("reports/stage0/stage0_rescore_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary_payload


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
    """Score multiple-choice options by conditional log-likelihood (MMLU protocol)."""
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
    expected_config_hash: str | None = None,
    merge_adapter: bool = False,
) -> dict[str, Any]:
    """Evaluate MMLU multiple-choice accuracy via conditional log-likelihood (non-generative)."""
    enforce_split_guard(split_name, allow_confirmatory_test, frozen_config_hash, expected_config_hash)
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
        w = adapter_dir / "adapter_model.safetensors"
        adapter_hash = sha256_file(w) if w.exists() else "adapter_present"
        peft_m = PeftModel.from_pretrained(model, adapter_dir).to(device)
        model = peft_m.merge_and_unload() if merge_adapter else peft_m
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
        "git_sha": _git_sha(),
        "source_tree_sha256": compute_source_tree_sha256(),
        "model_name_or_path": model_name_or_path,
        "model_revision": model_revision,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_hash": adapter_hash,
        "adapter_merged": bool(merge_adapter and adapter_dir is not None),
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
