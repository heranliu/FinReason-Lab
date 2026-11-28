"""FinQA data loading, Oracle/Context formatting, Qwen3 non-thinking masking, and Stage 0 manifest/audit tools."""

from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from finreason_lab.verify import program_to_d2_trace, format_gold_answer_tag

SYSTEM_PROMPT = (
    "You are a careful financial reasoning assistant. "
    "Solve the problem using only the provided financial evidence, and wrap the final answer in <answer>...</answer>."
)

USER_INSTRUCTION_D1 = (
    "Answer the financial question based on the provided evidence. "
    "Output only the final answer wrapped in <answer>...</answer>."
)

USER_INSTRUCTION_D2 = (
    "Solve the financial question based on the provided evidence. "
    "Show concise calculation steps, then output the final answer wrapped in <answer>...</answer>."
)

# Shared instruction used for paired D1/D2/KD comparisons so inputs are 100% identical!
PAIRED_USER_INSTRUCTION = (
    "Use the provided financial evidence to answer the question. "
    "Provide the final answer inside <answer>...</answer>."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def download_finqa_raw(raw_dir: Path, revision: str) -> dict[str, Path]:
    """Download FinQA train.json, dev.json, LICENSE, and official evaluate.py at pinned commit.

    Note: Does NOT download test.json during Stage 0 preparation to enforce strict test isolation.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/czyssrs/FinQA/{revision}"
    targets = {
        "train": (f"{base}/dataset/train.json", raw_dir / "train.json"),
        "dev": (f"{base}/dataset/dev.json", raw_dir / "dev.json"),
        "license": (f"{base}/LICENSE", raw_dir / "LICENSE"),
        "official_evaluate": (f"{base}/code/evaluate/evaluate.py", raw_dir / "official_evaluate.py"),
    }
    out: dict[str, Path] = {}
    for key, (url, dst) in targets.items():
        if not dst.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "FinReason-Lab/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dst.write_bytes(resp.read())
        out[key] = dst
    return out


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _sort_gold_ind_key(key: str) -> tuple[int, int, str]:
    if key.startswith("table_"):
        try:
            return (0, int(key.split("_", 1)[1]), key)
        except ValueError:
            return (0, 999999, key)
    if key.startswith("text_"):
        try:
            return (1, int(key.split("_", 1)[1]), key)
        except ValueError:
            return (1, 999999, key)
    return (2, 999999, key)


def format_table_markdown(table: list[list[str]]) -> str:
    if not table:
        return "(empty table)"
    lines: list[str] = []
    for idx, row in enumerate(table):
        cells = [str(c).strip() for c in row]
        lines.append("| " + " | ".join(cells) + " |")
        if idx == 0:
            lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
    return "\n".join(lines)


def format_oracle_evidence(record: dict[str, Any]) -> str:
    """Deterministically format FinQA supporting evidence from `gold_inds` without gold leakage."""
    qa = record.get("qa", {})
    gold_inds: dict[str, str] = qa.get("gold_inds", {}) or {}
    table_lines: list[str] = []
    text_lines: list[str] = []

    for key in sorted(gold_inds.keys(), key=_sort_gold_ind_key):
        val = str(gold_inds[key]).strip()
        if key.startswith("table_"):
            table_lines.append(f"- [{key}] {val}")
        else:
            text_lines.append(f"- [{key}] {val}")

    parts: list[str] = []
    if table_lines:
        parts.append("Supporting Table Rows:\n" + "\n".join(table_lines))
    if text_lines:
        parts.append("Supporting Text:\n" + "\n".join(text_lines))
    if not parts:
        # Fallback when gold_inds is empty in rare records: include table only (never gold program/answer)
        parts.append("Table:\n" + format_table_markdown(record.get("table", [])))

    question = str(qa.get("question", "")).strip()
    evidence_block = "\n\n".join(parts)
    prompt = f"{PAIRED_USER_INSTRUCTION}\n\nEvidence:\n{evidence_block}\n\nQuestion: {question}"

    # Guardrail check: gold program must never appear in prompt
    gold_prog = str(qa.get("program", "")).strip()
    if gold_prog and gold_prog in prompt:
        raise ValueError(f"Gold program leaked into Oracle prompt for id={record.get('id')}")
    return prompt


def format_context_evidence(record: dict[str, Any]) -> str:
    """Format full pre_text, table, and post_text WITHOUT using gold_inds."""
    qa = record.get("qa", {})
    pre_text = "\n".join(str(s).strip() for s in record.get("pre_text", []) if str(s).strip())
    table_md = format_table_markdown(record.get("table", []))
    post_text = "\n".join(str(s).strip() for s in record.get("post_text", []) if str(s).strip())
    question = str(qa.get("question", "")).strip()

    sections: list[str] = [PAIRED_USER_INSTRUCTION]
    if pre_text:
        sections.append(f"Pre-table Context:\n{pre_text}")
    sections.append(f"Table:\n{table_md}")
    if post_text:
        sections.append(f"Post-table Context:\n{post_text}")
    sections.append(f"Question: {question}")
    return "\n\n".join(sections)


def extract_doc_key(record_id: str) -> str:
    """Extract FinQA document/filing prefix (e.g., 'ADI/2009/page_49.pdf' from 'ADI/2009/page_49.pdf-1')."""
    if "-" in record_id:
        return record_id.rsplit("-", 1)[0]
    return record_id


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", q.lower())).strip()


def build_non_thinking_prompt(tokenizer: Any, user_prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Render Qwen3 non-thinking chat prompt ending with `<|im_start|>assistant\n<think>\n\n</think>\n\n`."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_non_thinking_example(
    tokenizer: Any,
    user_prompt: str,
    assistant_target: str,
    max_length: int = 2048,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Tokenize and construct exact causal SFT labels where prompt + empty <think> prefix are masked (-100)."""
    prompt_text = build_non_thinking_prompt(tokenizer, user_prompt=user_prompt, system_prompt=system_prompt)
    eos = tokenizer.eos_token or ""
    full_text = prompt_text + assistant_target + eos

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    # Verify strict prefix alignment; if BPE merges across prompt/target boundary, tokenize target separately
    if len(full_ids) < len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = tokenizer.encode(assistant_target + eos, add_special_tokens=False)
        input_ids = prompt_ids + target_ids
        prompt_len = len(prompt_ids)
    else:
        input_ids = full_ids
        prompt_len = len(prompt_ids)

    raw_total_len = len(input_ids)
    truncated = raw_total_len > max_length
    if truncated:
        input_ids = input_ids[:max_length]

    labels = [-100] * min(prompt_len, len(input_ids)) + input_ids[min(prompt_len, len(input_ids)) :]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_tokens": prompt_len,
        "supervised_tokens": sum(1 for x in labels if x != -100),
        "raw_total_tokens": raw_total_len,
        "truncated": truncated,
    }


def check_evidence_survival(
    tokenizer: Any,
    prompt_text: str,
    gold_inds: dict[str, str],
    max_input_tokens: int,
) -> dict[str, Any]:
    """Check whether prompt exceeds `max_input_tokens` and whether gold snippets survive left truncation."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    total_len = len(prompt_ids)
    if total_len <= max_input_tokens:
        return {
            "total_tokens": total_len,
            "truncated": False,
            "all_gold_snippets_survived": True,
            "missing_keys": [],
        }

    kept_text = tokenizer.decode(prompt_ids[:max_input_tokens], skip_special_tokens=False)
    missing: list[str] = []
    for k, v in (gold_inds or {}).items():
        snippet = str(v).strip()
        # Check whether the core text snippet (normalized whitespace) appears in kept prefix
        norm_snippet = re.sub(r"\s+", " ", snippet)
        norm_kept = re.sub(r"\s+", " ", kept_text)
        if norm_snippet and norm_snippet[:80] not in norm_kept:
            missing.append(k)
    return {
        "total_tokens": total_len,
        "truncated": True,
        "all_gold_snippets_survived": len(missing) == 0,
        "missing_keys": missing,
    }


def _record_stratum(rec: dict[str, Any], step_count: int) -> str:
    ans = str(rec.get("qa", {}).get("answer", "")).strip().lower()
    if ans in {"yes", "no"}:
        ans_type = "bool"
    elif "%" in ans:
        ans_type = "percent"
    else:
        ans_type = "scalar"
    step_bin = "1step" if step_count <= 1 else ("2step" if step_count == 2 else "3plus")
    return f"{ans_type}_{step_bin}"


def _stratified_sample(
    items: list[dict[str, Any]],
    k: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        buckets.setdefault(item["stratum"], []).append(item)
    for b in buckets.values():
        rng.shuffle(b)

    total = len(items)
    selected: list[dict[str, Any]] = []
    leftover: list[dict[str, Any]] = []
    for s_key in sorted(buckets.keys()):
        b = buckets[s_key]
        take = max(1, round(k * len(b) / total)) if k >= len(buckets) else 0
        take = min(take, len(b))
        selected.extend(b[:take])
        leftover.extend(b[take:])

    rng.shuffle(leftover)
    if len(selected) < k:
        selected.extend(leftover[: k - len(selected)])
    elif len(selected) > k:
        rng.shuffle(selected)
        selected = selected[:k]
    return selected


def prepare_stage0_finqa(
    raw_dir: Path,
    manifest_dir: Path,
    finqa_revision: str,
    tokenizer: Any | None = None,
    stage0_train_size: int = 100,
    stage0_dev_size: int = 50,
    stage1_pool_size: int = 1000,
    rl_reserved_size: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Download/audit FinQA train+dev, verify programs, freeze paired D1/D2 manifests & token stats."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    paths = download_finqa_raw(raw_dir, finqa_revision)

    train_raw: list[dict[str, Any]] = load_json(paths["train"])
    dev_raw: list[dict[str, Any]] = load_json(paths["dev"])

    def _audit_split(records: list[dict[str, Any]], split_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        valid_items: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        seen_q_doc: set[tuple[str, str]] = set()
        dup_count = 0
        unit_counts: Counter[str] = Counter()
        doc_ids: set[str] = set()

        for rec in records:
            rid = str(rec.get("id", ""))
            doc_key = extract_doc_key(rid)
            doc_ids.add(doc_key)
            qa = rec.get("qa", {}) or {}
            q_text = str(qa.get("question", "")).strip()
            ans = qa.get("answer", "")
            exe_ans = qa.get("exe_ans", None)
            prog = str(qa.get("program", "")).strip()
            table = rec.get("table", [])
            gold_inds = qa.get("gold_inds", {}) or {}

            q_doc = (doc_key, normalize_question(q_text))
            if q_doc in seen_q_doc:
                dup_count += 1
            seen_q_doc.add(q_doc)

            ans_s = str(ans).strip().lower()
            if ans_s in {"yes", "no"}:
                unit_counts["boolean"] += 1
            elif "%" in ans_s:
                unit_counts["percent"] += 1
            elif "$" in ans_s:
                unit_counts["currency"] += 1
            else:
                unit_counts["scalar_other"] += 1

            d2_trace, reason = program_to_d2_trace(prog, table, ans, exe_ans)
            if d2_trace is None:
                excluded.append({"id": rid, "split": split_name, "reason": reason, "program": prog, "answer": ans})
                continue

            oracle_prompt = format_oracle_evidence(rec)
            context_prompt = format_context_evidence(rec)
            d1_target = format_gold_answer_tag(ans, exe_ans)
            step_cnt = len([line for line in d2_trace.splitlines() if line.startswith("Step ")])

            valid_items.append(
                {
                    "id": rid,
                    "doc_id": doc_key,
                    "split": split_name,
                    "question": q_text,
                    "gold_answer": str(ans),
                    "gold_exe_ans": exe_ans,
                    "gold_program": prog,
                    "gold_inds": gold_inds,
                    "oracle_prompt": oracle_prompt,
                    "context_prompt": context_prompt,
                    "d1_target": d1_target,
                    "d2_target": d2_trace,
                    "step_count": step_cnt,
                    "stratum": _record_stratum(rec, step_cnt),
                }
            )

        summary = {
            "total_records": len(records),
            "unique_docs": len(doc_ids),
            "within_split_question_doc_duplicates": dup_count,
            "verified_valid_count": len(valid_items),
            "excluded_count": len(excluded),
            "verification_rate": len(valid_items) / len(records) if records else 0.0,
            "unit_breakdown": dict(unit_counts),
            "exclusion_reasons": dict(Counter(e["reason"].split(":")[0] for e in excluded)),
        }
        return valid_items, excluded, summary

    train_valid, train_excl, train_audit = _audit_split(train_raw, "train")
    dev_valid, dev_excl, dev_audit = _audit_split(dev_raw, "dev")

    # Check train-dev overlap by doc_id and normalized question
    train_docs = {extract_doc_key(str(r["id"])) for r in train_raw if r.get("id")}
    dev_docs = {extract_doc_key(str(r["id"])) for r in dev_raw if r.get("id")}
    train_qs = {normalize_question(str(r.get("qa", {}).get("question", ""))) for r in train_raw}
    dev_qs = {normalize_question(str(r.get("qa", {}).get("question", ""))) for r in dev_raw}

    # Stratified sample: reserve 300 RL candidates first (disjoint from Stage 0 & Stage 1 SFT pool)
    rng = random.Random(seed)
    train_pool_shuffled = list(train_valid)
    rng.shuffle(train_pool_shuffled)

    rl_reserved = _stratified_sample(train_pool_shuffled, rl_reserved_size, seed=seed + 101)
    rl_ids = {x["id"] for x in rl_reserved}
    sft_candidates = [x for x in train_pool_shuffled if x["id"] not in rl_ids]

    stage1_pool = _stratified_sample(sft_candidates, stage1_pool_size, seed=seed)
    stage0_train = _stratified_sample(stage1_pool, stage0_train_size, seed=seed)
    stage0_dev = _stratified_sample(dev_valid, stage0_dev_size, seed=seed)

    def _to_sft_row(item: dict[str, Any], fmt: str) -> dict[str, Any]:
        return {
            "id": item["id"],
            "doc_id": item["doc_id"],
            "format": fmt,
            "prompt": item["oracle_prompt"],
            "target": item["d1_target"] if fmt == "D1" else item["d2_target"],
            "gold_answer": item["gold_answer"],
            "gold_exe_ans": item["gold_exe_ans"],
            "step_count": item["step_count"],
            "stratum": item["stratum"],
        }

    def _to_eval_row(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item["id"],
            "doc_id": item["doc_id"],
            "prompt": item["oracle_prompt"],
            "context_prompt": item["context_prompt"],
            "gold_answer": item["gold_answer"],
            "gold_exe_ans": item["gold_exe_ans"],
            "gold_program": item["gold_program"],
            "gold_inds": item["gold_inds"],
            "step_count": item["step_count"],
            "stratum": item["stratum"],
        }

    d1_train_path = manifest_dir / "finqa_stage0_train_100_d1.jsonl"
    d2_train_path = manifest_dir / "finqa_stage0_train_100_d2.jsonl"
    dev_50_path = manifest_dir / "finqa_stage0_dev_50.jsonl"
    stage1_ids_path = manifest_dir / "finqa_stage1_train_1000_ids.json"
    rl_ids_path = manifest_dir / "finqa_rl_reserved_300_ids.json"
    excluded_path = manifest_dir / "finqa_excluded_samples.json"
    spot_check_path = manifest_dir / "finqa_spot_check_40.json"

    save_jsonl(d1_train_path, [_to_sft_row(x, "D1") for x in stage0_train])
    save_jsonl(d2_train_path, [_to_sft_row(x, "D2") for x in stage0_train])
    save_jsonl(dev_50_path, [_to_eval_row(x) for x in stage0_dev])

    stage1_ids_path.write_text(
        json.dumps([x["id"] for x in stage1_pool], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rl_ids_path.write_text(
        json.dumps([x["id"] for x in rl_reserved], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    excluded_path.write_text(
        json.dumps({"train": train_excl, "dev": dev_excl}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Deterministic 40-sample spot-check (25 train + 15 dev, covering valid & excluded)
    spot_samples = {
        "train_verified_20": [
            {
                "id": x["id"],
                "question": x["question"],
                "gold_answer": x["gold_answer"],
                "gold_program": x["gold_program"],
                "d2_target": x["d2_target"],
            }
            for x in stage0_train[:20]
        ],
        "dev_verified_15": [
            {
                "id": x["id"],
                "question": x["question"],
                "gold_answer": x["gold_answer"],
                "gold_program": x["gold_program"],
                "d2_target": x["d2_target"],
            }
            for x in stage0_dev[:15]
        ],
        "train_excluded_5": train_excl[:5],
    }
    spot_check_path.write_text(json.dumps(spot_samples, indent=2, ensure_ascii=False), encoding="utf-8")

    # Token length & evidence survival audit using real Qwen3-1.7B tokenizer if provided
    token_audit: dict[str, Any] = {"tokenizer_available": tokenizer is not None}
    if tokenizer is not None:
        oracle_d2_lens: list[int] = []
        oracle_d1_lens: list[int] = []
        context_prompt_lens: list[int] = []
        oracle_surv_1024 = 0
        oracle_surv_2048 = 0
        ctx_surv_1024 = 0
        ctx_surv_2048 = 0
        ctx_surv_4096 = 0

        for item in stage0_train:
            ex_d1 = build_non_thinking_example(tokenizer, item["oracle_prompt"], item["d1_target"], max_length=4096)
            ex_d2 = build_non_thinking_example(tokenizer, item["oracle_prompt"], item["d2_target"], max_length=4096)
            oracle_d1_lens.append(ex_d1["raw_total_tokens"])
            oracle_d2_lens.append(ex_d2["raw_total_tokens"])
            if ex_d2["raw_total_tokens"] <= 1024:
                oracle_surv_1024 += 1
            if ex_d2["raw_total_tokens"] <= 2048:
                oracle_surv_2048 += 1

            c1024 = check_evidence_survival(tokenizer, item["context_prompt"], item["gold_inds"], 1024)
            c2048 = check_evidence_survival(tokenizer, item["context_prompt"], item["gold_inds"], 2048)
            c4096 = check_evidence_survival(tokenizer, item["context_prompt"], item["gold_inds"], 4096)
            context_prompt_lens.append(c2048["total_tokens"])
            if c1024["all_gold_snippets_survived"]:
                ctx_surv_1024 += 1
            if c2048["all_gold_snippets_survived"]:
                ctx_surv_2048 += 1
            if c4096["all_gold_snippets_survived"]:
                ctx_surv_4096 += 1

        def _pct_stats(arr: list[int]) -> dict[str, Any]:
            s = sorted(arr)
            n = len(s)
            return {
                "count": n,
                "min": s[0],
                "p50": s[n // 2],
                "p95": s[min(n - 1, int(0.95 * n))],
                "max": s[-1],
                "mean": sum(s) / n,
                "fit_1024": sum(1 for x in s if x <= 1024) / n,
                "fit_2048": sum(1 for x in s if x <= 2048) / n,
                "fit_4096": sum(1 for x in s if x <= 4096) / n,
            }

        token_audit.update(
            {
                "oracle_d1_total_tokens": _pct_stats(oracle_d1_lens),
                "oracle_d2_total_tokens": _pct_stats(oracle_d2_lens),
                "context_prompt_tokens": _pct_stats(context_prompt_lens),
                "oracle_d2_non_truncated_rate_1024": oracle_surv_1024 / len(stage0_train),
                "oracle_d2_non_truncated_rate_2048": oracle_surv_2048 / len(stage0_train),
                "context_evidence_survival_rate_1024": ctx_surv_1024 / len(stage0_train),
                "context_evidence_survival_rate_2048": ctx_surv_2048 / len(stage0_train),
                "context_evidence_survival_rate_4096": ctx_surv_4096 / len(stage0_train),
            }
        )

    meta = {
        "finqa_revision": finqa_revision,
        "finqa_license": "MIT",
        "verifier_protocol": "p0_v2_unit_strict",
        "official_finqa_vs_custom_rule": {
            "official_evaluate_py": "Checks symbolic AST equal_program and 5-decimal exact exe_res == gold_exe_ans after converting '%' via /100; does not extract free-text answers or handle written scale words like '$ 47.9 million'.",
            "finreason_custom_protocol": "Requires both exe_ans agreement and written gold_answer unit/magnitude consistency (percent vs pp vs ratio vs currency+scale); separates strict <answer> accuracy from semantic answer accuracy; avoids double *100 when program uses const_100.",
        },
        "seed": seed,
        "test_isolation_note": "official test.json was NOT downloaded or read during Stage 0 preparation.",
        "train_audit": train_audit,
        "dev_audit": dev_audit,
        "cross_split_overlap": {
            "shared_doc_ids_train_vs_dev": len(train_docs & dev_docs),
            "shared_normalized_questions_train_vs_dev": len(train_qs & dev_qs),
        },
        "manifests": {
            "stage0_train_100_d1": {
                "path": str(d1_train_path),
                "count": len(stage0_train),
                "sha256": sha256_file(d1_train_path),
            },
            "stage0_train_100_d2": {
                "path": str(d2_train_path),
                "count": len(stage0_train),
                "sha256": sha256_file(d2_train_path),
            },
            "stage0_dev_50": {
                "path": str(dev_50_path),
                "count": len(stage0_dev),
                "sha256": sha256_file(dev_50_path),
            },
            "stage1_train_1000_ids": {
                "path": str(stage1_ids_path),
                "count": len(stage1_pool),
                "sha256": sha256_file(stage1_ids_path),
            },
            "rl_reserved_300_ids": {
                "path": str(rl_ids_path),
                "count": len(rl_reserved),
                "sha256": sha256_file(rl_ids_path),
            },
        },
        "token_length_audit": token_audit,
    }
    meta_path = manifest_dir / "manifest_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def _word_shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _step_bin_from_prog(prog: str) -> str:
    from finreason_lab.verify import split_program_steps

    try:
        n = len(split_program_steps(prog))
    except Exception:
        n = 0
    return "1step" if n <= 1 else ("2step" if n == 2 else "3plus")


def compute_finqa_filter_bias(raw_records: list[dict[str, Any]], valid_ids: set[str]) -> dict[str, Any]:
    """Compare question unit & step-count distributions BEFORE vs AFTER exclusion filtering."""
    before_units: Counter[str] = Counter()
    after_units: Counter[str] = Counter()
    before_steps: Counter[str] = Counter()
    after_steps: Counter[str] = Counter()

    for rec in raw_records:
        rid = str(rec.get("id", ""))
        qa = rec.get("qa", {}) or {}
        ans_s = str(qa.get("answer", "")).strip().lower()
        u = "boolean" if ans_s in {"yes", "no"} else ("percent" if "%" in ans_s else ("currency" if "$" in ans_s else "scalar_other"))
        sb = _step_bin_from_prog(str(qa.get("program", "")))
        before_units[u] += 1
        before_steps[sb] += 1
        if rid in valid_ids:
            after_units[u] += 1
            after_steps[sb] += 1

    def _rates(c: Counter[str], total: int) -> dict[str, float]:
        return {k: round(v / max(1, total), 4) for k, v in sorted(c.items())}

    n_b = len(raw_records)
    n_a = len(valid_ids)
    return {
        "before_count": n_b,
        "after_count": n_a,
        "retained_rate": round(n_a / max(1, n_b), 4),
        "unit_share_before": _rates(before_units, n_b),
        "unit_share_after": _rates(after_units, n_a),
        "step_share_before": _rates(before_steps, n_b),
        "step_share_after": _rates(after_steps, n_a),
    }


def prepare_stage1_and_retention_manifests(
    raw_dir: Path,
    stage0_manifest_dir: Path,
    stage1_manifest_dir: Path,
    finesse_raw_dir: Path,
    finqa_revision: str,
    gsm8k_revision: str,
    mmlu_revision: str,
    tokenizer: Any | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build Stage 1 FinQA paired manifests, filter-bias audit, E00 3-shot, and dev retention manifests.

    Strictly isolated from test splits:
      - FinQA: reads ONLY train.json & dev.json.
      - GSM8K: reads ONLY train split.
      - MMLU: reads ONLY dev & validation splits across 5 non-finance subjects.
      - FINESSE-clean: reads ONLY the 5 verified MC exam subsets, runs 3-gram Jaccard near-dup audit vs FinQA train.
    """
    from datasets import load_dataset
    from finreason_lab.verify import extract_gsm8k_gold

    stage1_manifest_dir.mkdir(parents=True, exist_ok=True)
    train_raw: list[dict[str, Any]] = load_json(raw_dir / "finqa" / "train.json")
    dev_raw: list[dict[str, Any]] = load_json(raw_dir / "finqa" / "dev.json")

    def _build_valid_map(records: list[dict[str, Any]], split_name: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for rec in records:
            rid = str(rec.get("id", ""))
            qa = rec.get("qa", {}) or {}
            d2_trace, _ = program_to_d2_trace(str(qa.get("program", "")), rec.get("table", []), qa.get("answer", ""), qa.get("exe_ans"))
            if d2_trace is None:
                continue
            step_cnt = len([ln for ln in d2_trace.splitlines() if ln.startswith("Step ")])
            out[rid] = {
                "id": rid,
                "doc_id": extract_doc_key(rid),
                "split": split_name,
                "question": str(qa.get("question", "")).strip(),
                "gold_answer": str(qa.get("answer", "")),
                "gold_exe_ans": qa.get("exe_ans"),
                "gold_program": str(qa.get("program", "")).strip(),
                "gold_inds": qa.get("gold_inds", {}) or {},
                "oracle_prompt": format_oracle_evidence(rec),
                "context_prompt": format_context_evidence(rec),
                "d1_target": format_gold_answer_tag(qa.get("answer", ""), qa.get("exe_ans")),
                "d2_target": d2_trace,
                "step_count": step_cnt,
                "stratum": _record_stratum(rec, step_cnt),
            }
        return out

    train_valid_map = _build_valid_map(train_raw, "train")
    dev_valid_map = _build_valid_map(dev_raw, "dev")

    filter_bias = {
        "train": compute_finqa_filter_bias(train_raw, set(train_valid_map.keys())),
        "dev": compute_finqa_filter_bias(dev_raw, set(dev_valid_map.keys())),
    }

    stage1_ids: list[str] = load_json(stage0_manifest_dir / "finqa_stage1_train_1000_ids.json")
    rl_ids: set[str] = set(load_json(stage0_manifest_dir / "finqa_rl_reserved_300_ids.json"))
    assert set(stage1_ids).isdisjoint(rl_ids), "Stage 1 pool must remain disjoint from RL reserved pool!"

    stage1_items = [train_valid_map[rid] for rid in stage1_ids]
    s1_d1_path = stage1_manifest_dir / "finqa_stage1_train_1000_d1.jsonl"
    s1_d2_path = stage1_manifest_dir / "finqa_stage1_train_1000_d2.jsonl"
    save_jsonl(
        s1_d1_path,
        [
            {
                "id": x["id"],
                "doc_id": x["doc_id"],
                "format": "D1",
                "prompt": x["oracle_prompt"],
                "target": x["d1_target"],
                "gold_answer": x["gold_answer"],
                "gold_exe_ans": x["gold_exe_ans"],
                "step_count": x["step_count"],
                "stratum": x["stratum"],
            }
            for x in stage1_items
        ],
    )
    save_jsonl(
        s1_d2_path,
        [
            {
                "id": x["id"],
                "doc_id": x["doc_id"],
                "format": "D2",
                "prompt": x["oracle_prompt"],
                "target": x["d2_target"],
                "gold_answer": x["gold_answer"],
                "gold_exe_ans": x["gold_exe_ans"],
                "step_count": x["step_count"],
                "stratum": x["stratum"],
            }
            for x in stage1_items
        ],
    )

    dev_quick_items = _stratified_sample(list(dev_valid_map.values()), 200, seed=seed)
    dev_quick_path = stage1_manifest_dir / "finqa_dev_quick_200.jsonl"
    save_jsonl(
        dev_quick_path,
        [
            {
                "id": x["id"],
                "doc_id": x["doc_id"],
                "prompt": x["oracle_prompt"],
                "context_prompt": x["context_prompt"],
                "gold_answer": x["gold_answer"],
                "gold_exe_ans": x["gold_exe_ans"],
                "gold_program": x["gold_program"],
                "gold_inds": x["gold_inds"],
                "step_count": x["step_count"],
                "stratum": x["stratum"],
            }
            for x in dev_quick_items
        ],
    )

    # E00 Fixed 3-shot exemplars (disjoint from stage1_1000 and rl_300)
    used_train_ids = set(stage1_ids) | rl_ids
    unused_train = [v for k, v in train_valid_map.items() if k not in used_train_ids]
    ex_scalar = next(x for x in unused_train if "%" not in x["gold_answer"] and x["step_count"] == 1)
    ex_percent = next(x for x in unused_train if "%" in x["gold_answer"] and x["step_count"] == 1)
    ex_multi = next(x for x in unused_train if x["step_count"] >= 2)
    fewshot_path = stage0_manifest_dir / "finqa_e00_fewshot_3.json"
    fewshot_path.write_text(
        json.dumps(
            [
                {"id": x["id"], "prompt": x["oracle_prompt"], "target": x["d2_target"]}
                for x in (ex_scalar, ex_percent, ex_multi)
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Full 1,000-sample Stage 1 Qwen3-1.7B token length & evidence survival audit
    s1_token_audit: dict[str, Any] = {"tokenizer_available": tokenizer is not None}
    if tokenizer is not None:
        d1_lens, d2_lens, ctx_lens = [], [], []
        ctx_surv = {1024: 0, 2048: 0, 4096: 0}
        for item in stage1_items:
            d1_lens.append(build_non_thinking_example(tokenizer, item["oracle_prompt"], item["d1_target"], max_length=4096)["raw_total_tokens"])
            d2_lens.append(build_non_thinking_example(tokenizer, item["oracle_prompt"], item["d2_target"], max_length=4096)["raw_total_tokens"])
            for cap in (1024, 2048, 4096):
                c = check_evidence_survival(tokenizer, item["context_prompt"], item["gold_inds"], cap)
                if cap == 2048:
                    ctx_lens.append(c["total_tokens"])
                if c["all_gold_snippets_survived"]:
                    ctx_surv[cap] += 1

        def _stats(arr: list[int]) -> dict[str, Any]:
            s = sorted(arr)
            n = len(s)
            return {
                "count": n,
                "min": s[0],
                "p50": s[n // 2],
                "p95": s[min(n - 1, int(0.95 * n))],
                "max": s[-1],
                "mean": round(sum(s) / n, 2),
                "fit_1024": round(sum(1 for x in s if x <= 1024) / n, 4),
                "fit_2048": round(sum(1 for x in s if x <= 2048) / n, 4),
                "fit_4096": round(sum(1 for x in s if x <= 4096) / n, 4),
            }

        s1_token_audit.update(
            {
                "oracle_d1_total_tokens": _stats(d1_lens),
                "oracle_d2_total_tokens": _stats(d2_lens),
                "context_prompt_tokens": _stats(ctx_lens),
                "context_evidence_survival_rate_1024": round(ctx_surv[1024] / len(stage1_items), 4),
                "context_evidence_survival_rate_2048": round(ctx_surv[2048] / len(stage1_items), 4),
                "context_evidence_survival_rate_4096": round(ctx_surv[4096] / len(stage1_items), 4),
            }
        )

    # 1. GSM8K train-derived dev & optional replay pool (NEVER reads test split!)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="train", revision=gsm8k_revision)
    gsm_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(gsm_ds):
        gold_num, gold_raw = extract_gsm8k_gold(row["answer"])
        if gold_num is None:
            continue
        gsm_rows.append(
            {
                "id": f"gsm8k_train_{idx}",
                "prompt": (
                    "Solve the grade-school math problem carefully and wrap the final numeric answer in <answer>...</answer>.\n\n"
                    f"Question: {row['question'].strip()}"
                ),
                "question": row["question"].strip(),
                "gold_answer": gold_raw,
                "gold_number": gold_num,
                "target": f"{row['answer'].split('####')[0].strip()}\n<answer>{gold_raw}</answer>",
            }
        )
    rng_g = random.Random(seed)
    rng_g.shuffle(gsm_rows)
    gsm_dev_150 = gsm_rows[:150]
    gsm_stage0_30 = gsm_dev_150[:30]
    gsm_replay_500 = gsm_rows[150:650]

    gsm_s0_path = stage0_manifest_dir / "gsm8k_stage0_dev_30.jsonl"
    gsm_s1_path = stage1_manifest_dir / "gsm8k_dev_quick_150.jsonl"
    gsm_rep_path = stage1_manifest_dir / "gsm8k_replay_pool_500.jsonl"
    save_jsonl(gsm_s0_path, gsm_stage0_30)
    save_jsonl(gsm_s1_path, gsm_dev_150)
    save_jsonl(gsm_rep_path, gsm_replay_500)

    # 2. FINESSE-clean/objective 3-gram Jaccard near-dup audit + dev/supplement split
    finqa_shingles_index: dict[tuple[str, ...], list[int]] = {}
    finqa_q_shingles: list[set[tuple[str, ...]]] = []
    for idx, r in enumerate(train_raw):
        q_txt = str((r.get("qa") or {}).get("question", ""))
        sh = _word_shingles(q_txt, k=3)
        finqa_q_shingles.append(sh)
        for s in sh:
            finqa_shingles_index.setdefault(s, []).append(idx)

    clean_subsets = ["cfa_like_level_1", "cfa_like_level_2", "cfa_like_level_3", "cfte_like_level_1", "cmt_like_level_2"]
    finesse_dev_rows: list[dict[str, Any]] = []
    finesse_supp_rows: list[dict[str, Any]] = []
    near_dups: list[dict[str, Any]] = []
    max_jaccard_overall = 0.0

    for sub_idx, sub_name in enumerate(clean_subsets):
        qf = finesse_raw_dir / "data" / sub_name / "question.jsonl"
        rows = [json.loads(ln) for ln in qf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        clean_rows: list[dict[str, Any]] = []
        for r in rows:
            pr = str(r.get("prompt", "")).strip()
            sh = _word_shingles(pr, k=3)
            cand_counts: Counter[int] = Counter()
            for s in sh:
                for fq_i in finqa_shingles_index.get(s, ()):
                    cand_counts[fq_i] += 1
            best_j = 0.0
            best_fq_idx = -1
            for fq_i, inter in cand_counts.most_common(5):
                union = len(sh) + len(finqa_q_shingles[fq_i]) - inter
                j = inter / union if union > 0 else 0.0
                if j > best_j:
                    best_j = j
                    best_fq_idx = fq_i
            if best_j > max_jaccard_overall:
                max_jaccard_overall = best_j
            if best_j >= 0.5:
                near_dups.append({"subset": sub_name, "uid": r.get("uid"), "jaccard": round(best_j, 4), "finqa_id": train_raw[best_fq_idx].get("id")})
                continue
            clean_rows.append(
                {
                    "id": f"{sub_name}:{r.get('uid')}",
                    "subset": sub_name,
                    "prompt": (
                        "Answer the following multiple-choice financial question. "
                        "Provide only the option letter inside <answer>...</answer>.\n\n" + pr
                    ),
                    "gold_answer": str(r.get("answer", "")).strip().upper(),
                }
            )
        rng_f = random.Random(seed + sub_idx)
        rng_f.shuffle(clean_rows)
        finesse_dev_rows.extend([{**x, "split": "dev"} for x in clean_rows[:6]])
        finesse_supp_rows.extend([{**x, "split": "supplement_holdout"} for x in clean_rows[6:46]])

    fin_dev_path = stage0_manifest_dir / "finesse_clean_dev_30.jsonl"
    fin_supp_path = stage1_manifest_dir / "finesse_clean_supplement_200.jsonl"
    save_jsonl(fin_dev_path, finesse_dev_rows)
    save_jsonl(fin_supp_path, finesse_supp_rows)

    # 3. MMLU 5 non-finance subjects (dev + validation ONLY; NEVER test!)
    mmlu_subjects = [
        "high_school_biology",
        "high_school_world_history",
        "conceptual_physics",
        "computer_security",
        "logical_fallacies",
    ]
    letters = ["A", "B", "C", "D"]
    mmlu_fewshot: dict[str, list[dict[str, Any]]] = {}
    mmlu_val_rows: list[dict[str, Any]] = []
    for subj in mmlu_subjects:
        ds_dev = load_dataset("cais/mmlu", subj, split="dev", revision=mmlu_revision)
        ds_val = load_dataset("cais/mmlu", subj, split="validation", revision=mmlu_revision)
        mmlu_fewshot[subj] = [
            {
                "question": r["question"],
                "choices": list(r["choices"]),
                "answer_letter": letters[int(r["answer"])],
            }
            for r in list(ds_dev)[:5]
        ]
        for i, r in enumerate(list(ds_val)[:10]):
            mmlu_val_rows.append(
                {
                    "id": f"mmlu_val:{subj}:{i}",
                    "subject": subj,
                    "split": "validation",
                    "question": r["question"],
                    "choices": list(r["choices"]),
                    "answer_idx": int(r["answer"]),
                    "answer_letter": letters[int(r["answer"])],
                }
            )

    mmlu_fs_path = stage0_manifest_dir / "mmlu_nonfin_fewshot_dev.json"
    mmlu_val_path = stage0_manifest_dir / "mmlu_nonfin_val_50.jsonl"
    mmlu_fs_path.write_text(json.dumps(mmlu_fewshot, indent=2, ensure_ascii=False), encoding="utf-8")
    save_jsonl(mmlu_val_path, mmlu_val_rows)

    summary = {
        "finqa_revision": finqa_revision,
        "gsm8k_revision": gsm8k_revision,
        "mmlu_revision": mmlu_revision,
        "test_isolation_note": "Strictly read ONLY train/dev/validation splits; ZERO test splits touched.",
        "filter_induced_question_type_bias": filter_bias,
        "stage1_1000_token_audit": s1_token_audit,
        "finesse_near_duplicate_audit": {
            "shingle_k": 3,
            "jaccard_threshold": 0.5,
            "max_observed_jaccard": round(max_jaccard_overall, 4),
            "flagged_near_duplicates_count": len(near_dups),
            "flagged_examples": near_dups[:20],
        },
        "manifests": {
            "stage1_train_1000_d1": {"path": str(s1_d1_path), "count": len(stage1_items), "sha256": sha256_file(s1_d1_path)},
            "stage1_train_1000_d2": {"path": str(s1_d2_path), "count": len(stage1_items), "sha256": sha256_file(s1_d2_path)},
            "finqa_dev_quick_200": {"path": str(dev_quick_path), "count": len(dev_quick_items), "sha256": sha256_file(dev_quick_path)},
            "finqa_e00_fewshot_3": {"path": str(fewshot_path), "count": 3, "sha256": sha256_file(fewshot_path)},
            "gsm8k_stage0_dev_30": {"path": str(gsm_s0_path), "count": len(gsm_stage0_30), "sha256": sha256_file(gsm_s0_path)},
            "gsm8k_dev_quick_150": {"path": str(gsm_s1_path), "count": len(gsm_dev_150), "sha256": sha256_file(gsm_s1_path)},
            "gsm8k_replay_pool_500": {"path": str(gsm_rep_path), "count": len(gsm_replay_500), "sha256": sha256_file(gsm_rep_path)},
            "finesse_clean_dev_30": {"path": str(fin_dev_path), "count": len(finesse_dev_rows), "sha256": sha256_file(fin_dev_path)},
            "finesse_clean_supplement_200": {"path": str(fin_supp_path), "count": len(finesse_supp_rows), "sha256": sha256_file(fin_supp_path)},
            "mmlu_nonfin_fewshot_dev": {"path": str(mmlu_fs_path), "count": sum(len(v) for v in mmlu_fewshot.values()), "sha256": sha256_file(mmlu_fs_path)},
            "mmlu_nonfin_val_50": {"path": str(mmlu_val_path), "count": len(mmlu_val_rows), "sha256": sha256_file(mmlu_val_path)},
        },
    }
    meta_out = stage1_manifest_dir / "stage1_manifest_meta.json"
    meta_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
