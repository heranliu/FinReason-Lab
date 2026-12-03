"""Stage 4 P0 protocol & report audit (0 GPU).

Computes boundary-aware Thinking scores, comparable NL-vs-DSL FinQA evaluations,
and exact per-item Learning-Forgetting matrices across preserved Stage 1-3 raw JSONs
without modifying original evaluation artifacts.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finreason_lab.verify import (  # noqa: E402
    evaluate_reasoning_style_comparable,
    score_thinking_boundary_aware,
)


def _load_manifest_index() -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(str(ROOT / "data" / "manifests" / "**" / "*.jsonl"), recursive=True)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id", ""))
                if rid and rid not in idx:
                    idx[rid] = rec
    return idx


def _load_json(rel_path: str) -> dict[str, Any]:
    with open(ROOT / rel_path, encoding="utf-8") as f:
        return json.load(f)


def audit_thinking_file(rel_path: str, task_type: str, manifest: dict[str, dict[str, Any]]) -> dict[str, Any]:
    data = _load_json(rel_path)
    results = data.get("results", [])
    n = len(results)
    if n == 0:
        return {"path": rel_path, "n_total": 0}

    rows = []
    for r in results:
        rid = str(r.get("id", ""))
        m = manifest.get(rid, {})
        gold_ans = m.get("gold_answer", r.get("gold_answer", ""))
        gold_exe = m.get("gold_exe_ans", r.get("gold_exe_ans"))
        gold_num = m.get("gold_number")
        if gold_num is None and task_type == "gsm8k":
            try:
                gold_num = float(str(gold_ans).replace(",", "").strip())
            except ValueError:
                gold_num = 0.0
        scored = score_thinking_boundary_aware(
            raw_output=r.get("raw_output", ""),
            task_type=task_type,
            gold_answer=gold_ans,
            gold_exe_ans=gold_exe,
            gold_number=gold_num,
            truncated=bool(r.get("truncated", False)),
        )
        rows.append(scored)

    def _rate(key: str) -> float:
        return round(sum(1 for row in rows if row[key]) / n, 4)

    return {
        "path": rel_path,
        "task_type": task_type,
        "n_total": n,
        "legacy_semantic_accuracy": round(float(data.get("semantic_accuracy", data.get("accuracy", 0.0))), 4),
        "has_think_open_rate": _rate("has_think_open"),
        "has_think_close_rate": _rate("has_think_close"),
        "truncation_rate": _rate("truncated"),
        "protocol_complete_rate": _rate("protocol_complete"),
        "think_region_answer_correct_rate": _rate("think_region_answer_correct"),
        "final_region_strict_correct_rate": _rate("final_region_strict_correct"),
        "final_region_semantic_correct_rate": _rate("final_region_semantic_correct"),
        "any_region_semantic_correct_rate": _rate("any_region_semantic_correct"),
    }


STYLE_ORDER = (
    "valid_dsl",
    "invalid_dsl_attempt",
    "mixed_reasoning",
    "natural_language_reasoning",
    "answer_only",
    "other",
)


def aggregate_comparable_rows(eval_rows: list[dict[str, Any]], source_path: str = "") -> dict[str, Any]:
    """Aggregate 6-class comparable FinQA metrics with separated DSL vs. NL faithfulness stats."""
    n = len(eval_rows)
    style_counts: dict[str, int] = {k: 0 for k in STYLE_ORDER}
    for r in eval_rows:
        st = r["reasoning_style"]
        style_counts[st] = style_counts.get(st, 0) + 1

    dsl_valid_rows = [row for row in eval_rows if row["dsl_valid_parsed"]]
    nl_rows = [row for row in eval_rows if row["reasoning_style"] == "natural_language_reasoning"]
    nl_overlap_vals = [row["nl_number_overlap_rate"] for row in eval_rows if row["nl_number_overlap_rate"] is not None]
    dsl_ground_vals = [
        (1.0 if row["dsl_operands_grounded_in_input"] else 0.0)
        for row in dsl_valid_rows
        if row["dsl_operands_grounded_in_input"] is not None
    ]

    def _cond_mean(sub: list[dict[str, Any]], key: str) -> float | None:
        vals = [row[key] for row in sub if row[key] is not None]
        if not vals:
            return None
        return round(sum(float(v) for v in vals) / len(vals), 4)

    out: dict[str, Any] = {
        "n_total": n,
        "final_strict_accuracy": round(sum(1 for r in eval_rows if r["final_strict_correct"]) / n, 4) if n else 0.0,
        "final_semantic_accuracy": round(sum(1 for r in eval_rows if r["final_semantic_correct"]) / n, 4) if n else 0.0,
        "format_compliance_rate": round(sum(1 for r in eval_rows if r["format_compliant"]) / n, 4) if n else 0.0,
        "truncation_rate": round(sum(1 for r in eval_rows if r["truncated"]) / n, 4) if n else 0.0,
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in eval_rows) / n, 2) if n else 0.0,
        "style_counts": style_counts,
        "style_shares": {k: round(v / n, 4) for k, v in style_counts.items()} if n else {},
        "dsl_attempt_rate": round(sum(1 for r in eval_rows if r["dsl_attempted"]) / n, 4) if n else 0.0,
        "dsl_valid_parse_rate": round(len(dsl_valid_rows) / n, 4) if n else 0.0,
        "dsl_exec_rate_all": round(sum(1 for r in eval_rows if r["dsl_execution_correct_all"]) / n, 4) if n else 0.0,
        "dsl_subset_n": len(dsl_valid_rows),
        "dsl_subset_semantic_acc": _cond_mean(dsl_valid_rows, "final_semantic_correct"),
        "dsl_step_accuracy": _cond_mean(dsl_valid_rows, "dsl_step_accuracy"),
        "dsl_execution_accuracy": _cond_mean(dsl_valid_rows, "dsl_execution_accuracy"),
        "dsl_answer_program_consistent": _cond_mean(dsl_valid_rows, "dsl_answer_program_consistent"),
        "dsl_operands_grounded_rate": round(sum(dsl_ground_vals) / len(dsl_ground_vals), 4) if dsl_ground_vals else None,
        "nl_reasoning_subset_n": len(nl_rows),
        "nl_reasoning_semantic_acc": _cond_mean(nl_rows, "final_semantic_correct"),
        "nl_number_overlap_rate": round(sum(nl_overlap_vals) / len(nl_overlap_vals), 4) if nl_overlap_vals else None,
    }
    if source_path:
        out["path"] = source_path
    return out


def audit_finqa_comparable(rel_path: str, manifest: dict[str, dict[str, Any]]) -> dict[str, Any]:
    data = _load_json(rel_path)
    results = data.get("results", [])
    eval_rows = []
    for r in results:
        rid = str(r.get("id", ""))
        m = manifest.get(rid, {})
        prompt_text = m.get("prompt", m.get("context_prompt", ""))
        gold_ans = m.get("gold_answer", r.get("gold_answer", ""))
        gold_exe = m.get("gold_exe_ans", r.get("gold_exe_ans"))
        res = evaluate_reasoning_style_comparable(
            raw_output=r.get("raw_output", ""),
            table=m.get("table", []),
            prompt_text=prompt_text,
            gold_answer=gold_ans,
            gold_exe_ans=gold_exe,
            truncated=bool(r.get("truncated", False)),
            gen_tokens=int(r.get("gen_tokens", 0)),
        )
        eval_rows.append(res)
    return aggregate_comparable_rows(eval_rows, source_path=rel_path)


def compute_retention_pair(base_path: str, model_path: str) -> dict[str, Any]:
    base = {str(r["id"]): bool(r.get("semantic_correct", r.get("correct", False))) for r in _load_json(base_path)["results"]}
    mod = {str(r["id"]): bool(r.get("semantic_correct", r.get("correct", False))) for r in _load_json(model_path)["results"]}
    common = sorted(set(base) & set(mod))
    a11 = sum(1 for k in common if base[k] and mod[k])
    a10 = sum(1 for k in common if base[k] and not mod[k])
    a01 = sum(1 for k in common if not base[k] and mod[k])
    a00 = sum(1 for k in common if not base[k] and not mod[k])
    n = len(common)
    base_acc = (a11 + a10) / n if n else 0.0
    mod_acc = (a11 + a01) / n if n else 0.0
    ret = a11 / (a11 + a10) if (a11 + a10) else 0.0
    rel_acc = mod_acc / base_acc if base_acc else 0.0
    return {
        "n_common": n,
        "A11_preserved": a11,
        "A10_forgotten": a10,
        "A01_gained": a01,
        "A00_both_wrong": a00,
        "base_acc": round(base_acc, 4),
        "model_acc": round(mod_acc, 4),
        "per_item_retention_rate": round(ret, 4),
        "relative_accuracy_ratio": round(rel_acc, 4),
    }


def main() -> None:
    manifest = _load_manifest_index()

    thinking_specs = [
        ("E00_FinQA50_Think", "finqa", "reports/stage1/e00/finqa_dev_50_thinking.json"),
        ("E01_FinQA50_Think", "finqa", "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json"),
        ("E02_FinQA50_Think", "finqa", "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json"),
        ("E03_FinQA50_Think", "finqa", "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json"),
        ("E04_FinQA50_Think", "finqa", "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json"),
        ("E00_GSM8K30_Think", "gsm8k", "reports/stage1/e00/gsm8k_dev_30_thinking.json"),
        ("E01_GSM8K30_Think", "gsm8k", "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json"),
        ("E02_GSM8K30_Think", "gsm8k", "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json"),
        ("E03_GSM8K30_Think", "gsm8k", "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json"),
        ("E04_GSM8K30_Think", "gsm8k", "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json"),
        ("Task14_E00_Think_512", "gsm8k", "reports/stage2_3/task1_4_mechanism/e00_think_512.json"),
        ("Task14_E00_Think_2048", "gsm8k", "reports/stage2_3/task1_4_mechanism/e00_think_2048.json"),
        ("Task14_E02_Think_512", "gsm8k", "reports/stage2_3/task1_4_mechanism/e02_think_512.json"),
        ("Task14_E02_Think_2048", "gsm8k", "reports/stage2_3/task1_4_mechanism/e02_think_2048.json"),
        ("Task14_E00_CoT_NT_512", "gsm8k", "reports/stage2_3/task1_4_mechanism/e00_cot_nt_512.json"),
        ("Task14_E02_CoT_NT_512", "gsm8k", "reports/stage2_3/task1_4_mechanism/e02_cot_nt_512.json"),
    ]
    thinking_audit = {name: audit_thinking_file(path, task, manifest) for name, task, path in thinking_specs}

    finqa_comp_specs = [
        ("E00_FinQA200", "reports/stage1/e00/finqa_dev_200_zeroshot.json"),
        ("E01_FinQA200_ep2", "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/finqa_dev_200.json"),
        ("E02_FinQA200_ep2", "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json"),
        ("E03_FinQA200_ep2", "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/finqa_dev_200.json"),
        ("E04_FinQA200_ep2", "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json"),
    ]
    finqa_comparable = {name: audit_finqa_comparable(path, manifest) for name, path in finqa_comp_specs}

    retention_checks = {
        "E04_ep2_vs_E00_GSM8K150": compute_retention_pair(
            "reports/stage1/e00/gsm8k_dev_150.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
        ),
        "E04_ep2_vs_E00_FinQA200": compute_retention_pair(
            "reports/stage1/e00/finqa_dev_200_zeroshot.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
        ),
        "E02_ep2_vs_E00_GSM8K150": compute_retention_pair(
            "reports/stage1/e00/gsm8k_dev_150.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
        ),
    }

    payload = {
        "protocol_version": "stage4_p0_v1",
        "preserved_raw_artifacts_policy": "All Stage 0-3 raw evaluation JSONs preserved unchanged; P0 outputs computed purely deterministically from saved generations.",
        "thinking_boundary_audit": thinking_audit,
        "finqa_comparable_reasoning_audit": finqa_comparable,
        "retention_audit": retention_checks,
    }

    out_dir = ROOT / "reports" / "stage4"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "p0_protocol_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Render concise Markdown report
    lines = [
        "# Stage 4 P0 Protocol & Report Audit (`protocol_version = stage4_p0_v1`)",
        "",
        "All Stage 0–3 raw evaluation JSON files and prior scoring fields remain intact. Zero GPU compute consumed.",
        "",
        "## 1. Thinking Boundary-Aware Rescoring (`score_thinking_boundary_aware`)",
        "",
        "| Run | N | Open `<think>` | Close `</think>` | Truncated | Protocol Complete | Think-Region Acc | Final-Region Strict | Final-Region Semantic | Any-Region Semantic | Legacy Semantic |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in thinking_audit.items():
        lines.append(
            f"| {name} | {row['n_total']} | {row['has_think_open_rate']:.1%} | {row['has_think_close_rate']:.1%} "
            f"| {row['truncation_rate']:.1%} | {row['protocol_complete_rate']:.1%} "
            f"| {row['think_region_answer_correct_rate']:.1%} | {row['final_region_strict_correct_rate']:.1%} "
            f"| {row['final_region_semantic_correct_rate']:.1%} | {row['any_region_semantic_correct_rate']:.1%} "
            f"| {row['legacy_semantic_accuracy']:.1%} |"
        )

    lines.extend([
        "",
        "## 2. Comparable 6-Style Reasoning Audit on FinQA-200 (`evaluate_reasoning_style_comparable`)",
        "",
        "> Note: DSL-only metrics (`DSL Exec Parsed`, `DSL Operands Grounded`) and NL number overlap (`NL Num Overlap`) are kept strictly separate and reported as `N/A` where inapplicable; non-DSL attempts are never treated as reasoning failures.",
        "",
        "| Model | N | Strict | Semantic | Valid DSL | Invalid DSL Att. | Mixed | NL Reas. | Ans-Only | Other | DSL Att. Rate | DSL Exec (All / Parsed) | DSL Grounded | NL Num Overlap | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, row in finqa_comparable.items():
        sh = row["style_shares"]
        dsl_exec = (
            f"{row['dsl_exec_rate_all']:.1%} / {row['dsl_execution_accuracy']:.1%} (n={row['dsl_subset_n']})"
            if row["dsl_execution_accuracy"] is not None
            else f"0.0% / N/A (n=0)"
        )
        dsl_gr = f"{row['dsl_operands_grounded_rate']:.1%}" if row["dsl_operands_grounded_rate"] is not None else "N/A"
        nl_ov = f"{row['nl_number_overlap_rate']:.1%}" if row["nl_number_overlap_rate"] is not None else "N/A"
        lines.append(
            f"| {name} | {row['n_total']} | {row['final_strict_accuracy']:.1%} | {row['final_semantic_accuracy']:.1%} "
            f"| {sh.get('valid_dsl', 0):.1%} | {sh.get('invalid_dsl_attempt', 0):.1%} | {sh.get('mixed_reasoning', 0):.1%} "
            f"| {sh.get('natural_language_reasoning', 0):.1%} | {sh.get('answer_only', 0):.1%} | {sh.get('other', 0):.1%} "
            f"| {row['dsl_attempt_rate']:.1%} | {dsl_exec} | {dsl_gr} | {nl_ov} | {row['mean_gen_tokens']:.1f} |"
        )

    lines.extend([
        "",
        "## 3. Exact Per-Item Retention vs Relative Accuracy Ratio",
        "",
        "| Comparison | Common N | A11 | A10 (Forgot) | A01 (Gained) | Base Acc | Model Acc | Per-Item Retention R | Relative Acc Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, r in retention_checks.items():
        lines.append(
            f"| {name} | {r['n_common']} | {r['A11_preserved']} | {r['A10_forgotten']} | {r['A01_gained']} "
            f"| {r['base_acc']:.4f} | {r['model_acc']:.4f} | {r['per_item_retention_rate']:.1%} | {r['relative_accuracy_ratio']:.1%} |"
        )

    md_path = out_dir / "p0_protocol_correction_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
