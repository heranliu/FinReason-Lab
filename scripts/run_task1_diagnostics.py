"""Zero-GPU Stage 1 Research Diagnostics (Tasks 1.1, 1.2, 1.3).

Reads ONLY Stage 1 dev/validation predictions and data/raw/finqa/dev.json (NEVER test splits).
Outputs:
  - reports/stage2_3/task1_program_faithfulness.json
  - reports/stage2_3/task1_scorer_sensitivity.json
  - reports/stage2_3/task1_stats_correction.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from finreason_lab.retention import (  # noqa: E402
    compute_learning_retention,
    mcnemar_test,
    paired_bootstrap_ci,
    stratified_paired_bootstrap_ci,
)
from finreason_lab.verify import compare_answers_strict_ablation, verify_generated_dsl_trace  # noqa: E402


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _safe_rate(num: int, den: int) -> float | None:
    return (num / den) if den > 0 else None


def run_task_1_1_program_faithfulness(
    finqa_dev_manifest: dict[str, dict[str, Any]],
    finqa_raw_dev_tables: dict[str, list[list[str]]],
) -> dict[str, Any]:
    ckpts = ["ep0p5_step62", "ep1p0_step125", "ep1p5_step188", "ep2p0_step250"]
    summary: dict[str, Any] = {"checkpoints": {}}

    for ck in ckpts:
        eval_path = REPO_ROOT / "experiments" / "stage1_e02_d2_seed42" / "evals" / ck / "finqa_dev_200.json"
        eval_data = _load_json(eval_path)
        per_item: list[dict[str, Any]] = []
        n_total = len(eval_data["results"])
        n_parsed = 0
        n_all_steps_acc = 0
        n_exe_correct = 0
        n_ans_prog_ok = 0
        n_grounded = 0
        n_sem_correct = 0
        n_strict_correct = 0
        n_rawr = 0  # right answer wrong reasoning
        step_acc_vals: list[float] = []
        unparseable_reasons: dict[str, int] = {}
        flagged_examples: dict[str, Any] = {}
        rawr_samples: list[dict[str, Any]] = []

        for row in eval_data["results"]:
            ex_id = row["id"]
            m_item = finqa_dev_manifest[ex_id]
            table = finqa_raw_dev_tables.get(ex_id)
            audit = verify_generated_dsl_trace(
                raw_output=row["raw_output"],
                table=table,
                prompt_text=m_item["prompt"],
                gold_answer=m_item["gold_answer"],
                gold_exe_ans=m_item.get("gold_exe_ans"),
            )
            audit["id"] = ex_id
            per_item.append(audit)

            if audit["final_strict_correct"]:
                n_strict_correct += 1
            if audit["final_semantic_correct"]:
                n_sem_correct += 1

            if audit["program_parsed"]:
                n_parsed += 1
                assert audit["step_accuracy"] is not None
                step_acc_vals.append(float(audit["step_accuracy"]))
                if audit["all_steps_accurate"]:
                    n_all_steps_acc += 1
                if audit["execution_correct"]:
                    n_exe_correct += 1
                if audit["answer_program_consistent"]:
                    n_ans_prog_ok += 1
                if audit["operands_grounded_in_input"]:
                    n_grounded += 1
            else:
                err = str(audit.get("error") or "unknown_parse_error")
                unparseable_reasons[err] = unparseable_reasons.get(err, 0) + 1

            if audit["right_answer_wrong_reasoning"]:
                n_rawr += 1
                if len(rawr_samples) < 12:
                    rawr_samples.append(
                        {
                            "id": ex_id,
                            "gold_answer": m_item["gold_answer"],
                            "gold_exe_ans": m_item.get("gold_exe_ans"),
                            "program_parsed": audit["program_parsed"],
                            "all_steps_accurate": audit["all_steps_accurate"],
                            "execution_correct": audit["execution_correct"],
                            "answer_program_consistent": audit["answer_program_consistent"],
                            "true_exe_value": audit.get("true_exe_value"),
                            "error": audit.get("error"),
                            "raw_output_preview": row["raw_output"][:240],
                        }
                    )

            if ex_id in ("ETFC/2011/page_82.pdf-2", "HUM/2017/page_133.pdf-3"):
                flagged_examples[ex_id] = {
                    "gold_answer": m_item["gold_answer"],
                    "gold_exe_ans": m_item.get("gold_exe_ans"),
                    "gold_program": m_item.get("gold_program"),
                    "raw_output": row["raw_output"],
                    "audit": audit,
                }

        summary["checkpoints"][ck] = {
            "n_total": n_total,
            "n_parsed": n_parsed,
            "n_unparseable": n_total - n_parsed,
            "unparseable_reasons": unparseable_reasons,
            "program_parse_rate": _safe_rate(n_parsed, n_total),
            "mean_step_accuracy_among_parsed": (sum(step_acc_vals) / len(step_acc_vals)) if step_acc_vals else None,
            "all_steps_accurate_rate_among_parsed": _safe_rate(n_all_steps_acc, n_parsed),
            "all_steps_accurate_rate_overall": _safe_rate(n_all_steps_acc, n_total),
            "execution_accuracy_among_parsed": _safe_rate(n_exe_correct, n_parsed),
            "execution_accuracy_overall": _safe_rate(n_exe_correct, n_total),
            "answer_program_consistency_among_parsed": _safe_rate(n_ans_prog_ok, n_parsed),
            "answer_program_consistency_overall": _safe_rate(n_ans_prog_ok, n_total),
            "operands_grounded_rate_among_parsed": _safe_rate(n_grounded, n_parsed),
            "operands_grounded_rate_overall": _safe_rate(n_grounded, n_total),
            "final_strict_accuracy": _safe_rate(n_strict_correct, n_total),
            "final_semantic_accuracy": _safe_rate(n_sem_correct, n_total),
            "n_right_answer_wrong_reasoning": n_rawr,
            "right_answer_wrong_reasoning_rate_overall": _safe_rate(n_rawr, n_total),
            "right_answer_wrong_reasoning_rate_among_semantic_correct": _safe_rate(n_rawr, n_sem_correct),
            "flagged_examples": flagged_examples,
            "sample_right_answer_wrong_reasoning": rawr_samples,
        }
    return summary


def run_task_1_2_scorer_sensitivity(finqa_dev_manifest: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eval_sources = {
        "E00_zeroshot": REPO_ROOT / "reports" / "stage1" / "e00" / "finqa_dev_200_zeroshot.json",
        "E01_d1_ep2p0": REPO_ROOT / "experiments" / "stage1_e01_d1_seed42" / "evals" / "ep2p0_step250" / "finqa_dev_200.json",
        "E02_d2_ep2p0": REPO_ROOT / "experiments" / "stage1_e02_d2_seed42" / "evals" / "ep2p0_step250" / "finqa_dev_200.json",
    }
    ablations: list[tuple[str, dict[str, Any]]] = [
        ("primary_frozen", dict(tol=1e-2)),
        ("require_currency_match", dict(tol=1e-2, require_currency_match=True)),
        ("require_explicit_scale_match", dict(tol=1e-2, require_explicit_scale_match=True)),
        ("strict_pp_vs_ratio", dict(tol=1e-2, strict_pp_vs_ratio=True)),
        ("disable_exe_ans_fallback", dict(tol=1e-2, disable_exe_ans_fallback=True)),
        ("tight_tol_1e-3", dict(tol=1e-3)),
        (
            "strictest_combined",
            dict(
                tol=1e-3,
                require_currency_match=True,
                require_explicit_scale_match=True,
                strict_pp_vs_ratio=True,
                disable_exe_ans_fallback=True,
            ),
        ),
    ]

    out: dict[str, Any] = {"models": {}}
    for label, path in eval_sources.items():
        rows = _load_json(path)["results"]
        model_res: dict[str, Any] = {"n_total": len(rows), "ablations": {}}
        base_sem_ids: set[str] = set()
        for ab_name, kwargs in ablations:
            n_strict = 0
            n_sem = 0
            sem_ids: set[str] = set()
            for row in rows:
                ex_id = row["id"]
                m_item = finqa_dev_manifest[ex_id]
                s_ok, sem_ok = compare_answers_strict_ablation(
                    row["raw_output"],
                    m_item["gold_answer"],
                    m_item.get("gold_exe_ans"),
                    **kwargs,
                )
                if s_ok:
                    n_strict += 1
                if sem_ok:
                    n_sem += 1
                    sem_ids.add(ex_id)
            if ab_name == "primary_frozen":
                base_sem_ids = sem_ids
            flipped = sorted(base_sem_ids - sem_ids)
            model_res["ablations"][ab_name] = {
                "strict_acc": n_strict / len(rows),
                "semantic_acc": n_sem / len(rows),
                "n_strict_correct": n_strict,
                "n_semantic_correct": n_sem,
                "flipped_vs_primary_count": len(flipped),
                "flipped_sample_ids": flipped[:10],
            }
        out["models"][label] = model_res
    return out


def _paired_summary(
    name: str,
    base_results: list[dict[str, Any]],
    trained_results: list[dict[str, Any]],
    *,
    metric_key: str = "semantic_correct",
    strata_key: str | None = None,
    doc_cluster_key: str | None = None,
) -> dict[str, Any]:
    by_id_b = {r["id"]: r for r in base_results}
    by_id_t = {r["id"]: r for r in trained_results}
    common_ids = [r["id"] for r in base_results if r["id"] in by_id_t]
    c0 = [bool(by_id_b[i].get(metric_key, by_id_b[i]["correct"])) for i in common_ids]
    c1 = [bool(by_id_t[i].get(metric_key, by_id_t[i]["correct"])) for i in common_ids]
    lr = compute_learning_retention(c0, c1)
    mc = mcnemar_test(lr.n10, lr.n01)
    item_ci = paired_bootstrap_ci(c0, c1, cluster_ids=None, n_resamples=10000, seed=42)

    res: dict[str, Any] = {
        "name": name,
        "n_paired": len(common_ids),
        "metric": metric_key,
        "matrix": {
            "n11": lr.n11,
            "n10": lr.n10,
            "n01": lr.n01,
            "n00": lr.n00,
            "baseline_acc": lr.baseline_acc,
            "trained_acc": lr.trained_acc,
            "delta_acc": lr.delta_acc,
            "gain_rate_G": lr.gain_rate_G,
            "retention_rate_R": lr.retention_rate_R,
            "degradation_rate_F": lr.degradation_rate_F,
        },
        "mcnemar": mc,
        "item_paired_bootstrap_10k": item_ci,
    }
    if strata_key is not None:
        strata = [str(by_id_b[i].get(strata_key) or i.split(":")[0]) for i in common_ids]
        res["stratified_paired_bootstrap_10k"] = stratified_paired_bootstrap_ci(
            c0, c1, strata_ids=strata, n_resamples=10000, seed=42
        )
        res["few_cluster_degenerate_check_10k"] = paired_bootstrap_ci(
            c0, c1, cluster_ids=strata, n_resamples=10000, seed=42
        )
    if doc_cluster_key is not None:
        clusters = [str(by_id_b[i].get(doc_cluster_key) or i) for i in common_ids]
        res["doc_clustered_bootstrap_10k"] = paired_bootstrap_ci(
            c0, c1, cluster_ids=clusters, n_resamples=10000, seed=42
        )
    return res


def run_task_1_3_stats_correction() -> dict[str, Any]:
    e00_finqa = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "finqa_dev_200_zeroshot.json")["results"]
    e00_gsm = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "gsm8k_dev_150.json")["results"]
    e00_fin_th = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "finqa_dev_50_thinking.json")["results"]
    e00_gsm_th = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "gsm8k_dev_30_thinking.json")["results"]

    # Wait: check where E00 FINESSE-30 & MMLU-50 live (reports/stage1/e00 vs reports/stage1/stage1_metrics.json)
    s1_meta = _load_json(REPO_ROOT / "reports" / "stage1" / "stage1_metrics.json")

    e01_dir = REPO_ROOT / "experiments" / "stage1_e01_d1_seed42" / "evals" / "ep2p0_step250"
    e02_dir = REPO_ROOT / "experiments" / "stage1_e02_d2_seed42" / "evals" / "ep2p0_step250"

    e01_finqa = _load_json(e01_dir / "finqa_dev_200.json")["results"]
    e02_finqa = _load_json(e02_dir / "finqa_dev_200.json")["results"]
    e01_gsm = _load_json(e01_dir / "gsm8k_dev_150.json")["results"]
    e02_gsm = _load_json(e02_dir / "gsm8k_dev_150.json")["results"]
    e01_finesse = _load_json(e01_dir / "finesse_dev_30.json")["results"]
    e02_finesse = _load_json(e02_dir / "finesse_dev_30.json")["results"]
    e01_mmlu = _load_json(e01_dir / "mmlu_val_50.json")["results"]
    e02_mmlu = _load_json(e02_dir / "mmlu_val_50.json")["results"]
    e01_fin_th = _load_json(e01_dir / "finqa_dev_50_thinking.json")["results"]
    e02_fin_th = _load_json(e02_dir / "finqa_dev_50_thinking.json")["results"]
    e01_gsm_th = _load_json(e01_dir / "gsm8k_dev_30_thinking.json")["results"]
    e02_gsm_th = _load_json(e02_dir / "gsm8k_dev_30_thinking.json")["results"]

    # Stage 0 E00 FINESSE-30 & MMLU-50 paths
    e00_finesse_path = REPO_ROOT / "reports" / "stage0" / "rescored" / "base_finesse.json"
    if not e00_finesse_path.exists():
        e00_finesse_path = REPO_ROOT / "reports" / "stage0" / "baseline_finesse_dev_30.json"
    e00_mmlu_path = REPO_ROOT / "reports" / "stage0" / "baseline_mmlu_val_50.json"

    comparisons: dict[str, Any] = {
        "E01_vs_E02_FinQA_200_semantic": _paired_summary(
            "E01_ep2 -> E02_ep2 (FinQA-200 semantic)",
            e01_finqa,
            e02_finqa,
            metric_key="semantic_correct",
            doc_cluster_key="doc_id",
        ),
        "E01_vs_E02_GSM8K_150_semantic": _paired_summary(
            "E01_ep2 -> E02_ep2 (GSM8K-150 semantic)",
            e01_gsm,
            e02_gsm,
            metric_key="semantic_correct",
        ),
        "E01_vs_E02_FinQA_50_thinking_semantic": _paired_summary(
            "E01_ep2 -> E02_ep2 (FinQA-50 Thinking semantic)",
            e01_fin_th,
            e02_fin_th,
            metric_key="semantic_correct",
            doc_cluster_key="doc_id",
        ),
        "E01_vs_E02_GSM8K_30_thinking_semantic": _paired_summary(
            "E01_ep2 -> E02_ep2 (GSM8K-30 Thinking semantic)",
            e01_gsm_th,
            e02_gsm_th,
            metric_key="semantic_correct",
        ),
        "E01_vs_E02_FINESSE_30_semantic": _paired_summary(
            "E01_ep2 -> E02_ep2 (FINESSE-30 semantic, 5x6)",
            e01_finesse,
            e02_finesse,
            metric_key="semantic_correct",
            strata_key="doc_id",
        ),
        "E01_vs_E02_MMLU_50_loglik": _paired_summary(
            "E01_ep2 -> E02_ep2 (MMLU-50 log-lik)",
            e01_mmlu,
            e02_mmlu,
            metric_key="correct",
        ),
        "E00_vs_E02_GSM8K_30_thinking_semantic": _paired_summary(
            "E00 -> E02_ep2 (GSM8K-30 Thinking semantic)",
            e00_gsm_th,
            e02_gsm_th,
            metric_key="semantic_correct",
        ),
        "E00_vs_E02_FinQA_50_thinking_semantic": _paired_summary(
            "E00 -> E02_ep2 (FinQA-50 Thinking semantic)",
            e00_fin_th,
            e02_fin_th,
            metric_key="semantic_correct",
            doc_cluster_key="doc_id",
        ),
    }

    if e00_finesse_path.exists():
        e00_finesse = _load_json(e00_finesse_path)["results"]
        comparisons["E00_vs_E01_FINESSE_30_semantic"] = _paired_summary(
            "E00 -> E01_ep2 (FINESSE-30 semantic, 5x6)",
            e00_finesse,
            e01_finesse,
            metric_key="semantic_correct",
            strata_key="doc_id",
        )
        comparisons["E00_vs_E02_FINESSE_30_semantic"] = _paired_summary(
            "E00 -> E02_ep2 (FINESSE-30 semantic, 5x6)",
            e00_finesse,
            e02_finesse,
            metric_key="semantic_correct",
            strata_key="doc_id",
        )
    if e00_mmlu_path.exists():
        e00_mmlu = _load_json(e00_mmlu_path)["results"]
        comparisons["E00_vs_E01_MMLU_50_loglik"] = _paired_summary(
            "E00 -> E01_ep2 (MMLU-50 log-lik)",
            e00_mmlu,
            e01_mmlu,
            metric_key="correct",
        )
        comparisons["E00_vs_E02_MMLU_50_loglik"] = _paired_summary(
            "E00 -> E02_ep2 (MMLU-50 log-lik)",
            e00_mmlu,
            e02_mmlu,
            metric_key="correct",
        )

    e01_meta = _load_json(REPO_ROOT / "experiments" / "stage1_e01_d1_seed42" / "run_metadata.json")
    e02_meta = _load_json(REPO_ROOT / "experiments" / "stage1_e02_d2_seed42" / "run_metadata.json")

    return {
        "caveats": {
            "single_seed_exploratory": "All Stage 1 metrics derive from a single seed (seed=42) on small dev/val subsets; p-values and CIs reflect item-level sampling variability within that seed and do not quantify training-seed variance.",
            "finesse_30_5x6_bootstrap": "FINESSE-30 contains 5 categories x 6 items = 30 total. Resampling among only 5 clusters collapses bootstrap variance when subset deltas are uniform (producing a misleading [0, 0] CI for E02 vs E00). Stratified item-level paired bootstrap + McNemar exact test avoids this artifact, while remaining underpowered at n=30.",
            "mmlu_loglik_caveat": "MMLU-50 is evaluated via 5-shot MC log-likelihood (`evaluate_mc_loglik_hf`), NOT free-form generation. Zero delta on MMLU log-likelihood indicates static factual log-odds ranking did not shift cleanly on those 50 items; it does NOT prove zero catastrophic forgetting across general knowledge or generative reasoning.",
            "d1_vs_d2_supervised_token_mismatch": "D1 and D2 share the exact same 1,000 FinQA examples, but D1 supervises only the answer span whereas D2 supervises full step-by-step DSL traces + answer, resulting in ~6.8x more supervised tokens per epoch.",
        },
        "d1_vs_d2_training_comparison": {
            "e01_d1": {
                "supervised_tokens_per_epoch": e01_meta.get("supervised_tokens_total"),
                "non_pad_tokens_per_epoch": e01_meta.get("non_pad_tokens_total"),
                "lora_delta_norm_after": e01_meta.get("lora_delta_norm_after"),
                "final_ce_loss": e01_meta.get("final_ce_loss"),
                "eval_metric_source": s1_meta.get("runs", {}).get("E01_d1_ep2p0"),
            },
            "e02_d2": {
                "supervised_tokens_per_epoch": e02_meta.get("supervised_tokens_total"),
                "non_pad_tokens_per_epoch": e02_meta.get("non_pad_tokens_total"),
                "lora_delta_norm_after": e02_meta.get("lora_delta_norm_after"),
                "final_ce_loss": e02_meta.get("final_ce_loss"),
                "eval_metric_source": s1_meta.get("runs", {}).get("E02_d2_ep2p0"),
            },
        },
        "paired_comparisons": comparisons,
    }


def main() -> None:
    out_dir = REPO_ROOT / "reports" / "stage2_3"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_manifest_rows = _load_jsonl(REPO_ROOT / "data" / "manifests" / "stage1" / "finqa_dev_quick_200.jsonl")
    finqa_dev_manifest = {row["id"]: row for row in dev_manifest_rows}

    # Strictly read ONLY data/raw/finqa/dev.json (never test.json)
    raw_dev = _load_json(REPO_ROOT / "data" / "raw" / "finqa" / "dev.json")
    finqa_raw_dev_tables = {str(ex["id"]): ex["table"] for ex in raw_dev if "id" in ex and "table" in ex}

    t11 = run_task_1_1_program_faithfulness(finqa_dev_manifest, finqa_raw_dev_tables)
    (out_dir / "task1_program_faithfulness.json").write_text(json.dumps(t11, indent=2), encoding="utf-8")

    t12 = run_task_1_2_scorer_sensitivity(finqa_dev_manifest)
    (out_dir / "task1_scorer_sensitivity.json").write_text(json.dumps(t12, indent=2), encoding="utf-8")

    t13 = run_task_1_3_stats_correction()
    (out_dir / "task1_stats_correction.json").write_text(json.dumps(t13, indent=2), encoding="utf-8")

    print("[ok] Wrote Task 1.1–1.3 zero-GPU diagnostics to reports/stage2_3/", flush=True)


if __name__ == "__main__":
    main()
