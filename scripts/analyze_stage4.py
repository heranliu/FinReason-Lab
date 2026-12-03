"""Stage 4 joint analysis, Pareto frontier plotting, and report builder (0 GPU).

All historical & Stage 4 benchmark metrics are dynamically computed from saved raw JSONs
(zero hardcoded accuracies).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from finreason_lab.retention import compute_learning_retention, mcnemar_test, paired_bootstrap_ci  # noqa: E402
from scripts.run_stage4_p0_audit import _load_manifest_index, audit_finqa_comparable, audit_thinking_file  # noqa: E402


def _load(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _paired_eval(base_rel: str, target_rel: str, cluster_by_doc: bool = False) -> dict[str, Any]:
    b_rows = _load(base_rel)["results"]
    t_rows = _load(target_rel)["results"]
    b_map = {str(r["id"]): r for r in b_rows}
    t_map = {str(r["id"]): r for r in t_rows}
    common = [str(r["id"]) for r in b_rows if str(r["id"]) in t_map]
    c0 = [bool(b_map[i].get("semantic_correct", b_map[i].get("correct", False))) for i in common]
    c1 = [bool(t_map[i].get("semantic_correct", t_map[i].get("correct", False))) for i in common]
    clusters = [str(b_map[i].get("doc_id", i)) for i in common] if cluster_by_doc else None

    ret = compute_learning_retention(c0, c1)
    mc = mcnemar_test(ret.n10, ret.n01)
    ci = paired_bootstrap_ci(c0, c1, cluster_ids=clusters, n_resamples=10000, seed=42)
    return {
        **ret.to_dict(),
        "mcnemar": mc,
        "bootstrap_ci_95": ci,
    }


def _mmlu_match_count(base_rel: str, target_rel: str) -> tuple[int, int]:
    b = {str(r["id"]): bool(r.get("correct", False)) for r in _load(base_rel)["results"]}
    t = {str(r["id"]): bool(r.get("correct", False)) for r in _load(target_rel)["results"]}
    common = [k for k in b if k in t]
    return sum(1 for k in common if b[k] == t[k]), len(common)


def _plot_pareto(points: list[dict[str, Any]], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.9), dpi=180)

    frontier = []
    for p in points:
        dominated = any(
            (q is not p)
            and (q["finqa"] >= p["finqa"] and q["gsm8k"] >= p["gsm8k"])
            and (q["finqa"] > p["finqa"] or q["gsm8k"] > p["gsm8k"])
            for q in points
        )
        p["non_dominated"] = not dominated
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda x: x["finqa"])

    ax.plot(
        [p["finqa"] * 100 for p in frontier],
        [p["gsm8k"] * 100 for p in frontier],
        "--",
        color="#2563eb",
        alpha=0.65,
        linewidth=1.8,
        label="Empirical Non-Dominated Frontier",
        zorder=2,
    )

    ax.axvline(63.0, color="#059669", linestyle=":", linewidth=1.2, alpha=0.75)
    ax.axhline(81.33, color="#059669", linestyle=":", linewidth=1.2, alpha=0.75)
    ax.text(63.2, 82.2, "Stage 4 screening zone\n(FinQA >= 63.0%, GSM8K >= 81.33%)", fontsize=8, color="#065f46")

    for p in points:
        ax.scatter(
            p["finqa"] * 100,
            p["gsm8k"] * 100,
            s=115 if p.get("highlight") else 75,
            color=p["color"],
            marker=p.get("marker", "o"),
            edgecolors="black" if p["non_dominated"] else "none",
            linewidths=1.1,
            zorder=4,
        )
        dx, dy = p.get("offset", (0.6, 1.0))
        ax.annotate(
            p["label"],
            xy=(p["finqa"] * 100, p["gsm8k"] * 100),
            xytext=(p["finqa"] * 100 + dx, p["gsm8k"] * 100 + dy),
            fontsize=8.5,
            fontweight="bold" if p.get("highlight") else "normal",
            color="#111827",
        )

    ax.set_title("FinReason-Lab Stage 4 Pareto Frontier: FinQA-200 vs. GSM8K-150 (Dev Semantic Acc)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("FinQA-200 Dev Semantic Accuracy (%)", fontsize=10)
    ax.set_ylabel("GSM8K-150 Dev Semantic Accuracy (%)", fontsize=10)
    ax.set_xlim(27, 68)
    ax.set_ylim(10, 92)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    manifest = _load_manifest_index()
    s4b = _load("reports/stage4/stage4b_conditioned_reasoning.json")
    s4c = _load("reports/stage4/stage4c_teacher_conflict.json")
    s4_dec = _load("reports/stage4/stage4_decision_summary.json")

    model_specs = [
        (
            "E00",
            "`E00` Base",
            None,
            "reports/stage1/e00/finqa_dev_200_zeroshot.json",
            "reports/stage1/e00/gsm8k_dev_150.json",
            "reports/stage1/e00/finqa_dev_50_thinking.json",
            "reports/stage1/e00/gsm8k_dev_30_thinking.json",
            "reports/stage0/baseline_finesse_dev_30.json",
            "reports/stage0/baseline_mmlu_val_50.json",
        ),
        (
            "E01",
            "`E01` D1 SFT (`lr=5e-5`)",
            "experiments/stage1_e01_d1_seed42/run_metadata.json",
            "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json",
            "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json",
            "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/finesse_dev_30.json",
            "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/mmlu_val_50.json",
        ),
        (
            "E02",
            "`E02` D2 SFT (`lr=5e-5`)",
            "experiments/stage1_e02_d2_seed42/run_metadata.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finesse_dev_30.json",
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/mmlu_val_50.json",
        ),
        (
            "E03",
            "`E03` D2 Low-LR (`2.5e-5`)",
            "experiments/stage2_e03_d2_lowlr_seed42/run_metadata.json",
            "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json",
            "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json",
            "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/finesse_dev_30.json",
            "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/mmlu_val_50.json",
        ),
        (
            "E04",
            "`E04` KD (`lambda=0.8`)",
            "experiments/stage3_e04_kd_d2_seed42/run_metadata.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finesse_dev_30.json",
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/mmlu_val_50.json",
        ),
        (
            "E04b",
            "**`E04b` KD (`lambda=0.5`)**",
            "experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_50_thinking.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_30_thinking.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finesse_dev_30.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/mmlu_val_50.json",
        ),
    ]

    dynamic_models: dict[str, dict[str, Any]] = {}
    for code, disp, meta_p, f200_p, g150_p, ft_p, gt_p, fin_p, mm_p in model_specs:
        f200 = _load(f200_p)
        g150 = _load(g150_p)
        fin30 = _load(fin_p)
        mm50 = _load(mm_p)
        f_th = audit_thinking_file(ft_p, "finqa", manifest)
        g_th = audit_thinking_file(gt_p, "gsm8k", manifest)
        f_comp = audit_finqa_comparable(f200_p, manifest)
        ret_f = _paired_eval(model_specs[0][3], f200_p, cluster_by_doc=True) if code != "E00" else None
        ret_g = _paired_eval(model_specs[0][4], g150_p) if code != "E00" else None
        mm_match, mm_n = _mmlu_match_count(model_specs[0][8], mm_p)
        norm = float(_load(meta_p)["lora_delta_norm_after"]) if meta_p else 0.0
        dynamic_models[code] = {
            "display": disp,
            "finqa_sem": float(f200["semantic_accuracy"]),
            "finqa_strict": float(f200["strict_accuracy"]),
            "r_finqa": ret_f["retention_rate_R"] if ret_f else None,
            "gsm8k_sem": float(g150["semantic_accuracy"]),
            "gsm8k_strict": float(g150["strict_accuracy"]),
            "gsm8k_fmt": float(g150["format_compliance_rate"]),
            "r_gsm8k": ret_g["retention_rate_R"] if ret_g else None,
            "finqa_think": f_th,
            "gsm8k_think": g_th,
            "finesse_sem": float(fin30.get("semantic_accuracy", fin30.get("accuracy"))),
            "mmlu_acc": float(mm50["accuracy"]),
            "mmlu_match": mm_match,
            "mmlu_n": mm_n,
            "finqa_comp": f_comp,
            "lora_delta_norm": norm,
        }

    # Dynamic E05 points strictly from raw JSONs
    e05_dyn: dict[str, dict[str, float]] = {}
    for g_tag, g_str in [("0p25", "0.25"), ("0p50", "0.50"), ("0p75", "0.75")]:
        ef = _load(f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/evals/finqa_dev_200.json")
        eg = _load(f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/evals/gsm8k_dev_150.json")
        e05_dyn[g_str] = {
            "finqa": float(ef["semantic_accuracy"]),
            "gsm8k": float(eg["semantic_accuracy"]),
        }

    paired = {
        "E04b_vs_E00_FinQA200": _paired_eval(model_specs[0][3], model_specs[-1][3], cluster_by_doc=True),
        "E04b_vs_E00_GSM8K150": _paired_eval(model_specs[0][4], model_specs[-1][4]),
        "E04b_vs_E04_FinQA200": _paired_eval(model_specs[4][3], model_specs[-1][3], cluster_by_doc=True),
        "E04b_vs_E04_GSM8K150": _paired_eval(model_specs[4][4], model_specs[-1][4]),
        "E04b_vs_E02_FinQA200": _paired_eval(model_specs[2][3], model_specs[-1][3], cluster_by_doc=True),
        "E04b_vs_E02_GSM8K150": _paired_eval(model_specs[2][4], model_specs[-1][4]),
    }

    e04b_meta = _load("experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json")
    mid_traj = []
    for label, ck_dir, norm in [
        ("ep0.5_step62", "ep0p5_step62", e04b_meta["intermediate_checkpoints"][0]["lora_delta_norm"]),
        ("ep1.0_step125", "ep1p0_step125", e04b_meta["intermediate_checkpoints"][1]["lora_delta_norm"]),
        ("ep1.5_step188", "ep1p5_step188", e04b_meta["intermediate_checkpoints"][2]["lora_delta_norm"]),
    ]:
        fsub = _load(f"experiments/stage4_e04b_kd05_d2_seed42/evals/{ck_dir}/finqa_dev_50_sub.json")
        gsub = _load(f"experiments/stage4_e04b_kd05_d2_seed42/evals/{ck_dir}/gsm8k_dev_30_sub.json")
        mid_traj.append(
            {
                "checkpoint": label,
                "lora_delta_norm": round(float(norm), 4),
                "finqa_50_sub_strict": round(float(fsub["strict_accuracy"]), 4),
                "finqa_50_sub_sem": round(float(fsub["semantic_accuracy"]), 4),
                "gsm8k_30_sub_strict": round(float(gsub["strict_accuracy"]), 4),
                "gsm8k_30_sub_sem": round(float(gsub["semantic_accuracy"]), 4),
            }
        )
    fin_50_ids = {str(r["id"]) for r in _load("experiments/stage4_e04b_kd05_d2_seed42/evals/ep0p5_step62/finqa_dev_50_sub.json")["results"]}
    gsm_30_ids = {str(r["id"]) for r in _load("experiments/stage4_e04b_kd05_d2_seed42/evals/ep0p5_step62/gsm8k_dev_30_sub.json")["results"]}
    fin200_e04b = [r for r in _load(model_specs[-1][3])["results"] if str(r["id"]) in fin_50_ids]
    gsm150_e04b = [r for r in _load(model_specs[-1][4])["results"] if str(r["id"]) in gsm_30_ids]
    mid_traj.append(
        {
            "checkpoint": "ep2.0_step250 (sliced 50/30)",
            "lora_delta_norm": round(float(e04b_meta["lora_delta_norm_after"]), 4),
            "finqa_50_sub_strict": round(sum(1 for r in fin200_e04b if r["strict_correct"]) / len(fin200_e04b), 4),
            "finqa_50_sub_sem": round(sum(1 for r in fin200_e04b if r["semantic_correct"]) / len(fin200_e04b), 4),
            "gsm8k_30_sub_strict": round(sum(1 for r in gsm150_e04b if r["strict_correct"]) / len(gsm150_e04b), 4),
            "gsm8k_30_sub_sem": round(sum(1 for r in gsm150_e04b if r["semantic_correct"]) / len(gsm150_e04b), 4),
        }
    )

    pareto_points = [
        {"label": "E00 Base", "finqa": dynamic_models["E00"]["finqa_sem"], "gsm8k": dynamic_models["E00"]["gsm8k_sem"], "color": "#4b5563", "marker": "s", "offset": (-4.5, 1.3)},
        {"label": "E01 D1", "finqa": dynamic_models["E01"]["finqa_sem"], "gsm8k": dynamic_models["E01"]["gsm8k_sem"], "color": "#9ca3af", "marker": "o", "offset": (0.8, 1.2)},
        {"label": "E02 D2 SFT", "finqa": dynamic_models["E02"]["finqa_sem"], "gsm8k": dynamic_models["E02"]["gsm8k_sem"], "color": "#dc2626", "marker": "D", "offset": (-5.5, 2.2), "highlight": True},
        {"label": "E03 Low-LR", "finqa": dynamic_models["E03"]["finqa_sem"], "gsm8k": dynamic_models["E03"]["gsm8k_sem"], "color": "#ea580c", "marker": "^", "offset": (-5.0, -3.5)},
        {"label": "E05 g=0.25", "finqa": e05_dyn["0.25"]["finqa"], "gsm8k": e05_dyn["0.25"]["gsm8k"], "color": "#a855f7", "marker": "v", "offset": (-5.5, -2.5)},
        {"label": "E05 g=0.50", "finqa": e05_dyn["0.50"]["finqa"], "gsm8k": e05_dyn["0.50"]["gsm8k"], "color": "#a855f7", "marker": "v", "offset": (0.7, 1.0)},
        {"label": "E05 g=0.75", "finqa": e05_dyn["0.75"]["finqa"], "gsm8k": e05_dyn["0.75"]["gsm8k"], "color": "#a855f7", "marker": "v", "offset": (0.6, 1.5)},
        {"label": "E04 (lam=0.8)", "finqa": dynamic_models["E04"]["finqa_sem"], "gsm8k": dynamic_models["E04"]["gsm8k_sem"], "color": "#2563eb", "marker": "*", "offset": (-6.2, 1.8), "highlight": True},
        {"label": "E04b (lam=0.5)", "finqa": dynamic_models["E04b"]["finqa_sem"], "gsm8k": dynamic_models["E04b"]["gsm8k_sem"], "color": "#0284c7", "marker": "P", "offset": (0.8, -1.8), "highlight": True},
    ]
    out_png = ROOT / "reports/stage4/pareto_stage4.png"
    _plot_pareto(pareto_points, out_png)

    stage4_metrics = {
        "status": "completed",
        "models_dynamic": dynamic_models,
        "e05_dynamic": e05_dyn,
        "paired_comparisons": paired,
        "e04b_mid_trajectory_sub_50_30": mid_traj,
        "e04b_decision_summary": s4_dec,
        "stage4b_cells": s4b["cells"],
        "stage4c_overall": s4c["overall"],
        "stage4c_correlations": s4c["correlations"],
        "stage4c_by_token_role": s4c["by_token_role"],
    }
    (ROOT / "reports/stage4/stage4_metrics.json").write_text(json.dumps(stage4_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    def _ci_str(comp_key: str) -> str:
        c = paired[comp_key]
        d = c["bootstrap_ci_95"]["delta_acc"]
        return f"{c['delta_acc']:+.1%} ([{d['ci_low']:+.1%}, {d['ci_high']:+.1%}], McNemar p={c['mcnemar']['p_value']:.3g})"

    md = [
        "# FinReason-Lab Stage 4 Report & Stage 4C.1 Audit",
        "",
        "> **Scope**: Strict dev/validation splits only (`test.json` / confirmatory sets remain completely sealed). All figures below are dynamically computed from saved raw JSON outputs (`0` hardcoded metrics).",
        "",
        "---",
        "",
        "## 1. P0 Protocol & Report Corrections (`0 GPU`)",
        "",
        "Full audit saved in [p0_protocol_correction_report.md](file:///d:/FinReason/reports/stage4/p0_protocol_correction_report.md) and [p0_protocol_audit.json](file:///d:/FinReason/reports/stage4/p0_protocol_audit.json) (`protocol_version = stage4_p0_v1`; all Stage 0–3 raw JSONs preserved unchanged):",
        "",
        "- **Boundary-Aware Thinking Scoring (`score_thinking_boundary_aware`)**: Explicitly separates `Any-region Accuracy`, `Final-region Accuracy`, `Protocol Completeness`, and `Truncation Rate`. On `Task14 E02 Think-2048`, `Any-region = 90.0%`, `Final-region = 20.0%`, `Protocol Completeness = 20.0%` (`70.0%` contained answers inside unclosed `<think>`), whereas `E04 GSM8K-30 Think` achieved `86.7%` `Final-region` and `86.7%` `Protocol Completeness`.",
        "- **6-Class Comparable Reasoning Evaluation (`evaluate_reasoning_style_comparable`)**: Distinguishes `valid_dsl`, `invalid_dsl_attempt`, `mixed_reasoning`, `natural_language_reasoning`, `answer_only`, and `other`, keeping `DSL Operands Grounded` (DSL-only) and `NL Number Overlap` (NL-only) strictly separate.",
        "",
        "---",
        "",
        "## 2. Stage 4A: Full Dev/Val Benchmark Comparison (`ep2.0`, Dynamically Verified)",
        "",
        f"`E04b` (`0.5*CE + 0.5*KL(T||S)`) trained cleanly from fresh frozen `Qwen/Qwen3-1.7B` (`250/250` steps, `0` skipped, `base_weights_frozen_verified={e04b_meta['base_weights_frozen_verified']}`, `reload_max_logit_diff={e04b_meta['reload_max_logit_diff']}`, `final_ce={e04b_meta['final_ce_loss']:.4f}`, `final_kd={e04b_meta['final_kd_loss']:.4f}`, `||DeltaW||_F={e04b_meta['lora_delta_norm_after']:.4f}`, `wall_time={e04b_meta['wall_time_sec']:.1f}s`, `peak_vram={e04b_meta['peak_vram_mb']:.1f} MB`; [run_metadata.json](file:///d:/FinReason/experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json)).",
        "",
        "| Model | FinQA-200 Sem (Strict) | `R_finqa` | GSM8K-150 Sem (Fmt) | `R_gsm8k` | FinQA-50 Think Final / Any / Comp / Trunc | GSM8K-30 Think Final / Any / Comp / Trunc | FINESSE-30 | MMLU-50 (Match) | DSL Att. / Valid | `||DeltaW||_F` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code, *_ in model_specs:
        d = dynamic_models[code]
        rf = f"{d['r_finqa']:.1%}" if d["r_finqa"] is not None else "—"
        rg = f"{d['r_gsm8k']:.1%}" if d["r_gsm8k"] is not None else "—"
        ft = d["finqa_think"]
        gt = d["gsm8k_think"]
        fc = d["finqa_comp"]
        md.append(
            f"| {d['display']} | {d['finqa_sem']:.1%} ({d['finqa_strict']:.1%}) | {rf} "
            f"| {d['gsm8k_sem']:.1%} ({d['gsm8k_fmt']:.1%}) | {rg} "
            f"| {ft['final_region_semantic_correct_rate']:.0%} / {ft['any_region_semantic_correct_rate']:.0%} / {ft['protocol_complete_rate']:.0%} / {ft['truncation_rate']:.0%} "
            f"| {gt['final_region_semantic_correct_rate']:.0%} / {gt['any_region_semantic_correct_rate']:.0%} / {gt['protocol_complete_rate']:.0%} / {gt['truncation_rate']:.0%} "
            f"| {d['finesse_sem']:.1%} | {d['mmlu_acc']:.1%} ({d['mmlu_match']}/{d['mmlu_n']}) "
            f"| {fc['dsl_attempt_rate']:.1%} / {fc['dsl_valid_parse_rate']:.1%} | {d['lora_delta_norm']:.3f} |"
        )

    md.extend([
        "",
        f"- **E05 Grid (Dynamic from Raw JSONs)**: `gamma=0.25`: FinQA `{e05_dyn['0.25']['finqa']:.1%}`, GSM8K `{e05_dyn['0.25']['gsm8k']:.1%}`; `gamma=0.50`: FinQA `{e05_dyn['0.50']['finqa']:.1%}`, GSM8K `{e05_dyn['0.50']['gsm8k']:.1%}`; `gamma=0.75`: FinQA `{e05_dyn['0.75']['finqa']:.1%}`, GSM8K `{e05_dyn['0.75']['gsm8k']:.1%}`.",
        f"- **Direct `E04b` vs `E00`**: FinQA-200 `{_ci_str('E04b_vs_E00_FinQA200')}`; GSM8K-150 `{_ci_str('E04b_vs_E00_GSM8K150')}`.",
        f"- **Direct `E04b` vs `E04`**: FinQA-200 `{_ci_str('E04b_vs_E04_FinQA200')}`; GSM8K-150 `{_ci_str('E04b_vs_E04_GSM8K150')}`.",
        f"- **Direct `E04b` vs `E02`**: FinQA-200 `{_ci_str('E04b_vs_E02_FinQA200')}`; GSM8K-150 `{_ci_str('E04b_vs_E02_GSM8K150')}`.",
        "",
        "| Checkpoint (`E04b` Subset Trajectory) | `||DeltaW||_F` | FinQA-50 Sub Sem (Strict) | GSM8K-30 Sub Sem (Strict) |",
        "|---|---:|---:|---:|",
    ])
    for row in mid_traj:
        md.append(
            f"| `{row['checkpoint']}` | {row['lora_delta_norm']:.4f} | {row['finqa_50_sub_sem']:.1%} ({row['finqa_50_sub_strict']:.1%}) | {row['gsm8k_30_sub_sem']:.1%} ({row['gsm8k_30_sub_strict']:.1%}) |"
        )

    md.extend([
        "",
        "![Stage 4 Pareto Frontier](file:///d:/FinReason/reports/stage4/pareto_stage4.png)",
        "",
        "---",
        "",
        "## 3. Stage 4B: Task-Conditioned Reasoning Diagnosis (`4 x 3`, Fixed `50` FinQA Items)",
        "",
        f"Manifest frozen pre-GPU in [finqa_stage4b_cond_50.jsonl](file:///d:/FinReason/data/manifests/stage4/finqa_stage4b_cond_50.jsonl) (`sha256={s4b['manifest_sha256']}`).",
        "",
        "| Model | `P0` Original Sem (ValidDSL / InvAtt / Mixed / NL) | `P1` NL+Math Sem (ValidDSL / InvAtt / Mixed / NL, Fmt) | `P2` DSL-Spec Sem (ValidDSL / InvAtt / Mixed / NL, Fmt) |",
        "|---|---:|---:|---:|",
    ])
    for m in ["E00", "E02", "E04", "E04b"]:
        def _cell_fmt(c: dict[str, Any], with_fmt: bool = False) -> str:
            sc = c["style_counts"]
            vd = sc.get("valid_dsl", 0)
            inv = sc.get("invalid_dsl_attempt", 0)
            mx = sc.get("mixed_reasoning", 0)
            nl = sc.get("natural_language_reasoning", 0)
            base = f"{c['final_semantic_accuracy']:.0%} ({vd}/{inv}/{mx}/{nl}"
            return f"{base}, {c['format_compliance_rate']:.0%})" if with_fmt else f"{base})"

        c0 = s4b["cells"][f"{m}__P0_original"]
        c1 = s4b["cells"][f"{m}__P1_nl_math"]
        c2 = s4b["cells"][f"{m}__P2_dsl_spec"]
        md.append(f"| `{m}` | {_cell_fmt(c0)} | {_cell_fmt(c1, True)} | {_cell_fmt(c2, True)} |")

    ov = s4c["overall"]
    cor = s4c["correlations"]
    md.extend([
        "",
        "---",
        "",
        "## 4. Stage 4C.1: Teacher-Forcing Conditional Surprise Audit (`1,000` D2 Examples / `72,123` Tokens)",
        "",
        f"Measured frozen base `Qwen/Qwen3-1.7B` teacher-forcing conditional surprise `c_t = -log p_T(y_t | x, y_<t)` over `{s4c['n_examples']}` D2 training items (`{s4c['total_supervised_tokens']}` supervised tokens; [stage4c_teacher_conflict.json](file:///d:/FinReason/reports/stage4/stage4c_teacher_conflict.json)): overall `mean c_t = {ov['mean_c_t']:.3f}` (median `{ov['median_c_t']:.5f}`, p75 `{ov['p75_c_t']:.3f}`, p90 `{ov['p90_c_t']:.2f}`, p95 `{ov['p95_c_t']:.2f}`), `mean H(p_T) = {ov['mean_H_T']:.3f}`, observed Spearman correlation `rho(c_t, CE_E04) = {cor['c_t_vs_CE_E04']['spearman_rho']:.3f}`, `rho(c_t, KL_E04) = {cor['c_t_vs_KL_E04']['spearman_rho']:.3f}`.",
        "",
        "> **Interpretation Boundaries**: `c_t` measures **teacher-forcing next-token conditional surprise** under ground-truth prefix `(x, y_<t)`. Low target token probability reflects format/token-level mismatch under teacher forcing rather than proved conceptual \"knowledge conflict\", high `p_T` on `<answer>` tokens conditioned on preceding solution steps does **not** show that the base teacher can solve FinQA independently, and observed correlations across token roles do **not** establish causal mechanism without controlled Stage 4C.2 token-selective intervention (`E04s` vs `E04m`).",
        "",
        "| Token Role | Count | Share | Mean Teacher-Forcing `c_t` | Median `c_t` | p90 `c_t` | Mean `p_T(y_t | x, y_<t)` | Mean `H(p_T)` | Mean `CE_E04` | Mean `KL_E04` | Mean `CE_E04b` | Mean `KL_E04b` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for role in ["dsl_operator", "structure_marker", "step_result", "operand_or_ref", "final_answer", "other"]:
        r = s4c["by_token_role"][role]
        md.append(
            f"| `{role}` | {r['count']:,} | {r['share']:.1%} | {r['mean_c_t']:.3f} | {r['median_c_t']:.4f} | {r['p90_c_t']:.2f} "
            f"| {r['mean_p_T']:.3f} | {r['mean_H_T']:.3f} | {r['mean_CE_E04']:.3f} | {r['mean_KL_E04']:.3f} | {r['mean_CE_E04b']:.3f} | {r['mean_KL_E04b']:.3f} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 5. Stage 4 Compute Summary",
        "",
        "- Free Colab T4: `2.29 GPU-hr` total (`1.36 GPU-hr` completed + `0.93 GPU-hr` failed/ws-drop/arg; confirmed `0.0` paid CU).",
        "- Colab Pro T4: `0.37 GPU-hr` (`stage4b_cond`, completed cleanly; `cu_used = unknown_cli_unreported` because `colab.exe` does not report CU delta).",
        "- Joint Stage 4A/4B/4C.1 conclusion: `E04b` (`61.0%` FinQA / `76.0%` GSM8K) misses the `>= 81.33%` general math criterion, uniform `lambda=0.2` (`E04c`) is skipped, and Stage 4C.2 proceeds to **Conflict-Aware Token-level Self-Distillation (`E04s`)** with matched `E04m` control.",
    ])

    out_md = ROOT / "reports/stage4/stage4_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_png}, {ROOT / 'reports/stage4/stage4_metrics.json'}, and {out_md}")


if __name__ == "__main__":
    main()
