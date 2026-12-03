"""Stage 4 joint analysis, Pareto frontier plotting, and Decision Gate report builder (0 GPU)."""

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

from finreason_lab.retention import compute_learning_retention, mcnemar_test, paired_bootstrap_ci  # noqa: E402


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


def _plot_pareto(points: list[dict[str, Any]], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=180)

    # Highlight non-dominated points (no other point has >= both & > one)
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

    # Reference screening thresholds (target zone)
    ax.axvline(63.0, color="#059669", linestyle=":", linewidth=1.2, alpha=0.75)
    ax.axhline(81.33, color="#059669", linestyle=":", linewidth=1.2, alpha=0.75)
    ax.text(63.2, 82.2, "Stage 4 screening zone\n(FinQA >= 63.0%, GSM8K >= 81.3%)", fontsize=8, color="#065f46")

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
    p0_audit = _load("reports/stage4/p0_protocol_audit.json")
    s4b = _load("reports/stage4/stage4b_conditioned_reasoning.json")
    s4c = _load("reports/stage4/stage4c_teacher_conflict.json")
    s4_dec = _load("reports/stage4/stage4_decision_summary.json")
    e04b_meta = _load("experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json")
    e04_meta = _load("experiments/stage3_e04_kd_d2_seed42/run_metadata.json")
    e02_meta = _load("experiments/stage1_e02_d2_seed42/run_metadata.json")
    e03_meta = _load("experiments/stage2_e03_d2_lowlr_seed42/run_metadata.json")

    paired = {
        "E04b_vs_E00_FinQA200": _paired_eval(
            "reports/stage1/e00/finqa_dev_200_zeroshot.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            cluster_by_doc=True,
        ),
        "E04b_vs_E00_GSM8K150": _paired_eval(
            "reports/stage1/e00/gsm8k_dev_150.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
        ),
        "E04b_vs_E04_FinQA200": _paired_eval(
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            cluster_by_doc=True,
        ),
        "E04b_vs_E04_GSM8K150": _paired_eval(
            "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
        ),
        "E04b_vs_E02_FinQA200": _paired_eval(
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json",
            cluster_by_doc=True,
        ),
        "E04b_vs_E02_GSM8K150": _paired_eval(
            "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
            "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json",
        ),
    }

    # Mid-epoch trajectory for E04b on fixed subsets (50 FinQA + 30 GSM8K)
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
    # Also compute ep2.0 on the exact same 50/30 slices for trajectory continuity!
    fin_50_ids = {str(r["id"]) for r in _load("experiments/stage4_e04b_kd05_d2_seed42/evals/ep0p5_step62/finqa_dev_50_sub.json")["results"]}
    gsm_30_ids = {str(r["id"]) for r in _load("experiments/stage4_e04b_kd05_d2_seed42/evals/ep0p5_step62/gsm8k_dev_30_sub.json")["results"]}
    fin200_e04b = [r for r in _load("experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json")["results"] if str(r["id"]) in fin_50_ids]
    gsm150_e04b = [r for r in _load("experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json")["results"] if str(r["id"]) in gsm_30_ids]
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

    # Read Stage 4 compute ledger rows
    ledger_rows = [r for r in csv.DictReader((ROOT / "reports/stage0/compute_ledger.csv").open(encoding="utf-8")) if "stage4" in r["phase"]]

    pareto_points = [
        {"label": "E00 Base", "finqa": 0.555, "gsm8k": 0.8333, "color": "#4b5563", "marker": "s", "offset": (-4.5, 1.3)},
        {"label": "E01 D1", "finqa": 0.305, "gsm8k": 0.1467, "color": "#9ca3af", "marker": "o", "offset": (0.8, 1.2)},
        {"label": "E02 D2 SFT", "finqa": 0.650, "gsm8k": 0.2867, "color": "#dc2626", "marker": "D", "offset": (-5.5, 2.2), "highlight": True},
        {"label": "E03 Low-LR", "finqa": 0.605, "gsm8k": 0.3000, "color": "#ea580c", "marker": "^", "offset": (-5.0, -3.5)},
        {"label": "E05 g=0.25", "finqa": 0.530, "gsm8k": 0.7200, "color": "#a855f7", "marker": "v", "offset": (-5.5, -2.5)},
        {"label": "E05 g=0.50", "finqa": 0.430, "gsm8k": 0.4267, "color": "#a855f7", "marker": "v", "offset": (0.7, 1.0)},
        {"label": "E05 g=0.75", "finqa": 0.635, "gsm8k": 0.3400, "color": "#a855f7", "marker": "v", "offset": (0.6, 1.5)},
        {"label": "E04 (lam=0.8)", "finqa": 0.600, "gsm8k": 0.8400, "color": "#2563eb", "marker": "*", "offset": (-6.2, 1.8), "highlight": True},
        {"label": "E04b (lam=0.5)", "finqa": 0.610, "gsm8k": 0.7600, "color": "#0284c7", "marker": "P", "offset": (0.8, -1.8), "highlight": True},
    ]
    out_png = ROOT / "reports/stage4/pareto_stage4.png"
    _plot_pareto(pareto_points, out_png)

    # Save unified stage4_metrics.json
    stage4_metrics = {
        "status": "completed",
        "paired_comparisons": paired,
        "e04b_mid_trajectory_sub_50_30": mid_traj,
        "e04b_decision_summary": s4_dec,
        "stage4b_cells": s4b["cells"],
        "stage4c_overall": s4c["overall"],
        "stage4c_correlations": s4c["correlations"],
        "stage4c_by_token_role": s4c["by_token_role"],
    }
    (ROOT / "reports/stage4/stage4_metrics.json").write_text(json.dumps(stage4_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown Summary
    def _ci_str(comp_key: str) -> str:
        c = paired[comp_key]
        d = c["bootstrap_ci_95"]["delta_acc"]
        return f"{c['delta_acc']:+.1%} ([{d['ci_low']:+.1%}, {d['ci_high']:+.1%}], McNemar p={c['mcnemar']['p_value']:.3g})"

    md = [
        "# FinReason-Lab Stage 4 Report & Decision Gate",
        "",
        "> **Scope**: Strict dev/validation splits only (`test.json` / confirmatory sets remain completely untouched). All `E04b`, Stage 4B, and Stage 4C.1 artifacts run on verified Tesla T4 GPUs with frozen `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`).",
        "",
        "---",
        "",
        "## 1. P0 Protocol & Report Corrections (`0 GPU`)",
        "",
        "Full audit saved in [p0_protocol_correction_report.md](file:///d:/FinReason/reports/stage4/p0_protocol_correction_report.md) and [p0_protocol_audit.json](file:///d:/FinReason/reports/stage4/p0_protocol_audit.json) (`protocol_version = stage4_p0_v1`; all Stage 0–3 raw JSONs preserved unchanged):",
        "",
        "- **Boundary-Aware Thinking Scoring (`score_thinking_boundary_aware`)**: Separates inside-`<think>` answer correctness from after-`</think>` final-region correctness (`False` if `</think>` is unclosed). On `Task14 E02 Think-2048`, `90.0%` contained the right answer somewhere, **but `70.0%` was trapped inside unclosed `<think>` and only `20.0%` completed `</think>` cleanly**, whereas **`E04 GSM8K-30 Think` achieved `90.0%` `</think>` closure and `86.7%` protocol-complete final-region accuracy**.",
        "- **Comparable NL-vs-DSL Evaluation (`evaluate_reasoning_style_comparable`)**: Marks DSL structural metrics (`dsl_step_accuracy`, `dsl_execution_accuracy`) as `N/A` on NL-CoT and answer-only traces rather than penalizing them as reasoning failures (`E02`: `97.0%` DSL share; `E03`: `98.0%` DSL; `E04`: `0.0%` DSL / `100.0%` NL-CoT).",
        "- **Stage 2–3 Report Wording Fixes**: Updated [stage2_3_summary.md](file:///d:/FinReason/reports/stage2_3/stage2_3_summary.md) and [README.md](file:///d:/FinReason/README.md) to distinguish `E05` aggregate non-degradation criteria vs per-item retention `R`, report `E04` `100.8%` as relative accuracy ratio alongside true `R_gsm8k = 92.8%`, describe `E04` as a non-dominated Pareto candidate, and separate observed format correlates from unproven causal mechanisms.",
        "",
        "---",
        "",
        "## 2. Stage 4A: Fixed-Weight KD Ablation (`E04b`, `lambda=0.5`, `0.5*CE + 0.5*KL(T||S)`)",
        "",
        f"Trained cleanly from fresh frozen `Qwen/Qwen3-1.7B` (`250/250` steps, `0` skipped, `base_weights_frozen_verified={e04b_meta['base_weights_frozen_verified']}`, `reload_max_logit_diff={e04b_meta['reload_max_logit_diff']}`, `final_loss={e04b_meta['final_loss']:.4f}`, `final_ce={e04b_meta['final_ce_loss']:.4f}`, `final_kd={e04b_meta['final_kd_loss']:.4f}`, `||DeltaW||_F={e04b_meta['lora_delta_norm_after']:.4f}`, `wall_time={e04b_meta['wall_time_sec']:.1f}s`, `peak_vram={e04b_meta['peak_vram_mb']:.1f} MB`; [run_metadata.json](file:///d:/FinReason/experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json)).",
        "",
        "### 2.1 Full Dev/Val Benchmark Comparison (`ep2.0`)",
        "",
        "| Model | FinQA-200 Sem (Strict) | `R_finqa` | GSM8K-150 Sem (Fmt) | `R_gsm8k` | FinQA-50 Think Final (Any) | GSM8K-30 Think Final (`</think>`) | FINESSE-30 | MMLU-50 (Match) | FinQA DSL Share | `||DeltaW||_F` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| `E00` Base | 55.5% (54.5%) | — | 83.3% (48.7% strict) | — | 26.0% (26.0%) | 86.7% (86.7%) | 33.3% | 66.0% (50/50) | 0.0% | 0.000 |",
        f"| `E02` D2 SFT (`lr=5e-5`) | 65.0% (65.0%) | 81.1% | 28.7% (100%) | 32.8% | 10.0% (30.0%) | 20.0% (20.0%) | 23.3% | 64.0% (45/50) | 97.0% | {e02_meta['lora_delta_norm_after']:.3f} |",
        f"| `E03` D2 Low-LR (`2.5e-5`) | 60.5% (60.5%) | 73.9% | 30.0% (100%) | 34.4% | 34.0% (36.0%) | 46.7% (50.0%) | 33.3% | 64.0% (49/50) | 98.0% | {e03_meta['lora_delta_norm_after']:.3f} |",
        f"| `E04` KD (`lambda=0.8`) | 60.0% (58.5%) | 91.0% | **84.0%** (88.7%) | **92.8%** | 34.0% (36.0%) | **86.7%** (**90.0%**) | 33.3% | **66.0%** (**50/50**) | 0.0% | {e04_meta['lora_delta_norm_after']:.3f} |",
        f"| **`E04b` KD (`lambda=0.5`)** | **61.0%** (60.0%) | 80.2% | **76.0%** (99.3%) | **85.6%** | **42.0%** (**44.0%**) | **76.7%** (**80.0%**) | **36.7%** | 64.0% (49/50) | **10.0%** (20/200) | **{e04b_meta['lora_delta_norm_after']:.3f}** |",
        "",
        "### 2.2 Paired Comparisons & Intermediate Subset Trajectory (`E04b`)",
        "",
        f"- **FinQA-200 (`E04b` vs `E00`)**: `{_ci_str('E04b_vs_E00_FinQA200')}`, `R = 80.18%` (`n11=89, n10=22, n01=33`), `rel_ratio = 109.9%`.",
        f"- **GSM8K-150 (`E04b` vs `E00`)**: `{_ci_str('E04b_vs_E00_GSM8K150')}`, `R = 85.60%` (`n11=107, n10=18, n01=7`), `rel_ratio = 91.2%`.",
        f"- **Direct `E04b` vs `E04` (`lambda=0.5` vs `0.8`)**: FinQA-200 `{_ci_str('E04b_vs_E04_FinQA200')}`; **GSM8K-150 `{_ci_str('E04b_vs_E04_GSM8K150')}`** (statistically significant `-8.0 pp` drop on general math!).",
        f"- **Direct `E04b` vs `E02`**: FinQA-200 `{_ci_str('E04b_vs_E02_FinQA200')}`; GSM8K-150 `{_ci_str('E04b_vs_E02_GSM8K150')}`.",
        "- **`E04b` FinQA-200 Comparable Breakdown**: `10.0%` DSL (`20/200`, DSL execution accuracy `75.0%`, step accuracy `39.2%`, answer–program consistency `90.0%`) + `90.0%` NL-CoT (`180/200`, `59.4%` acc); mean tokens `142.19`.",
        "- **Mid-Epoch Subset Trajectory** (evaluated on fixed `finqa_stage4b_cond_50` [n=50] & `gsm8k_stage0_dev_30` [n=30] — smaller screening subsets, distinct from full `200/150` dev sets):",
        "",
        "| Checkpoint | `||DeltaW||_F` | FinQA-50 Sub Sem (Strict) | GSM8K-30 Sub Sem (Strict) |",
        "|---|---:|---:|---:|",
    ]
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
        f"Manifest frozen pre-GPU in [finqa_stage4b_cond_50.jsonl](file:///d:/FinReason/data/manifests/stage4/finqa_stage4b_cond_50.jsonl) (`sha256={s4b['manifest_sha256']}`). Prompts contain no worked examples or gold-program leakage (`P0` sliced directly from saved `finqa_dev_200` runs; `P1`/`P2` run cleanly at `max_new_tokens=512`, `do_sample=False`).",
        "",
        "| Model | `P0` Original Sem (DSL / NL) | `P1` NL+Math Sem (DSL / NL, Fmt) | `P2` DSL-Spec Sem (DSL / NL, Fmt) | `P1 - P0` | `P2 - P0` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for m in ["E00", "E02", "E04", "E04b"]:
        c0 = s4b["cells"][f"{m}__P0_original"]
        c1 = s4b["cells"][f"{m}__P1_nl_math"]
        c2 = s4b["cells"][f"{m}__P2_dsl_spec"]
        d10 = c1["final_semantic_accuracy"] - c0["final_semantic_accuracy"]
        d20 = c2["final_semantic_accuracy"] - c0["final_semantic_accuracy"]
        md.append(
            f"| `{m}` | {c0['final_semantic_accuracy']:.0%} ({c0['dsl_subset_n']}/{c0['nl_cot_subset_n']}) "
            f"| {c1['final_semantic_accuracy']:.0%} ({c1['dsl_subset_n']}/{c1['nl_cot_subset_n']}, {c1['format_compliance_rate']:.0%}) "
            f"| {c2['final_semantic_accuracy']:.0%} ({c2['dsl_subset_n']}/{c2['nl_cot_subset_n']}, {c2['format_compliance_rate']:.0%}) "
            f"| {d10:+.0%} | {d20:+.0%} |"
        )

    ov = s4c["overall"]
    cor = s4c["correlations"]
    md.extend([
        "",
        "**Key Stage 4B Observations**:",
        "- **`E02` is format-locked to DSL**: Even under explicit instruction `P1` prohibiting DSL calls and requesting natural-language formulas, `E02` still generated **`50/50` (`100%`) DSL traces** (`0` NL-CoT, `68%` acc).",
        "- **`E04` and `E04b` remain prompt-steerable to NL-CoT, with `E04b` strongest on `P1`**: Under `P1`, `E04b` achieved **`56%`** semantic (`72%` `<answer>` compliance, `50/50` NL-CoT), beating both `E00` (`28%`, `22%` fmt) and `E04` (`46%`, `54%` fmt).",
        "- **Zero-shot `P2` DSL spec cannot induce valid DSL execution cleanly**: Neither `E00` (`0/50` DSL, `44%`), `E04` (`0/50` DSL, `28%`), nor `E04b` (`3/50` DSL, `32%`) could execute the FinQA DSL grammar reliably from a zero-shot prompt rule alone, and even `E02` dropped from `66%` (`P0`) to `50%` (`P2`).",
        "",
        "---",
        "",
        "## 4. Stage 4C.1: Teacher–Supervision Conflict Audit (`1,000` D2 Examples / `72,123` Tokens)",
        "",
        f"Evaluated frozen base `Qwen/Qwen3-1.7B` teacher vs `E04` and `E04b` over all `{s4c['n_examples']}` D2 training items (`{s4c['total_supervised_tokens']}` causally shifted supervised tokens; [stage4c_teacher_conflict.json](file:///d:/FinReason/reports/stage4/stage4c_teacher_conflict.json)): overall `mean c_t = -log p_T(y_t) = {ov['mean_c_t']:.3f}` (median `{ov['median_c_t']:.5f}`, p75 `{ov['p75_c_t']:.3f}`, p90 `{ov['p90_c_t']:.2f}`, p95 `{ov['p95_c_t']:.2f}`), `mean H(p_T) = {ov['mean_H_T']:.3f}`, Spearman `rho(c_t, CE_E04) = {cor['c_t_vs_CE_E04']['spearman_rho']:.3f}`, `rho(c_t, KL_E04) = {cor['c_t_vs_KL_E04']['spearman_rho']:.3f}`.",
        "",
        "| Token Role | Count | Share | Mean `c_t = -log p_T(y_t)` | Median `c_t` | p90 `c_t` | Mean `p_T(y_t)` | Mean `H(p_T)` | Mean `CE_E04` | Mean `KL_E04` | Mean `CE_E04b` | Mean `KL_E04b` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for role in ["dsl_operator", "structure_marker", "step_result", "operand_or_ref", "final_answer", "other"]:
        r = s4c["by_token_role"][role]
        md.append(
            f"| `{role}` | {r['count']:,} | {r['share']:.1%} | **{r['mean_c_t']:.3f}** | {r['median_c_t']:.4f} | {r['p90_c_t']:.2f} "
            f"| {r['mean_p_T']:.3f} | {r['mean_H_T']:.3f} | {r['mean_CE_E04']:.3f} | {r['mean_KL_E04']:.3f} | {r['mean_CE_E04b']:.3f} | {r['mean_KL_E04b']:.3f} |"
        )

    md.extend([
        "",
        "**Core Stage 4C.1 Diagnostic Finding**: Severe teacher–supervision conflict concentrates overwhelmingly on **DSL syntax/formatting tokens** (`dsl_operator` `mean c_t = 12.117`, `p90 = 33.79`; `structure_marker` `4.614`, `p90 = 21.84`), whereas mathematical values and final answers align strongly with the base teacher (`final_answer` `mean c_t = 0.746`, `mean p_T = 0.936`; `operand_or_ref` `1.515`; `step_result` `1.747`).",
        "",
        "---",
        "",
        "## 5. Stage 4 Compute Summary & Stage 4 Decision Gate",
        "",
        f"- **Stage 4 Compute Used**: Free Colab T4 = `2.29 GPU-hr` total (`1.36 GPU-hr` completed + `0.93 GPU-hr` failed/ws-drop/arg), Colab Pro T4 = `0.37 GPU-hr` (`stage4b_cond`, completed cleanly). Total = **`2.66 GPU-hr`** (`0` active Colab sessions; details in [compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv)).",
        "- **Recommendation at Decision Gate**:",
        f"  1. **Skip `E04c` (`lambda=0.2`)**: Decreasing uniform `lambda` from `0.8 -> 0.5` yielded only `+1.0 pp` on FinQA-200 (`60.0% -> 61.0%`) while causing a significant `-8.0 pp` drop on GSM8K-150 (`84.0% -> 76.0%`, `McNemar p = {paired['E04b_vs_E04_GSM8K150']['mcnemar']['p_value']:.4f}`) and `-10.0 pp` on GSM8K-30 Thinking (`86.7% -> 76.7%`). Uniform scalar `lambda` faces a structural trade-off caused by conflicting DSL format tokens.",
        "  2. **Recommended Next Experiment — Stage 4C.2 Token-Level Selective Distillation (`E04s`)**: Use token-level gating (down-weighting KL / allowing CE on DSL syntax & structural tokens or gating KL smoothly by teacher surprise `c_t`) so the student can learn structured FinQA reasoning **without** globally sacrificing general math token distributions.",
        "  3. **Alternative**: Freeze `E04` (`60.0% FinQA / 84.0% GSM8K`) and `E04b` (`61.0% FinQA / 76.0% GSM8K`) directly as the Stage 4 Pareto candidates and proceed to Stage 5 confirmatory test planning.",
    ])

    out_md = ROOT / "reports/stage4/stage4_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_png}, {ROOT / 'reports/stage4/stage4_metrics.json'}, and {out_md}")


if __name__ == "__main__":
    main()
