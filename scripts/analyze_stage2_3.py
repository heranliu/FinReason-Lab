"""Stage 2–3 Joint Analysis & Pareto Frontier Plotter (Task 5).

Reads ONLY Stage 1–3 dev/validation results and data/raw/finqa/dev.json (NEVER test splits).
Outputs:
  - reports/stage2_3/stage2_3_metrics.json
  - reports/stage2_3/pareto_finqa_vs_gsm8k.png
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from finreason_lab.retention import (  # noqa: E402
    compute_learning_retention,
    mcnemar_test,
    paired_bootstrap_ci,
    stratified_paired_bootstrap_ci,
)
from finreason_lab.verify import verify_generated_dsl_trace  # noqa: E402


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_summary(rep: dict[str, Any]) -> dict[str, Any]:
    if rep.get("task_type") == "mmlu_loglik":
        return {"accuracy": rep["accuracy"], "n_total": rep["n_total"]}
    return {
        "n_total": rep["n_total"],
        "strict_acc": rep.get("strict_accuracy", rep.get("accuracy")),
        "semantic_acc": rep.get("semantic_accuracy", rep.get("accuracy")),
        "format_compliance": rep.get("format_compliance_rate"),
        "truncation_rate": rep.get("truncation_rate"),
        "ambiguous_rate": rep.get("ambiguous_rate"),
    }


def _paired_comparison(
    label: str,
    base_results: list[dict[str, Any]],
    trained_results: list[dict[str, Any]],
    *,
    metric_key: str = "semantic_correct",
    strata_key: str | None = None,
    doc_cluster_key: str | None = None,
) -> dict[str, Any]:
    bm = {r["id"]: r for r in base_results}
    tm = {r["id"]: r for r in trained_results}
    ids = [r["id"] for r in base_results if r["id"] in tm]
    c0 = [bool(bm[i].get(metric_key, bm[i]["correct"])) for i in ids]
    c1 = [bool(tm[i].get(metric_key, tm[i]["correct"])) for i in ids]
    lr = compute_learning_retention(c0, c1)
    mc = mcnemar_test(lr.n10, lr.n01)
    item_ci = paired_bootstrap_ci(c0, c1, cluster_ids=None, n_resamples=10000, seed=42)
    out: dict[str, Any] = {
        "label": label,
        "n_paired": len(ids),
        "matrix": lr.to_dict(),
        "mcnemar": mc,
        "item_paired_bootstrap_10k": item_ci,
    }
    if strata_key is not None:
        strata = [str(bm[i].get(strata_key) or i.split(":")[0]) for i in ids]
        out["stratified_paired_bootstrap_10k"] = stratified_paired_bootstrap_ci(
            c0, c1, strata_ids=strata, n_resamples=10000, seed=42
        )
    if doc_cluster_key is not None:
        clusters = [str(bm[i].get(doc_cluster_key) or i) for i in ids]
        out["doc_clustered_bootstrap_10k"] = paired_bootstrap_ci(
            c0, c1, cluster_ids=clusters, n_resamples=10000, seed=42
        )
    return out


def _dsl_audit(
    eval_path: Path,
    finqa_dev_manifest: dict[str, dict[str, Any]],
    finqa_raw_dev_tables: dict[str, list[list[str]]],
) -> dict[str, Any]:
    rows = _load_json(eval_path)["results"]
    n_total = len(rows)
    n_parsed = 0
    n_all_steps = 0
    n_exe_ok = 0
    n_ap_cons = 0
    n_grounded = 0
    n_rawr = 0
    n_sem = 0
    step_accs: list[float] = []
    unparse_reasons: dict[str, int] = {}

    for row in rows:
        ex_id = row["id"]
        mi = finqa_dev_manifest[ex_id]
        audit = verify_generated_dsl_trace(
            row["raw_output"],
            finqa_raw_dev_tables.get(ex_id),
            mi["prompt"],
            mi["gold_answer"],
            mi.get("gold_exe_ans"),
        )
        if audit["final_semantic_correct"]:
            n_sem += 1
        if audit["program_parsed"]:
            n_parsed += 1
            step_accs.append(float(audit["step_accuracy"]))
            if audit["all_steps_accurate"]:
                n_all_steps += 1
            if audit["execution_correct"]:
                n_exe_ok += 1
            if audit["answer_program_consistent"]:
                n_ap_cons += 1
            if audit["operands_grounded_in_input"]:
                n_grounded += 1
        else:
            err = str(audit.get("error") or "unknown")
            unparse_reasons[err] = unparse_reasons.get(err, 0) + 1
        if audit["right_answer_wrong_reasoning"]:
            n_rawr += 1

    return {
        "n_total": n_total,
        "n_parsed": n_parsed,
        "n_unparseable": n_total - n_parsed,
        "unparseable_reasons": unparse_reasons,
        "program_parse_rate": n_parsed / n_total,
        "mean_step_accuracy_among_parsed": (sum(step_accs) / len(step_accs)) if step_accs else None,
        "all_steps_accurate_rate_overall": n_all_steps / n_total,
        "execution_accuracy_overall": n_exe_ok / n_total,
        "answer_program_consistency_overall": n_ap_cons / n_total,
        "operands_grounded_rate_overall": n_grounded / n_total,
        "final_semantic_accuracy": n_sem / n_total,
        "n_right_answer_wrong_reasoning": n_rawr,
        "right_answer_wrong_reasoning_rate_overall": n_rawr / n_total,
        "right_answer_wrong_reasoning_rate_among_semantic_correct": (n_rawr / n_sem) if n_sem else None,
    }


def main() -> None:
    out_dir = REPO_ROOT / "reports" / "stage2_3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load baselines & experiment metadata
    e00_fin = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "finqa_dev_200_zeroshot.json")
    e00_gsm = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "gsm8k_dev_150.json")
    e00_fin_th = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "finqa_dev_50_thinking.json")
    e00_gsm_th = _load_json(REPO_ROOT / "reports" / "stage1" / "e00" / "gsm8k_dev_30_thinking.json")
    e00_finesse = _load_json(REPO_ROOT / "reports" / "stage0" / "rescored" / "base_finesse.json")
    e00_mmlu = _load_json(REPO_ROOT / "reports" / "stage0" / "baseline_mmlu_val_50.json")

    runs_cfg = [
        ("E01", REPO_ROOT / "experiments" / "stage1_e01_d1_seed42"),
        ("E02", REPO_ROOT / "experiments" / "stage1_e02_d2_seed42"),
        ("E03", REPO_ROOT / "experiments" / "stage2_e03_d2_lowlr_seed42"),
        ("E04", REPO_ROOT / "experiments" / "stage3_e04_kd_d2_seed42"),
    ]
    ckpts = ["ep0p5_step62", "ep1p0_step125", "ep1p5_step188", "ep2p0_step250"]

    dev_manifest_rows = _load_jsonl(REPO_ROOT / "data" / "manifests" / "stage1" / "finqa_dev_quick_200.jsonl")
    finqa_dev_manifest = {row["id"]: row for row in dev_manifest_rows}
    raw_dev = _load_json(REPO_ROOT / "data" / "raw" / "finqa" / "dev.json")
    finqa_raw_dev_tables = {str(ex["id"]): ex["table"] for ex in raw_dev if "id" in ex and "table" in ex}

    experiments: dict[str, Any] = {
        "E00": {
            "lora_delta_norm": 0.0,
            "finqa_200": _extract_summary(e00_fin),
            "gsm8k_150": _extract_summary(e00_gsm),
            "finqa_50_thinking": _extract_summary(e00_fin_th),
            "gsm8k_30_thinking": _extract_summary(e00_gsm_th),
            "finesse_30": _extract_summary(e00_finesse),
            "mmlu_50": _extract_summary(e00_mmlu),
        }
    }

    trajectories: dict[str, list[dict[str, Any]]] = {}
    dsl_audits: dict[str, Any] = {}

    for exp_name, rdir in runs_cfg:
        meta = _load_json(rdir / "run_metadata.json")
        norm_by_step = {int(c["step"]): float(c["lora_delta_norm"]) for c in meta.get("intermediate_checkpoints", [])}
        traj: list[dict[str, Any]] = []
        exp_entry: dict[str, Any] = {
            "training_metadata": {
                "run_id": meta["run_id"],
                "learning_rate": meta["config"]["learning_rate"],
                "use_kd": meta["config"]["use_kd"],
                "kd_weight": meta["config"]["kd_weight"],
                "supervised_tokens_per_epoch": meta.get("supervised_tokens_total"),
                "base_weights_frozen_verified": meta["base_weights_frozen_verified"],
                "reload_max_logit_diff": meta["reload_max_logit_diff"],
                "completed_optimizer_steps": meta["completed_optimizer_steps"],
                "skipped_optimizer_steps": meta["skipped_optimizer_steps"],
                "final_loss": meta["final_loss"],
                "final_ce_loss": meta["final_ce_loss"],
                "final_kd_loss": meta["final_kd_loss"],
                "lora_delta_norm_after": meta["lora_delta_norm_after"],
                "wall_time_sec": meta["wall_time_sec"],
                "peak_vram_mb": meta["peak_vram_mb"],
            },
            "checkpoints": {},
        }
        for ck in ckpts:
            step = int(ck.split("step")[1])
            edir = rdir / "evals" / ck
            if not (edir / "finqa_dev_200.json").exists():
                continue
            f_rep = _load_json(edir / "finqa_dev_200.json")
            g_rep = _load_json(edir / "gsm8k_dev_150.json")
            f_sum = _extract_summary(f_rep)
            g_sum = _extract_summary(g_rep)
            norm = norm_by_step.get(step, float(meta["lora_delta_norm_after"]))
            ck_entry: dict[str, Any] = {
                "step": step,
                "lora_delta_norm": norm,
                "finqa_200": f_sum,
                "gsm8k_150": g_sum,
            }
            if exp_name in ("E02", "E03", "E04"):
                dsl_audits[f"{exp_name}_{ck}"] = _dsl_audit(
                    edir / "finqa_dev_200.json", finqa_dev_manifest, finqa_raw_dev_tables
                )
            for extra_key, fn in [
                ("finqa_50_thinking", "finqa_dev_50_thinking.json"),
                ("gsm8k_30_thinking", "gsm8k_dev_30_thinking.json"),
                ("finesse_30", "finesse_dev_30.json"),
                ("mmlu_50", "mmlu_val_50.json"),
            ]:
                ep = edir / fn
                if ep.exists():
                    ck_entry[extra_key] = _extract_summary(_load_json(ep))
            exp_entry["checkpoints"][ck] = ck_entry
            traj.append(
                {
                    "checkpoint": ck,
                    "step": step,
                    "lora_delta_norm": norm,
                    "finqa_sem": f_sum["semantic_acc"],
                    "finqa_strict": f_sum["strict_acc"],
                    "gsm8k_sem": g_sum["semantic_acc"],
                    "gsm8k_strict": g_sum["strict_acc"],
                }
            )
        experiments[exp_name] = exp_entry
        trajectories[exp_name] = traj

    e05 = _load_json(REPO_ROOT / "experiments" / "stage2_e05_interp_e02_ep2" / "e05_grid_summary.json")
    experiments["E05"] = e05

    # Paired comparisons (E03 & E04 vs E00, and E04 vs E02/E03)
    e02_ep2 = REPO_ROOT / "experiments" / "stage1_e02_d2_seed42" / "evals" / "ep2p0_step250"
    e03_ep2 = REPO_ROOT / "experiments" / "stage2_e03_d2_lowlr_seed42" / "evals" / "ep2p0_step250"
    e04_ep2 = REPO_ROOT / "experiments" / "stage3_e04_kd_d2_seed42" / "evals" / "ep2p0_step250"

    paired: dict[str, Any] = {}
    for model_tag, mdir in [("E03_ep2p0", e03_ep2), ("E04_ep2p0", e04_ep2)]:
        paired[f"E00_vs_{model_tag}_FinQA_200"] = _paired_comparison(
            f"E00 -> {model_tag} (FinQA-200 sem)",
            e00_fin["results"],
            _load_json(mdir / "finqa_dev_200.json")["results"],
            doc_cluster_key="doc_id",
        )
        paired[f"E00_vs_{model_tag}_GSM8K_150"] = _paired_comparison(
            f"E00 -> {model_tag} (GSM8K-150 sem)",
            e00_gsm["results"],
            _load_json(mdir / "gsm8k_dev_150.json")["results"],
        )
        paired[f"E00_vs_{model_tag}_FinQA_50_Thinking"] = _paired_comparison(
            f"E00 -> {model_tag} (FinQA-50 Thinking sem)",
            e00_fin_th["results"],
            _load_json(mdir / "finqa_dev_50_thinking.json")["results"],
            doc_cluster_key="doc_id",
        )
        paired[f"E00_vs_{model_tag}_GSM8K_30_Thinking"] = _paired_comparison(
            f"E00 -> {model_tag} (GSM8K-30 Thinking sem)",
            e00_gsm_th["results"],
            _load_json(mdir / "gsm8k_dev_30_thinking.json")["results"],
        )
        paired[f"E00_vs_{model_tag}_FINESSE_30"] = _paired_comparison(
            f"E00 -> {model_tag} (FINESSE-30 sem)",
            e00_finesse["results"],
            _load_json(mdir / "finesse_dev_30.json")["results"],
            strata_key="doc_id",
        )
        paired[f"E00_vs_{model_tag}_MMLU_50"] = _paired_comparison(
            f"E00 -> {model_tag} (MMLU-50 log-lik)",
            e00_mmlu["results"],
            _load_json(mdir / "mmlu_val_50.json")["results"],
            metric_key="correct",
        )

    for cmp_name, bdir, tdir in [
        ("E02_vs_E04", e02_ep2, e04_ep2),
        ("E03_vs_E04", e03_ep2, e04_ep2),
        ("E02_vs_E03", e02_ep2, e03_ep2),
    ]:
        paired[f"{cmp_name}_FinQA_200"] = _paired_comparison(
            f"{cmp_name} (FinQA-200 sem)",
            _load_json(bdir / "finqa_dev_200.json")["results"],
            _load_json(tdir / "finqa_dev_200.json")["results"],
            doc_cluster_key="doc_id",
        )
        paired[f"{cmp_name}_GSM8K_150"] = _paired_comparison(
            f"{cmp_name} (GSM8K-150 sem)",
            _load_json(bdir / "gsm8k_dev_150.json")["results"],
            _load_json(tdir / "gsm8k_dev_150.json")["results"],
        )

    # Summarize compute ledger
    ledger_rows = list(csv.DictReader((REPO_ROOT / "reports" / "stage0" / "compute_ledger.csv").open(encoding="utf-8")))
    total_paid_cu = sum(float(r.get("cu_used", 0.0) or 0.0) for r in ledger_rows)

    full_metrics = {
        "experiments": experiments,
        "trajectories": trajectories,
        "dsl_faithfulness_audits": dsl_audits,
        "paired_comparisons": paired,
        "compute_summary": {
            "ledger_entries": len(ledger_rows),
            "paid_cu_used_total": total_paid_cu,
        },
    }
    (out_dir / "stage2_3_metrics.json").write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")

    # Generate FinQA-200 vs GSM8K-150 Pareto Frontier figure
    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=200)

    # E00 Base
    e00_x = experiments["E00"]["gsm8k_150"]["semantic_acc"] * 100.0
    e00_y = experiments["E00"]["finqa_200"]["semantic_acc"] * 100.0
    ax.scatter([e00_x], [e00_y], marker="*", s=320, color="#111111", zorder=8, label="E00 Base (Qwen3-1.7B)")
    ax.annotate("E00 Base\n(83.3%, 55.5%)", (e00_x, e00_y), textcoords="offset points", xytext=(-58, -28), fontsize=8.5, fontweight="bold")

    # E01, E02, E03, E04 trajectories
    styles = [
        ("E01", "#8c564b", "v", "--", "E01 Answer-only D1 (lr=5e-5)"),
        ("E02", "#d62728", "s", "-", "E02 DSL Reasoning D2 (lr=5e-5)"),
        ("E03", "#ff7f0e", "D", "-", "E03 Low-LR SFT D2 (lr=2.5e-5)"),
        ("E04", "#2ca02c", "o", "-", "E04 Self-Distillation D2 (0.2 CE + 0.8 KL)"),
    ]
    all_pts: list[tuple[float, float, str]] = [(e00_x, e00_y, "E00")]
    ck_short = {
        "ep0p5_step62": "ep0.5",
        "ep1p0_step125": "ep1.0",
        "ep1p5_step188": "ep1.5",
        "ep2p0_step250": "ep2.0",
    }
    e04_offsets = {
        "ep0p5_step62": (-26, -15),
        "ep1p0_step125": (-18, 8),
        "ep1p5_step188": (-10, -15),
        "ep2p0_step250": (6, 7),
    }
    for ename, col, mk, ls, lbl in styles:
        pts = trajectories[ename]
        xs = [p["gsm8k_sem"] * 100.0 for p in pts]
        ys = [p["finqa_sem"] * 100.0 for p in pts]
        ax.plot(xs, ys, linestyle=ls, color=col, marker=mk, linewidth=2.0, markersize=7, label=lbl, zorder=5)
        for p, x, y in zip(pts, xs, ys):
            all_pts.append((x, y, f"{ename}_{p['checkpoint']}"))
        for idx, (p, x, y) in enumerate(zip(pts, xs, ys)):
            ep_tag = ck_short.get(p["checkpoint"], p["checkpoint"])
            if idx in (0, len(xs) - 1) or ename == "E04":
                off = e04_offsets.get(p["checkpoint"], (5, 5)) if ename == "E04" else (5, 5)
                if ename == "E02" and ep_tag == "ep2.0":
                    off = (6, -3)
                if ename == "E03" and ep_tag == "ep2.0":
                    off = (-4, -14)
                if ename == "E01" and ep_tag == "ep0.5":
                    off = (6, -4)
                ax.annotate(f"{ename} {ep_tag}", (x, y), textcoords="offset points", xytext=off, fontsize=7.5, color=col)

    # E05 Interpolation curve
    g_pts = e05["grid_results"]
    g_xs = [c["gsm8k_semantic_acc"] * 100.0 for c in g_pts]
    g_ys = [c["finqa_semantic_acc"] * 100.0 for c in g_pts]
    ax.plot(g_xs, g_ys, linestyle=":", color="#1f77b4", marker="^", linewidth=2.0, markersize=7, label="E05 W0+γΔW Interp (E02 ep2)", zorder=4)
    for c, x, y in zip(g_pts, g_xs, g_ys):
        if c["gamma"] in (0.25, 0.5, 0.75):
            all_pts.append((x, y, f"E05_g{c['gamma']}"))
            off = (6, -12) if c["gamma"] == 0.5 else (6, 6)
            ax.annotate(f"γ={c['gamma']}", (x, y), textcoords="offset points", xytext=off, fontsize=7.5, color="#1f77b4")

    # Compute & plot empirical non-dominated Pareto frontier
    pareto: list[tuple[float, float]] = []
    for x, y, _ in sorted(all_pts, key=lambda t: (-t[0], -t[1])):
        if not pareto or y > pareto[-1][1]:
            pareto.append((x, y))
    px = [p[0] for p in pareto]
    py = [p[1] for p in pareto]
    ax.plot(px, py, linestyle="-.", color="#111111", alpha=0.55, linewidth=1.6, label="Empirical Non-Dominated Frontier", zorder=3)

    ax.set_title("FinReason-Lab Stage 1–3: FinQA-200 vs GSM8K-150 Semantic Pareto Frontier\n(Qwen3-1.7B, FP16 LoRA r=16/α=32, 1000 FinQA Samples, Dev Splits, Non-Thinking 512 tok)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("GSM8K-150 Dev Semantic Accuracy (%) — General Reasoning Retention", fontsize=10.5)
    ax.set_ylabel("FinQA-200 Dev Semantic Accuracy (%) — Target Domain Learning", fontsize=10.5)
    ax.set_xlim(10, 93)
    ax.set_ylim(18, 70)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.60, 0.02), fontsize=8.3, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(out_dir / "pareto_finqa_vs_gsm8k.png", dpi=200)
    plt.close(fig)

    print("[ok] Saved reports/stage2_3/stage2_3_metrics.json and pareto_finqa_vs_gsm8k.png", flush=True)


if __name__ == "__main__":
    main()
