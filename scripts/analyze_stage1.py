"""Aggregate Stage 1 E00, E01 (D1), and E02 (D2) metrics, stratified curves, and diagnostics.

Handles pending GPU checkpoints or experiments honestly by recording `gpu_pending_colab_t4_refill`
without fabricating any missing metrics.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from finreason_lab.data import load_jsonl
from finreason_lab.retention import compute_learning_retention, mcnemar_test, paired_bootstrap_ci


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary_row(name: str, rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "n_total": rep["n_total"],
        "strict_accuracy": round(rep["strict_accuracy"], 4),
        "semantic_accuracy": round(rep["semantic_accuracy"], 4),
        "format_compliance_rate": round(rep["format_compliance_rate"], 4),
        "truncation_rate": round(rep["truncation_rate"], 4),
        "ambiguous_rate": round(rep.get("ambiguous_rate", 0.0), 4),
        "gen_time_sec": round(float(rep.get("gen_time_sec") or 0.0), 2),
        "gen_tokens_per_sec": round(float(rep.get("gen_tokens_per_sec") or 0.0), 2),
        "peak_vram_mb": round(float(rep.get("peak_vram_mb") or 0.0), 1),
        "strict_parse_breakdown": rep.get("strict_parse_breakdown", {}),
        "semantic_parse_breakdown": rep.get("semantic_parse_breakdown", {}),
        "semantic_source_breakdown": rep.get("semantic_source_breakdown", {}),
    }


def _unit_category(gold_answer: Any) -> str:
    s = str(gold_answer or "").strip().lower()
    if s in {"yes", "no", "true", "false"}:
        return "boolean"
    if "%" in s or "percent" in s:
        return "percent"
    if "$" in s or "million" in s or "billion" in s:
        return "currency_or_magnitude"
    return "scalar"


def _stratify_finqa(rep: dict[str, Any], manifest_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_steps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in rep["results"]:
        ref = manifest_map[item["id"]]
        sc = int(ref.get("step_count", 1))
        sb = "1step" if sc <= 1 else ("2step" if sc == 2 else "3plus")
        by_steps[sb].append(item)
        by_unit[_unit_category(ref.get("gold_answer"))].append(item)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        return {
            "n": n,
            "strict_acc": round(sum(1 for x in items if x["strict_correct"]) / n, 4) if n else 0.0,
            "semantic_acc": round(sum(1 for x in items if x["semantic_correct"]) / n, 4) if n else 0.0,
            "format_compliance": round(sum(1 for x in items if x["format_compliant"]) / n, 4) if n else 0.0,
            "truncation_rate": round(sum(1 for x in items if x["truncated"]) / n, 4) if n else 0.0,
        }

    return {
        "by_step_count": {k: _agg(by_steps[k]) for k in ("1step", "2step", "3plus") if k in by_steps},
        "by_unit_type": {k: _agg(v) for k, v in sorted(by_unit.items())},
    }


def _retention_pair(base_rep: dict[str, Any], tr_rep: dict[str, Any]) -> dict[str, Any]:
    b_map = {x["id"]: x for x in base_rep["results"]}
    t_map = {x["id"]: x for x in tr_rep["results"]}
    ids = sorted(set(b_map) & set(t_map))
    out: dict[str, Any] = {}
    for mode, field in (("strict", "strict_correct"), ("semantic", "semantic_correct")):
        c0 = [bool(b_map[i][field]) for i in ids]
        c1 = [bool(t_map[i][field]) for i in ids]
        docs = [str(b_map[i].get("doc_id") or i) for i in ids]
        m = compute_learning_retention(c0, c1)
        cis = paired_bootstrap_ci(c0, c1, cluster_ids=docs)
        mc = mcnemar_test(m.n10, m.n01)
        out[mode] = {"metrics": m.to_dict(), "bootstrap_ci": cis, "mcnemar": mc}
    return out


def _error_diagnostics(rep: dict[str, Any]) -> dict[str, Any]:
    n = len(rep["results"])
    cats: dict[str, int] = defaultdict(int)
    for r in rep["results"]:
        if r["strict_correct"]:
            cats["strict_correct"] += 1
        elif r["semantic_correct"]:
            cats["correct_answer_wrong_format"] += 1
        elif r["truncated"]:
            cats["truncated_before_answer"] += 1
        elif r["semantic_status"] == "ambiguous":
            cats["ambiguous_output"] += 1
        elif r["semantic_status"] == "ok":
            cats["wrong_numeric_or_bool_value"] += 1
        else:
            cats["other_parse_or_unit_failure"] += 1
    return {k: {"count": v, "rate": round(v / max(1, n), 4)} for k, v in sorted(cats.items())}


def main() -> None:
    finqa_200_man = {r["id"]: r for r in load_jsonl(Path("data/manifests/stage1/finqa_dev_quick_200.jsonl"))}
    finqa_50_man = {r["id"]: r for r in load_jsonl(Path("data/manifests/stage0/finqa_stage0_dev_50.jsonl"))}
    e00_dir = Path("reports/stage1/e00")

    e00_fq0 = _load_json(e00_dir / "finqa_dev_200_zeroshot.json")
    e00_fq3 = _load_json(e00_dir / "finqa_dev_200_3shot.json")
    e00_gsm = _load_json(e00_dir / "gsm8k_dev_150.json")
    e00_fq_th = _load_json(e00_dir / "finqa_dev_50_thinking.json")
    e00_gsm_th = _load_json(e00_dir / "gsm8k_dev_30_thinking.json")
    s0_res_finqa50 = _load_json(Path("reports/stage0/rescored/base_finqa.json"))
    s0_res_finesse30 = _load_json(Path("reports/stage0/rescored/base_finesse.json"))
    s0_mmlu50 = _load_json(Path("reports/stage0/baseline_mmlu_val_50.json"))
    p1_merge = _load_json(Path("reports/stage1/p1_merge_benchmark/merge_benchmark.json"))

    metrics: dict[str, Any] = {
        "p1_merge_benchmark": p1_merge,
        "e00": {
            "status": "completed",
            "finqa_200_zeroshot": _summary_row("E00 FinQA-200 Zero-shot", e00_fq0),
            "finqa_200_3shot": _summary_row("E00 FinQA-200 3-shot", e00_fq3),
            "gsm8k_150": _summary_row("E00 GSM8K-150 Zero-shot", e00_gsm),
            "finqa_50_thinking": _summary_row("E00 FinQA-50 Thinking", e00_fq_th),
            "gsm8k_30_thinking": _summary_row("E00 GSM8K-30 Thinking", e00_gsm_th),
            "stratified_finqa_200_zeroshot": _stratify_finqa(e00_fq0, finqa_200_man),
            "stratified_finqa_200_3shot": _stratify_finqa(e00_fq3, finqa_200_man),
            "stratified_finqa_50_thinking": _stratify_finqa(e00_fq_th, finqa_50_man),
            "errors_finqa_200_zeroshot": _error_diagnostics(e00_fq0),
            "errors_finqa_200_3shot": _error_diagnostics(e00_fq3),
            "errors_gsm8k_150": _error_diagnostics(e00_gsm),
            "errors_finqa_50_thinking": _error_diagnostics(e00_fq_th),
            "errors_gsm8k_30_thinking": _error_diagnostics(e00_gsm_th),
            "non_thinking_finqa50_reference": _summary_row("Stage 0 E00 FinQA-50 Non-Thinking", s0_res_finqa50),
        },
        "experiments": {},
    }

    for key, run_dir in (
        ("E01_D1", Path("experiments/stage1_e01_d1_seed42")),
        ("E02_D2", Path("experiments/stage1_e02_d2_seed42")),
    ):
        meta_path = run_dir / "run_metadata.json"
        if not meta_path.exists():
            metrics["experiments"][key] = {
                "status": "gpu_pending_colab_t4_refill",
                "reason": "Colab free T4 /tun/m/assign returned 503 Service Unavailable across 8 retries after ~2.2+ GPUh earlier usage; pending refill.",
            }
            continue

        meta = _load_json(meta_path)
        log_rows = [json.loads(l) for l in (run_dir / "training_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        evals_root = run_dir / "evals"
        expected_ckpts = [
            f"ep{float(c.get('milestone', 0.0)):.1f}_step{int(c['step'])}".replace(".", "p")
            for c in sorted(meta["intermediate_checkpoints"], key=lambda c: int(c["step"]))
        ]
        curves: list[dict[str, Any]] = []
        pending_ckpts: list[str] = []
        final_ret: dict[str, Any] = {}
        final_strat: dict[str, Any] = {}
        final_thinking: dict[str, Any] = {}

        for label in expected_ckpts:
            cd = evals_root / label
            fq_p = cd / "finqa_dev_200.json"
            gs_p = cd / "gsm8k_dev_150.json"
            if not (fq_p.exists() and gs_p.exists()):
                pending_ckpts.append(label)
                continue
            fq = _load_json(fq_p)
            gs = _load_json(gs_p)
            curves.append(
                {
                    "checkpoint": label,
                    "finqa_200": _summary_row(f"{key} {label} FinQA-200", fq),
                    "gsm8k_150": _summary_row(f"{key} {label} GSM8K-150", gs),
                    "finqa_errors": _error_diagnostics(fq),
                    "gsm8k_errors": _error_diagnostics(gs),
                    "stratified_finqa_200": _stratify_finqa(fq, finqa_200_man),
                    "retention_finqa_200_vs_e00": _retention_pair(e00_fq0, fq),
                    "retention_gsm8k_150_vs_e00": _retention_pair(e00_gsm, gs),
                }
            )
            if label == expected_ckpts[-1]:
                final_strat = curves[-1]["stratified_finqa_200"]
                final_ret["finqa_200_vs_e00_zeroshot"] = curves[-1]["retention_finqa_200_vs_e00"]
                final_ret["gsm8k_150_vs_e00"] = curves[-1]["retention_gsm8k_150_vs_e00"]
                if (cd / "finqa_dev_50_thinking.json").exists():
                    th_fq = _load_json(cd / "finqa_dev_50_thinking.json")
                    th_gs = _load_json(cd / "gsm8k_dev_30_thinking.json")
                    final_thinking = {
                        "finqa_50_thinking": _summary_row(f"{key} {label} FinQA-50 Thinking", th_fq),
                        "gsm8k_30_thinking": _summary_row(f"{key} {label} GSM8K-30 Thinking", th_gs),
                        "finqa_50_vs_e00_thinking": _retention_pair(e00_fq_th, th_fq),
                        "gsm8k_30_vs_e00_thinking": _retention_pair(e00_gsm_th, th_gs),
                    }
                if (cd / "finesse_dev_30.json").exists():
                    fin_r = _load_json(cd / "finesse_dev_30.json")
                    final_ret["finesse_30_vs_e00"] = _retention_pair(s0_res_finesse30, fin_r)
                    final_ret["finesse_30_summary"] = _summary_row(f"{key} {label} FINESSE-30", fin_r)
                if (cd / "mmlu_val_50.json").exists():
                    mm_r = _load_json(cd / "mmlu_val_50.json")
                    final_ret["mmlu_val_50"] = {
                        "baseline_acc": round(s0_mmlu50["accuracy"], 4),
                        "trained_acc": round(mm_r["accuracy"], 4),
                        "delta_acc": round(mm_r["accuracy"] - s0_mmlu50["accuracy"], 4),
                    }

        loss_milestones = {
            st["step"]: {
                "epoch": round(st["epoch"], 3),
                "loss": round(st["loss"], 4),
                "ce_loss": round(st["ce_loss"], 4),
                "lr": st["lr"],
                "grad_norm": round(st["grad_norm"], 4),
            }
            for st in log_rows
            if st["step"] in {1, 62, 125, 188, 250}
        }
        metrics["experiments"][key] = {
            "status": "completed" if not pending_ckpts else "train_completed_evals_partial",
            "pending_checkpoints": pending_ckpts,
            "train_meta": {
                "run_id": meta["run_id"],
                "git_sha": meta["git_sha"],
                "source_tree_sha256": meta.get("source_tree_sha256"),
                "num_examples": meta["num_examples"],
                "supervised_tokens_total": meta["supervised_tokens_total"],
                "steps": meta["steps"],
                "attempted_steps": meta.get("attempted_steps"),
                "completed_optimizer_steps": meta.get("completed_optimizer_steps"),
                "skipped_optimizer_steps": meta.get("skipped_optimizer_steps"),
                "final_loss": round(float(meta["final_loss"]), 4),
                "wall_time_sec": round(meta["wall_time_sec"], 2),
                "tokens_per_sec": round(meta["tokens_per_sec"], 2),
                "peak_vram_mb": round(meta["peak_vram_mb"], 1),
                "adapter_sha256": meta["adapter_sha256"],
                "base_weights_frozen_verified": meta["base_weights_frozen_verified"],
                "reload_max_logit_diff": meta["reload_max_logit_diff"],
                "loss_milestones": loss_milestones,
            },
            "checkpoint_curves": curves,
            "final_stratified_finqa_200": final_strat,
            "final_retention_matrices": final_ret,
            "final_thinking_eval": final_thinking,
        }

    out_json = Path("reports/stage1/stage1_metrics.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
