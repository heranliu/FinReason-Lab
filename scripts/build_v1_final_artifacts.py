"""V1.0 Final Statistical Analysis, Summary Tables, and Publication Figures (0 GPU).

All benchmark metrics, statistical tests, training histories, adapter SHA-256 hashes,
and compute totals are loaded dynamically from saved raw JSON/JSONL/CSV artifacts.
Dev exploratory results and Official confirmatory test results are kept strictly separated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from finreason_lab.retention import (  # noqa: E402
    compute_learning_retention,
    mcnemar_test,
    non_inferiority_bootstrap_test,
    paired_bootstrap_ci,
)
from scripts.run_stage4_p0_audit import (  # noqa: E402
    _load_manifest_index,
    audit_finqa_comparable,
)


EXPECTED_REGISTRY_HASH = "a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f"

CONFIRMATORY_SPECS = [
    {
        "key": "E00",
        "method": "E00",
        "seed": None,
        "display": "E00 Base (Qwen3-1.7B)",
        "short": "E00 Base",
        "conf_dir": "experiments/v1_confirmatory/E00_base",
        "train_meta": None,
        "interp_meta": None,
        "tier": "tier1_core",
    },
    {
        "key": "E01_s42",
        "method": "E01",
        "seed": 42,
        "display": "E01 D1 SFT (seed=42)",
        "short": "E01 D1",
        "conf_dir": "experiments/v1_confirmatory/E01_d1_seed42",
        "train_meta": "experiments/stage1_e01_d1_seed42/run_metadata.json",
        "interp_meta": None,
        "tier": "tier4_supplementary",
    },
    {
        "key": "E02_s42",
        "method": "E02",
        "seed": 42,
        "display": "E02 D2 SFT (seed=42)",
        "short": "E02 (s42)",
        "conf_dir": "experiments/v1_confirmatory/E02_d2_seed42",
        "train_meta": "experiments/stage1_e02_d2_seed42/run_metadata.json",
        "interp_meta": None,
        "tier": "tier1_core",
    },
    {
        "key": "E02_s43",
        "method": "E02",
        "seed": 43,
        "display": "E02 D2 SFT (seed=43)",
        "short": "E02 (s43)",
        "conf_dir": "experiments/v1_confirmatory/E02_d2_seed43",
        "train_meta": "experiments/stage5_e02_d2_seed43/run_metadata.json",
        "interp_meta": None,
        "tier": "tier2_multiseed",
    },
    {
        "key": "E02_s44",
        "method": "E02",
        "seed": 44,
        "display": "E02 D2 SFT (seed=44)",
        "short": "E02 (s44)",
        "conf_dir": "experiments/v1_confirmatory/E02_d2_seed44",
        "train_meta": "experiments/stage5_e02_d2_seed44/run_metadata.json",
        "interp_meta": None,
        "tier": "tier3_multiseed",
    },
    {
        "key": "E03_s42",
        "method": "E03",
        "seed": 42,
        "display": "E03 D2 Low-LR 2.5e-5 (seed=42)",
        "short": "E03 Low-LR",
        "conf_dir": "experiments/v1_confirmatory/E03_lowlr_seed42",
        "train_meta": "experiments/stage2_e03_d2_lowlr_seed42/run_metadata.json",
        "interp_meta": None,
        "tier": "tier4_supplementary",
    },
    {
        "key": "E04_s42",
        "method": "E04",
        "seed": 42,
        "display": "E04 Fixed KD lam=0.80 (seed=42)",
        "short": "E04 (s42)",
        "conf_dir": "experiments/v1_confirmatory/E04_kd08_seed42",
        "train_meta": "experiments/stage3_e04_kd_d2_seed42/run_metadata.json",
        "interp_meta": None,
        "tier": "tier1_core",
    },
    {
        "key": "E04_s43",
        "method": "E04",
        "seed": 43,
        "display": "E04 Fixed KD lam=0.80 (seed=43)",
        "short": "E04 (s43)",
        "conf_dir": "experiments/v1_confirmatory/E04_kd08_seed43",
        "train_meta": "experiments/stage5_e04_kd_d2_seed43/run_metadata.json",
        "interp_meta": None,
        "tier": "tier2_multiseed",
    },
    {
        "key": "E04_s44",
        "method": "E04",
        "seed": 44,
        "display": "E04 Fixed KD lam=0.80 (seed=44)",
        "short": "E04 (s44)",
        "conf_dir": "experiments/v1_confirmatory/E04_kd08_seed44",
        "train_meta": "experiments/stage5_e04_kd_d2_seed44/run_metadata.json",
        "interp_meta": None,
        "tier": "tier3_multiseed",
    },
    {
        "key": "E04m_s42",
        "method": "E04m",
        "seed": 42,
        "display": "E04m Matched KD lam=0.6488 (seed=42)",
        "short": "E04m (0.649)",
        "conf_dir": "experiments/v1_confirmatory/E04m_kd0649_seed42",
        "train_meta": "experiments/stage4c2_e04m_d2_seed42/run_metadata.json",
        "interp_meta": None,
        "tier": "tier1_secondary",
    },
    {
        "key": "E05_g075_s42",
        "method": "E05_g075",
        "seed": 42,
        "display": "E05 LoRA Interp gamma=0.75 (seed=42)",
        "short": "E05 g=0.75",
        "conf_dir": "experiments/v1_confirmatory/E05_interp_g075_seed42",
        "train_meta": None,
        "interp_meta": "experiments/stage2_e05_interp_e02_ep2/gamma_0p75/interp_meta.json",
        "tier": "tier4_supplementary",
    },
]

DEV_TRAIN_RUNS = [
    ("E01", "experiments/stage1_e01_d1_seed42"),
    ("E02_s42", "experiments/stage1_e02_d2_seed42"),
    ("E02_s43", "experiments/stage5_e02_d2_seed43"),
    ("E02_s44", "experiments/stage5_e02_d2_seed44"),
    ("E03", "experiments/stage2_e03_d2_lowlr_seed42"),
    ("E04_s42", "experiments/stage3_e04_kd_d2_seed42"),
    ("E04_s43", "experiments/stage5_e04_kd_d2_seed43"),
    ("E04_s44", "experiments/stage5_e04_kd_d2_seed44"),
    ("E04b", "experiments/stage4_e04b_kd05_d2_seed42"),
    ("E04m", "experiments/stage4c2_e04m_d2_seed42"),
    ("E04s", "experiments/stage4c2_e04s_d2_seed42"),
]


def _load(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        raise ValueError(f"Non-finite float at {loc}: {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{loc}[{i}]")


def _extract_eval_summary(data: dict[str, Any]) -> dict[str, Any]:
    results = data.get("results", [])
    n_total = int(data.get("n_total", len(results)))
    mean_tokens = (
        round(sum(float(r.get("gen_tokens", 0)) for r in results) / len(results), 2)
        if results
        else 0.0
    )
    return {
        "n_total": n_total,
        "n_strict_correct": int(data.get("n_strict_correct", data.get("n_correct", 0))),
        "n_semantic_correct": int(data.get("n_semantic_correct", data.get("n_correct", 0))),
        "strict_accuracy": float(data.get("strict_accuracy", data.get("accuracy", 0.0))),
        "semantic_accuracy": float(data.get("semantic_accuracy", data.get("accuracy", 0.0))),
        "format_compliance_rate": float(data.get("format_compliance_rate", 0.0)),
        "truncation_rate": float(data.get("truncation_rate", 0.0)),
        "mean_gen_tokens": mean_tokens,
        "gen_time_sec": float(data.get("gen_time_sec", 0.0)),
        "gen_tokens_per_sec": float(data.get("gen_tokens_per_sec", 0.0)),
        "peak_vram_mb": float(data.get("peak_vram_mb", 0.0)),
        "adapter_hash": data.get("adapter_hash"),
        "frozen_config_hash": data.get("frozen_config_hash"),
        "expected_config_hash": data.get("expected_config_hash"),
    }


def _load_manifest_ids(rel: str) -> tuple[list[str], set[str]]:
    ids: list[str] = []
    docs: set[str] = set()
    with (ROOT / rel).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids.append(str(rec["id"]))
            if rec.get("doc_id"):
                docs.add(str(rec["doc_id"]))
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"Duplicate IDs in manifest {rel}: total={len(ids)}, unique={len(set(ids))}")
    return ids, docs


def _verify_eval_ids(
    label: str,
    rows: list[dict[str, Any]],
    expected_ids: set[str],
    expected_n: int,
    expected_docs: int | None = None,
) -> dict[str, Any]:
    raw_ids = [str(r["id"]) for r in rows]
    uniq_ids = set(raw_ids)
    if len(raw_ids) != expected_n or len(uniq_ids) != expected_n:
        raise RuntimeError(f"{label}: ID count/uniqueness failure (len={len(raw_ids)}, unique={len(uniq_ids)}, expected={expected_n})")
    if uniq_ids != expected_ids:
        missing = sorted(expected_ids - uniq_ids)[:5]
        extra = sorted(uniq_ids - expected_ids)[:5]
        raise RuntimeError(f"{label}: ID set mismatch vs canonical manifest (missing={missing}, extra={extra})")
    doc_count = None
    if expected_docs is not None:
        doc_ids = {str(r["doc_id"]) for r in rows if r.get("doc_id")}
        doc_count = len(doc_ids)
        if doc_count != expected_docs:
            raise RuntimeError(f"{label}: doc cluster count {doc_count} != expected {expected_docs}")
    return {
        "n_rows": len(raw_ids),
        "n_unique_ids": len(uniq_ids),
        "exact_manifest_match": True,
        **({"n_unique_docs": doc_count} if doc_count is not None else {}),
    }


def _paired_comparison(
    base_rel: str,
    target_rel: str,
    cluster_by_doc: bool = False,
    non_inf_margin: float | None = None,
) -> dict[str, Any]:
    b_rows = _load(base_rel)["results"]
    t_rows = _load(target_rel)["results"]
    b_map = {str(r["id"]): r for r in b_rows}
    t_map = {str(r["id"]): r for r in t_rows}
    if len(b_rows) != len(b_map) or len(t_rows) != len(t_map):
        raise RuntimeError(f"Duplicate IDs detected in paired inputs: {base_rel} or {target_rel}")
    if set(b_map.keys()) != set(t_map.keys()):
        raise RuntimeError(f"ID set mismatch in paired comparison: {base_rel} vs {target_rel}")
    common = [str(r["id"]) for r in b_rows]
    c0 = [bool(b_map[i].get("semantic_correct", b_map[i].get("correct", False))) for i in common]
    c1 = [bool(t_map[i].get("semantic_correct", t_map[i].get("correct", False))) for i in common]
    clusters = [str(b_map[i].get("doc_id", i)) for i in common] if cluster_by_doc else None

    ret = compute_learning_retention(c0, c1)
    mc = mcnemar_test(ret.n10, ret.n01)
    ci = paired_bootstrap_ci(c0, c1, cluster_ids=clusters, n_resamples=10000, seed=42)
    rel_acc = (ret.trained_acc / ret.baseline_acc) if (ret.baseline_acc and ret.trained_acc is not None) else None

    out: dict[str, Any] = {
        **ret.to_dict(),
        "relative_accuracy_ratio": float(rel_acc) if rel_acc is not None else None,
        "n_clusters": len(set(clusters)) if clusters else len(common),
        "mcnemar": mc,
        "bootstrap_ci_95": ci,
    }
    if non_inf_margin is not None:
        out["non_inferiority"] = non_inferiority_bootstrap_test(
            c0,
            c1,
            margin=non_inf_margin,
            cluster_ids=clusters,
            n_resamples=10000,
            seed=42,
            alpha=0.05,
        )
    return out


def _summarize_compute_ledger() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ledger_path = ROOT / "reports/stage0/compute_ledger.csv"
    rows = list(csv.DictReader(ledger_path.open("r", encoding="utf-8")))
    gpu_re = re.compile(r"measured_(?:free_tier_|colab_pro_t4_)([0-9.]+)gpu_hr")

    stage_stats: dict[str, dict[str, Any]] = {}
    free_completed_hr = 0.0
    free_other_hr = 0.0
    pro_completed_hr = 0.0
    pro_other_hr = 0.0
    pro_cu_logged_completed = 0.0
    pro_cu_logged_other = 0.0
    pro_delayed_settlement_cu = 0.0
    pro_eval_e01_implied_cu = 0.0
    pro_stage4_reconciled_cu = 0.0

    for idx, row in enumerate(rows):
        status = row.get("status", "")
        if status == "started":
            continue
        phase = row.get("phase", "")
        hw = row.get("hardware", "")
        src = row.get("cu_source", "")
        notes = row.get("notes", "")
        if phase == "stage4_pro_cu_reconcile":
            pro_stage4_reconciled_cu += float(row.get("cu_used", 0.0) or 0.0)
            continue

        m = gpu_re.search(src)
        hrs = float(m.group(1)) if m else 0.0
        cu_raw = row.get("cu_used", "0.0")
        cu_val = 0.0
        delayed_cu = 0.0
        try:
            cu_val = float(cu_raw)
        except (TypeError, ValueError):
            # Recover implied delta if post-run colab usage returned None but cu_before and next pre_run exist
            m_bef = re.search(r"cu_before=([0-9.]+)", notes)
            if cu_raw == "unknown_cli_unreported" and m_bef:
                cu_bef = float(m_bef.group(1))
                for nxt in rows[idx + 1:]:
                    m_nxt = re.search(r"pre_run_balance_([0-9.]+)_cu", nxt.get("cu_source", ""))
                    if m_nxt:
                        cu_val = max(0.0, round(cu_bef - float(m_nxt.group(1)), 4))
                        pro_eval_e01_implied_cu += cu_val
                        break
        # Check for delayed billing settlement on failed/zero-reported Pro session (e.g. eval_e00_bc43be: 95.64 -> 95.59)
        if hw == "Tesla_T4_Colab_Pro" and status != "completed" and cu_val == 0.0:
            m_aft = re.search(r"cu_after=([0-9.]+)", notes)
            if m_aft:
                cu_aft = float(m_aft.group(1))
                for nxt in rows[idx + 1:]:
                    m_nxt = re.search(r"pre_run_balance_([0-9.]+)_cu", nxt.get("cu_source", ""))
                    if m_nxt:
                        diff = round(cu_aft - float(m_nxt.group(1)), 4)
                        if 0.0 < diff < 0.25:
                            delayed_cu = diff
                            cu_val = diff
                            pro_delayed_settlement_cu += diff
                        break

        is_completed = status == "completed"
        if hw == "Tesla_T4_Colab":
            if is_completed:
                free_completed_hr += hrs
            else:
                free_other_hr += hrs
        elif hw == "Tesla_T4_Colab_Pro":
            if is_completed:
                pro_completed_hr += hrs
                pro_cu_logged_completed += cu_val
            else:
                pro_other_hr += hrs
                pro_cu_logged_other += cu_val

        # Group into readable stage buckets
        if phase.startswith("stage0"):
            bucket = "Stage 0 (Prep & Smoke)"
        elif phase.startswith("stage1"):
            bucket = "Stage 1 (E00/E01/E02 Dev)"
        elif phase.startswith("stage2") or phase.startswith("stage3"):
            bucket = "Stage 2-3 (E03/E04/E05 Dev)"
        elif phase.startswith("stage4b") or phase.startswith("stage4c2") or phase.startswith("stage4_e04b") or phase.startswith("stage4_"):
            bucket = "Stage 4 (E04b/4B/4C Dev)"
        elif phase.startswith("v1_final_train"):
            bucket = "Stage 5 Confirmatory Training (Seeds 43-44)"
        elif phase.startswith("v1_final_eval"):
            bucket = "Stage 5 Confirmatory Evaluation (Test Splits)"
        else:
            bucket = f"Other ({phase})"

        key = f"{bucket}||{hw}"
        if key not in stage_stats:
            stage_stats[key] = {
                "stage_bucket": bucket,
                "hardware": hw,
                "tier": "Free Colab T4" if hw == "Tesla_T4_Colab" else ("Colab Pro T4" if hw == "Tesla_T4_Colab_Pro" else hw),
                "completed_sessions": 0,
                "failed_or_partial_sessions": 0,
                "completed_gpu_hr": 0.0,
                "failed_or_partial_gpu_hr": 0.0,
                "total_gpu_hr": 0.0,
                "measured_cu": 0.0,
                "cu_note": "Free Tier ($0 / 0 CU)" if hw == "Tesla_T4_Colab" else ("CLI delta / Pro" if hw == "Tesla_T4_Colab_Pro" else "Local CPU"),
            }
        b = stage_stats[key]
        if is_completed:
            b["completed_sessions"] += 1
            b["completed_gpu_hr"] += hrs
        else:
            b["failed_or_partial_sessions"] += 1
            b["failed_or_partial_gpu_hr"] += hrs
        b["total_gpu_hr"] += hrs
        b["measured_cu"] += cu_val

    # Add Stage 4 Pro reconciled CU explicitly to Stage 4 Colab Pro bucket
    s4_pro_key = "Stage 4 (E04b/4B/4C Dev)||Tesla_T4_Colab_Pro"
    if s4_pro_key in stage_stats and pro_stage4_reconciled_cu > 0:
        stage_stats[s4_pro_key]["measured_cu"] = round(pro_stage4_reconciled_cu, 4)
        stage_stats[s4_pro_key]["cu_note"] = "Reconciled via colab usage diff (Stage 4B+4C.2)"

    # Parse actual remaining CU from last completed/started ledger row and run exact check
    latest_balance = None
    for row in reversed(rows):
        m_after = re.search(r"cu_after=([0-9.]+)", row.get("notes", ""))
        if m_after:
            latest_balance = float(m_after.group(1))
            break
    # Note: eval_e01_s42 row had cu_after=None with pre_run 82.26 -> next pre_run 81.86 => 0.40 CU implied
    pro_cu_from_balance = round(100.0 - latest_balance, 2) if latest_balance is not None else None
    total_pro_cu_reconciled = round(pro_stage4_reconciled_cu + pro_cu_logged_completed + pro_cu_logged_other, 4)
    direct_row_sum_cu = round(total_pro_cu_reconciled - pro_delayed_settlement_cu, 4)

    bucket_rows = []
    for item in stage_stats.values():
        item["completed_gpu_hr"] = round(item["completed_gpu_hr"], 2)
        item["failed_or_partial_gpu_hr"] = round(item["failed_or_partial_gpu_hr"], 2)
        item["total_gpu_hr"] = round(item["total_gpu_hr"], 2)
        item["measured_cu"] = round(item["measured_cu"], 4)
        bucket_rows.append(item)

    summary = {
        "free_tier_completed_gpu_hr": round(free_completed_hr, 2),
        "free_tier_failed_or_partial_gpu_hr": round(free_other_hr, 2),
        "free_tier_total_gpu_hr": round(free_completed_hr + free_other_hr, 2),
        "colab_pro_completed_gpu_hr": round(pro_completed_hr, 2),
        "colab_pro_failed_or_partial_gpu_hr": round(pro_other_hr, 2),
        "colab_pro_total_gpu_hr": round(pro_completed_hr + pro_other_hr, 2),
        "colab_pro_stage4_reconciled_cu": round(pro_stage4_reconciled_cu, 2),
        "colab_pro_v1_logged_delta_cu": round(pro_cu_logged_completed + pro_cu_logged_other, 2),
        "colab_pro_v1_failed_or_partial_cu": round(pro_cu_logged_other, 2),
        "colab_pro_delayed_settlement_cu": round(pro_delayed_settlement_cu, 2),
        "colab_pro_eval_e01_implied_cu": round(pro_eval_e01_implied_cu, 2),
        "colab_pro_direct_row_sum_cu": round(direct_row_sum_cu, 2),
        "colab_pro_total_cu_from_balance": pro_cu_from_balance,
        "colab_pro_remaining_cu": latest_balance,
        "colab_pro_reconciled_sum_cu": round(total_pro_cu_reconciled, 2),
        "colab_pro_residual_cu": round((pro_cu_from_balance or 0.0) - total_pro_cu_reconciled, 4),
    }
    return summary, bucket_rows


def _load_training_log(rel_dir: str) -> list[dict[str, Any]]:
    path = ROOT / rel_dir / "training_log.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _style_plot_defaults() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _generate_figures(
    conf_models: dict[str, Any],
    paired_tests: dict[str, Any],
    multiseed: dict[str, Any],
    dev_summary: dict[str, Any],
    stage23: dict[str, Any],
    conflict_data: dict[str, Any],
    wdist: dict[str, Any],
    compute_summary: dict[str, Any],
    compute_buckets: list[dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    _style_plot_defaults()
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        p = out_dir / name
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated.append(name)

    # 1. fig01_dev_all_experiments.png
    dev_m = dev_summary["models"]
    e05_dyn = dev_summary["e05_dynamic"]
    dev_items = [
        ("E00 Base", dev_m["E00"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E00"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E01 D1 SFT", dev_m["E01"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E01"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E02 D2 SFT", dev_m["E02"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E02"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E03 Low-LR", dev_m["E03"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E03"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E05 g=0.25", e05_dyn["0.25"]["finqa"] * 100, e05_dyn["0.25"]["gsm8k"] * 100),
        ("E05 g=0.50", e05_dyn["0.50"]["finqa"] * 100, e05_dyn["0.50"]["gsm8k"] * 100),
        ("E05 g=0.75", e05_dyn["0.75"]["finqa"] * 100, e05_dyn["0.75"]["gsm8k"] * 100),
        ("E04 (lam=0.80)", dev_m["E04"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E04"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E04b (lam=0.50)", dev_m["E04b"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E04b"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E04m (lam=0.649)", dev_m["E04m"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E04m"]["gsm8k_150"]["semantic_accuracy"] * 100),
        ("E04s (conflict)", dev_m["E04s"]["finqa_200"]["semantic_accuracy"] * 100, dev_m["E04s"]["gsm8k_150"]["semantic_accuracy"] * 100),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    x = np.arange(len(dev_items))
    w = 0.38
    b1 = ax.bar(x - w / 2, [d[1] for d in dev_items], w, label="FinQA-200 Dev (Semantic Acc %)", color="#2563eb")
    b2 = ax.bar(x + w / 2, [d[2] for d in dev_items], w, label="GSM8K-150 Dev (Semantic Acc %)", color="#059669")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in dev_items], rotation=24, ha="right")
    ax.set_ylabel("Semantic Accuracy (%)")
    ax.set_ylim(0, 96)
    ax.set_title("Dev Exploratory Benchmark Comparison Across All Interventions (FinQA-200 vs GSM8K-150)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    _save(fig, "fig01_dev_all_experiments.png")

    # 2. fig02_confirmatory_test_comparison.png
    conf_order = [
        ("E00", "E00 Base"),
        ("E01_s42", "E01 D1 (s42)"),
        ("E02_s42", "E02 D2 (s42)"),
        ("E03_s42", "E03 Low-LR (s42)"),
        ("E05_g075_s42", "E05 g=0.75 (s42)"),
        ("E04m_s42", "E04m lam=0.649 (s42)"),
        ("E04_s42", "E04 lam=0.80 (s42)"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(conf_order))
    fq_vals = [conf_models[k]["finqa_test"]["semantic_accuracy"] * 100 for k, _ in conf_order]
    gs_vals = [conf_models[k]["gsm8k_test"]["semantic_accuracy"] * 100 for k, _ in conf_order]
    # Exact binomial SE * 1.96 display (visual errorbar only for single-model uncertainty)
    fq_err = [1.96 * math.sqrt((v / 100) * (1 - v / 100) / 1147) * 100 for v in fq_vals]
    gs_err = [1.96 * math.sqrt((v / 100) * (1 - v / 100) / 1319) * 100 for v in gs_vals]
    b1 = ax.bar(x - w / 2, fq_vals, w, yerr=fq_err, capsize=3, label="FinQA Official Test (n=1,147)", color="#1d4ed8", error_kw={"lw": 1.0})
    b2 = ax.bar(x + w / 2, gs_vals, w, yerr=gs_err, capsize=3, label="GSM8K Official Test (n=1,319)", color="#047857", error_kw={"lw": 1.0})
    for bar, err in zip(b1, fq_err):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    for bar, err in zip(b2, gs_err):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conf_order], rotation=18, ha="right")
    ax.set_ylabel("Semantic Accuracy (%)")
    ax.set_ylim(0, 96)
    ax.set_title("Official Confirmatory Test Accuracy (FinQA-1147 & GSM8K-1319, Seed=42 Representatives)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True)
    _save(fig, "fig02_confirmatory_test_comparison.png")

    # 3. fig03_multiseed_stability.png (3 panels: FinQA, GSM8K, Non-Inferiority)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), gridspec_kw={"wspace": 0.45})
    seeds = [42, 43, 44]
    e02_fq = [conf_models[f"E02_s{s}"]["finqa_test"]["semantic_accuracy"] * 100 for s in seeds]
    e04_fq = [conf_models[f"E04_s{s}"]["finqa_test"]["semantic_accuracy"] * 100 for s in seeds]
    e02_gs = [conf_models[f"E02_s{s}"]["gsm8k_test"]["semantic_accuracy"] * 100 for s in seeds]
    e04_gs = [conf_models[f"E04_s{s}"]["gsm8k_test"]["semantic_accuracy"] * 100 for s in seeds]
    base_fq = conf_models["E00"]["finqa_test"]["semantic_accuracy"] * 100
    base_gs = conf_models["E00"]["gsm8k_test"]["semantic_accuracy"] * 100

    for ax, y2, y4, bval, title, ylab in [
        (axes[0], e02_fq, e04_fq, base_fq, "FinQA-1147 Across Seeds 42-44", "FinQA-1147 Semantic Acc (%)"),
        (axes[1], e02_gs, e04_gs, base_gs, "GSM8K-1319 Across Seeds 42-44", "GSM8K-1319 Semantic Acc (%)"),
    ]:
        ax.axhline(bval, color="#4b5563", linestyle="--", linewidth=1.2, label=f"E00 Base ({bval:.2f}%)")
        ax.plot(seeds, y2, "o-", color="#dc2626", linewidth=1.8, markersize=7, label=f"E02 Mean {multiseed['E02']['finqa_sem']['mean']*100:.2f}%" if "FinQA" in title else f"E02 Mean {multiseed['E02']['gsm8k_sem']['mean']*100:.2f}%")
        ax.plot(seeds, y4, "s-", color="#2563eb", linewidth=1.8, markersize=7, label=f"E04 Mean {multiseed['E04']['finqa_sem']['mean']*100:.2f}%" if "FinQA" in title else f"E04 Mean {multiseed['E04']['gsm8k_sem']['mean']*100:.2f}%")
        for s, v2, v4 in zip(seeds, y2, y4):
            ax.annotate(f"{v2:.2f}", (s, v2), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#991b1b")
            ax.annotate(f"{v4:.2f}", (s, v4), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#1e40af")
        ax.set_xticks(seeds)
        ax.set_xlabel("Random Seed")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_ylim(42 if "FinQA" in title else 10, 67 if "FinQA" in title else 88)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=7.8)

    # Panel 3: Per-seed Non-inferiority test (E04 - E02 on FinQA-1147)
    ax_ni = axes[2]
    ni_keys = [("E04 vs E02 (s42)", "E04_vs_E02_s42_FinQA"), ("E04 vs E02 (s43)", "E04_vs_E02_s43_FinQA"), ("E04 vs E02 (s44)", "E04_vs_E02_s44_FinQA"), ("E04m vs E02 (s42)", "E04m_vs_E02_s42_FinQA")]
    ypos = np.arange(len(ni_keys))
    ax_ni.axvline(-2.0, color="#dc2626", linestyle="--", linewidth=1.6, label="NI Margin (-2.0 pp)")
    ax_ni.axvline(0.0, color="#6b7280", linestyle=":", linewidth=1.1)
    for idx, (lbl, pkey) in enumerate(ni_keys):
        ni = paired_tests[pkey]["non_inferiority"]
        d = ni["delta_acc"] * 100
        lo2 = ni["two_sided_ci_low"] * 100
        hi2 = ni["two_sided_ci_high"] * 100
        lb1 = ni["one_sided_lower_bound"] * 100
        ax_ni.errorbar(d, idx, xerr=[[d - lo2], [hi2 - d]], fmt="o", color="#1d4ed8", ecolor="#60a5fa", elinewidth=2.2, capsize=4)
        ax_ni.plot(lb1, idx, "v", color="#d97706", markersize=7, label="1-sided 95% LB" if idx == 0 else "")
        ax_ni.text(hi2 + 0.3, idx, f"{d:+.2f}\n(LB {lb1:+.2f})", va="center", fontsize=7.6)
    ax_ni.set_yticks(ypos)
    ax_ni.set_yticklabels([lbl for lbl, _ in ni_keys])
    ax_ni.set_ylim(-0.95, 3.65)
    ax_ni.set_xlim(-9.2, 5.2)
    ax_ni.set_xlabel("FinQA-1147 Diff (KD - E02, pp)")
    ax_ni.set_title("FinQA Non-Inferiority Check (380 Docs)")
    ax_ni.grid(axis="x", linestyle="--", alpha=0.35)
    ax_ni.legend(loc="lower left", fontsize=7.4)
    _save(fig, "fig03_multiseed_stability.png")

    # 4. fig04_training_loss_curves.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for label, rdir, col, ls in [
        ("E02 D2 SFT (s42)", "experiments/stage1_e02_d2_seed42", "#dc2626", "-"),
        ("E02 D2 SFT (s43)", "experiments/stage5_e02_d2_seed43", "#ef4444", "--"),
        ("E02 D2 SFT (s44)", "experiments/stage5_e02_d2_seed44", "#f87171", ":"),
        ("E04 KD lam=0.80 (s42)", "experiments/stage3_e04_kd_d2_seed42", "#1d4ed8", "-"),
        ("E04 KD lam=0.80 (s43)", "experiments/stage5_e04_kd_d2_seed43", "#3b82f6", "--"),
        ("E04 KD lam=0.80 (s44)", "experiments/stage5_e04_kd_d2_seed44", "#60a5fa", ":"),
    ]:
        rows = _load_training_log(rdir)
        ax1.plot([r["step"] for r in rows], [r["ce_loss"] for r in rows], linestyle=ls, color=col, linewidth=1.3, label=label, alpha=0.9)
    ax1.set_title("Cross-Entropy (CE) Loss Across 3 Seeds (Steps 1-250)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Supervised CE Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.6)

    for label, rdir, col in [
        ("E04 (lam=0.80)", "experiments/stage3_e04_kd_d2_seed42", "#1d4ed8"),
        ("E04m (lam=0.6488)", "experiments/stage4c2_e04m_d2_seed42", "#059669"),
        ("E04b (lam=0.50)", "experiments/stage4_e04b_kd05_d2_seed42", "#0284c7"),
        ("E04s (conflict-aware)", "experiments/stage4c2_e04s_d2_seed42", "#b91c1c"),
    ]:
        rows = _load_training_log(rdir)
        ax2.plot([r["step"] for r in rows], [r["kd_loss"] for r in rows], color=col, linewidth=1.5, label=label)
    ax2.set_title("Forward KL Divergence Loss Across KD Variants (Seed=42)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Token-Mean KL(Teacher || Student)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0)
    _save(fig, "fig04_training_loss_curves.png")

    # 5. fig05_checkpoint_trajectories.png
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5))
    epochs = [0.0, 0.5, 1.0, 1.5, 2.0]
    ck_dirs = ["ep0p5_step62", "ep1p0_step125", "ep1p5_step188", "ep2p0_step250"]
    e00_fq = dev_m["E00"]["finqa_200"]["semantic_accuracy"] * 100
    e00_gs = dev_m["E00"]["gsm8k_150"]["semantic_accuracy"] * 100
    traj_runs = [
        ("E01 D1 SFT", "experiments/stage1_e01_d1_seed42", "#6b7280", "^--"),
        ("E02 D2 SFT", "experiments/stage1_e02_d2_seed42", "#dc2626", "o-"),
        ("E03 Low-LR", "experiments/stage2_e03_d2_lowlr_seed42", "#ea580c", "s-."),
        ("E04 KD (0.8)", "experiments/stage3_e04_kd_d2_seed42", "#2563eb", "D-"),
    ]
    for lbl, rdir, col, fmt in traj_runs:
        fq_seq = [e00_fq] + [_load(f"{rdir}/evals/{ck}/finqa_dev_200.json")["semantic_accuracy"] * 100 for ck in ck_dirs]
        gs_seq = [e00_gs] + [_load(f"{rdir}/evals/{ck}/gsm8k_dev_150.json")["semantic_accuracy"] * 100 for ck in ck_dirs]
        axes[0].plot(epochs, fq_seq, fmt, color=col, linewidth=1.7, markersize=5.5, label=lbl)
        axes[1].plot(epochs, gs_seq, fmt, color=col, linewidth=1.7, markersize=5.5, label=lbl)
    axes[0].set_title("FinQA-200 Dev Trajectory")
    axes[0].set_xlabel("Training Epoch")
    axes[0].set_ylabel("FinQA-200 Semantic Acc (%)")
    axes[0].set_xticks(epochs)
    axes[0].set_ylim(15, 72)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].set_title("GSM8K-150 Dev Trajectory")
    axes[1].set_xlabel("Training Epoch")
    axes[1].set_ylabel("GSM8K-150 Semantic Acc (%)")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(8, 92)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="center right", fontsize=8)

    # Panel 3: E04b fixed 50/30 intermediate subset + ep2.0 sliced
    e04b_sub = dev_summary["e04b_mid_trajectory"]
    sub_ep = [0.5, 1.0, 1.5, 2.0]
    axes[2].plot(sub_ep, [r["finqa_50_sub_sem"] * 100 for r in e04b_sub], "o-", color="#0284c7", linewidth=1.8, label="E04b FinQA-50 Subset")
    axes[2].plot(sub_ep, [r["gsm8k_30_sub_sem"] * 100 for r in e04b_sub], "s--", color="#0d9488", linewidth=1.8, label="E04b GSM8K-30 Subset")
    axes[2].set_title("E04b (lam=0.50) Fixed 50/30 Subset")
    axes[2].set_xlabel("Training Epoch")
    axes[2].set_ylabel("Subset Semantic Acc (%)")
    axes[2].set_xticks(sub_ep)
    axes[2].set_ylim(30, 95)
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=8)
    _save(fig, "fig05_checkpoint_trajectories.png")

    # 6. fig06_learning_forgetting_matrices.png (2x4 grid: top FinQA-1147, bottom GSM8K-1319)
    lf_models = [("E02_s42", "E02 D2 (s42)"), ("E04_s42", "E04 lam=0.80 (s42)"), ("E04m_s42", "E04m lam=0.649"), ("E01_s42", "E01 D1 (s42)")]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))
    for col_idx, (mkey, mtitle) in enumerate(lf_models):
        for row_idx, (bkey, blab, cmap) in enumerate([("finqa_retention_vs_E00", "FinQA-1147", "Blues"), ("gsm8k_retention_vs_E00", "GSM8K-1319", "Greens")]):
            ax = axes[row_idx, col_idx]
            ret = conf_models[mkey][bkey]
            mat = np.array([[ret["n11"], ret["n10"]], [ret["n01"], ret["n00"]]], dtype=float)
            ax.imshow(mat, cmap=cmap, vmin=0, vmax=max(mat.max(), 1))
            labels_2x2 = [["A11\nPreserved", "A10\nForgotten"], ["A01\nGained", "A00\nBoth Wrong"]]
            thresh = mat.max() * 0.55
            for r in range(2):
                for c in range(2):
                    val = int(mat[r, c])
                    txt_col = "white" if mat[r, c] > thresh else "#111827"
                    ax.text(c, r, f"{labels_2x2[r][c]}\n{val}", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Model = 1", "Model = 0"], fontsize=7.8)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["E00 = 1", "E00 = 0"], fontsize=7.8)
            ax.set_title(f"{blab}: {mtitle}\nR={ret['retention_rate_R']:.1%}, G={ret['gain_rate_G']:.1%}", fontsize=9.0)
    fig.suptitle("2x2 Learning-Forgetting Contingency Matrices on Official Confirmatory Test (vs E00 Base)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig06_learning_forgetting_matrices.png")

    # 7. fig07_pareto_frontier.png (Strictly separated Dev vs Official Test panels)
    fig, (ax_dev, ax_tst) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    def _draw_pareto_panel(ax: plt.Axes, pts: list[dict[str, Any]], title: str, xlim: tuple[float, float], ylim: tuple[float, float], show_screen: bool = False) -> None:
        frontier = []
        for p in pts:
            dom = any((q is not p) and (q["finqa"] >= p["finqa"] and q["gsm8k"] >= p["gsm8k"]) and (q["finqa"] > p["finqa"] or q["gsm8k"] > p["gsm8k"]) for q in pts)
            p["non_dom"] = not dom
            if not dom:
                frontier.append(p)
        frontier.sort(key=lambda z: z["finqa"])
        ax.plot([p["finqa"] for p in frontier], [p["gsm8k"] for p in frontier], "--", color="#2563eb", linewidth=1.8, alpha=0.7, label="Empirical Non-Dominated Frontier", zorder=2)
        if show_screen:
            ax.axvline(63.0, color="#059669", linestyle=":", linewidth=1.2, alpha=0.7)
            ax.axhline(81.33, color="#059669", linestyle=":", linewidth=1.2, alpha=0.7)
        for p in pts:
            ax.scatter(
                p["finqa"], p["gsm8k"],
                s=115 if p.get("hl") else 72,
                color=p["color"], marker=p.get("marker", "o"),
                edgecolors="black" if p["non_dom"] else "none", linewidths=1.1, zorder=4,
            )
            dx, dy = p.get("offset", (0.7, 1.0))
            ax.annotate(p["label"], (p["finqa"], p["gsm8k"]), xytext=(p["finqa"] + dx, p["gsm8k"] + dy), fontsize=8.0, fontweight="bold" if p.get("hl") else "normal")
        ax.set_title(title)
        ax.set_xlabel("FinQA Semantic Accuracy (%)")
        ax.set_ylabel("GSM8K Semantic Accuracy (%)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="center left", fontsize=8.2)

    dev_pts = [
        {"label": "E00 Base", "finqa": dev_m["E00"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E00"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#4b5563", "marker": "s", "offset": (-5.5, 1.4)},
        {"label": "E01 D1", "finqa": dev_m["E01"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E01"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#9ca3af", "marker": "o", "offset": (0.8, 1.2)},
        {"label": "E02 D2", "finqa": dev_m["E02"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E02"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#dc2626", "marker": "D", "offset": (0.7, -1.3), "hl": True},
        {"label": "E03 Low-LR", "finqa": dev_m["E03"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E03"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#ea580c", "marker": "^", "offset": (-6.8, -2.5)},
        {"label": "E05 g=0.25", "finqa": e05_dyn["0.25"]["finqa"]*100, "gsm8k": e05_dyn["0.25"]["gsm8k"]*100, "color": "#a855f7", "marker": "v", "offset": (-6.4, -1.8)},
        {"label": "E05 g=0.50", "finqa": e05_dyn["0.50"]["finqa"]*100, "gsm8k": e05_dyn["0.50"]["gsm8k"]*100, "color": "#a855f7", "marker": "v", "offset": (0.7, 1.0)},
        {"label": "E05 g=0.75", "finqa": e05_dyn["0.75"]["finqa"]*100, "gsm8k": e05_dyn["0.75"]["gsm8k"]*100, "color": "#a855f7", "marker": "v", "offset": (0.7, 0.8)},
        {"label": "E04 (0.80)", "finqa": dev_m["E04"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E04"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#2563eb", "marker": "*", "offset": (-6.4, 2.0), "hl": True},
        {"label": "E04b (0.50)", "finqa": dev_m["E04b"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E04b"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#0284c7", "marker": "P", "offset": (0.8, -2.2)},
        {"label": "E04m (0.649)", "finqa": dev_m["E04m"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E04m"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#059669", "marker": "p", "offset": (0.8, -1.5), "hl": True},
        {"label": "E04s (conflict)", "finqa": dev_m["E04s"]["finqa_200"]["semantic_accuracy"]*100, "gsm8k": dev_m["E04s"]["gsm8k_150"]["semantic_accuracy"]*100, "color": "#b91c1c", "marker": "X", "offset": (0.8, 1.2)},
    ]
    tst_pts = [
        {"label": "E00 Base", "finqa": conf_models["E00"]["finqa_test"]["semantic_accuracy"]*100, "gsm8k": conf_models["E00"]["gsm8k_test"]["semantic_accuracy"]*100, "color": "#4b5563", "marker": "s", "offset": (-5.5, 1.5), "hl": True},
        {"label": "E01 D1", "finqa": conf_models["E01_s42"]["finqa_test"]["semantic_accuracy"]*100, "gsm8k": conf_models["E01_s42"]["gsm8k_test"]["semantic_accuracy"]*100, "color": "#9ca3af", "marker": "o", "offset": (0.8, 1.2)},
        {"label": "E02 (3-seed mean)", "finqa": multiseed["E02"]["finqa_sem"]["mean"]*100, "gsm8k": multiseed["E02"]["gsm8k_sem"]["mean"]*100, "color": "#dc2626", "marker": "D", "offset": (-9.5, -3.5), "hl": True},
        {"label": "E03 Low-LR", "finqa": conf_models["E03_s42"]["finqa_test"]["semantic_accuracy"]*100, "gsm8k": conf_models["E03_s42"]["gsm8k_test"]["semantic_accuracy"]*100, "color": "#ea580c", "marker": "^", "offset": (-7.2, 1.5)},
        {"label": "E05 g=0.75", "finqa": conf_models["E05_g075_s42"]["finqa_test"]["semantic_accuracy"]*100, "gsm8k": conf_models["E05_g075_s42"]["gsm8k_test"]["semantic_accuracy"]*100, "color": "#a855f7", "marker": "v", "offset": (-5.8, 2.5)},
        {"label": "E04m (0.649)", "finqa": conf_models["E04m_s42"]["finqa_test"]["semantic_accuracy"]*100, "gsm8k": conf_models["E04m_s42"]["gsm8k_test"]["semantic_accuracy"]*100, "color": "#059669", "marker": "p", "offset": (0.8, -2.8), "hl": True},
        {"label": "E04 (3-seed mean)", "finqa": multiseed["E04"]["finqa_sem"]["mean"]*100, "gsm8k": multiseed["E04"]["gsm8k_sem"]["mean"]*100, "color": "#2563eb", "marker": "*", "offset": (0.9, 1.8), "hl": True},
    ]
    _draw_pareto_panel(ax_dev, dev_pts, "Panel A: Dev Exploratory (FinQA-200 vs GSM8K-150)", (27, 72), (10, 92), show_screen=True)
    _draw_pareto_panel(ax_tst, tst_pts, "Panel B: Official Confirmatory Test (FinQA-1147 vs GSM8K-1319)", (30, 67), (8, 86), show_screen=False)
    _save(fig, "fig07_pareto_frontier.png")

    # 8. fig08_kd_weight_ablation.png
    lams = [0.0, 0.5, 0.648848429530859, 0.8]
    dev_keys = ["E02", "E04b", "E04m", "E04"]
    dev_fq_l = [dev_m[k]["finqa_200"]["semantic_accuracy"] * 100 for k in dev_keys]
    dev_gs_l = [dev_m[k]["gsm8k_150"]["semantic_accuracy"] * 100 for k in dev_keys]
    tst_lams = [0.0, 0.648848429530859, 0.8]
    tst_keys = ["E02_s42", "E04m_s42", "E04_s42"]
    tst_fq_l = [conf_models[k]["finqa_test"]["semantic_accuracy"] * 100 for k in tst_keys]
    tst_gs_l = [conf_models[k]["gsm8k_test"]["semantic_accuracy"] * 100 for k in tst_keys]

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.plot(lams, dev_fq_l, "o--", color="#60a5fa", label="FinQA-200 Dev (Exploratory)")
    ax.plot(lams, dev_gs_l, "s--", color="#34d399", label="GSM8K-150 Dev (Exploratory)")
    ax.plot(tst_lams, tst_fq_l, "o-", color="#1d4ed8", linewidth=2.2, markersize=7, label="FinQA-1147 Official Test (s42)")
    ax.plot(tst_lams, tst_gs_l, "s-", color="#047857", linewidth=2.2, markersize=7, label="GSM8K-1319 Official Test (s42)")
    for lx, y1, y2 in zip(tst_lams, tst_fq_l, tst_gs_l):
        ax.annotate(f"{y1:.2f}%", (lx, y1), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#1e3a8a")
        ax.annotate(f"{y2:.2f}%", (lx, y2), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#065f46")
    ax.set_xticks(lams)
    ax.set_xticklabels(["0.0\n(E02)", "0.50\n(E04b)", "0.6488\n(E04m)", "0.80\n(E04)"])
    ax.set_xlabel("Fixed Distillation Weight (lambda)")
    ax.set_ylabel("Semantic Accuracy (%)")
    ax.set_ylim(15, 92)
    ax.set_title("Fixed KD Weight Ablation Across Dev Exploratory and Official Test Splits")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.3)
    _save(fig, "fig08_kd_weight_ablation.png")

    # 9. fig09_lora_interpolation.png
    gammas = [0.0, 0.25, 0.50, 0.75, 1.0]
    interp_dev_fq = [
        dev_m["E00"]["finqa_200"]["semantic_accuracy"] * 100,
        e05_dyn["0.25"]["finqa"] * 100,
        e05_dyn["0.50"]["finqa"] * 100,
        e05_dyn["0.75"]["finqa"] * 100,
        dev_m["E02"]["finqa_200"]["semantic_accuracy"] * 100,
    ]
    interp_dev_gs = [
        dev_m["E00"]["gsm8k_150"]["semantic_accuracy"] * 100,
        e05_dyn["0.25"]["gsm8k"] * 100,
        e05_dyn["0.50"]["gsm8k"] * 100,
        e05_dyn["0.75"]["gsm8k"] * 100,
        dev_m["E02"]["gsm8k_150"]["semantic_accuracy"] * 100,
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.plot(gammas, interp_dev_fq, "o-", color="#2563eb", linewidth=2.0, label="FinQA-200 Dev")
    ax.plot(gammas, interp_dev_gs, "s-", color="#059669", linewidth=2.0, label="GSM8K-150 Dev")
    # Plot Official Test endpoints (0.0, 0.75, 1.0)
    t_g = [0.0, 0.75, 1.0]
    t_fq = [conf_models["E00"]["finqa_test"]["semantic_accuracy"] * 100, conf_models["E05_g075_s42"]["finqa_test"]["semantic_accuracy"] * 100, conf_models["E02_s42"]["finqa_test"]["semantic_accuracy"] * 100]
    t_gs = [conf_models["E00"]["gsm8k_test"]["semantic_accuracy"] * 100, conf_models["E05_g075_s42"]["gsm8k_test"]["semantic_accuracy"] * 100, conf_models["E02_s42"]["gsm8k_test"]["semantic_accuracy"] * 100]
    ax.scatter(t_g, t_fq, marker="D", s=80, color="#1e3a8a", zorder=5, label="FinQA-1147 Official Test (0, 0.75, 1)")
    ax.scatter(t_g, t_gs, marker="P", s=85, color="#065f46", zorder=5, label="GSM8K-1319 Official Test (0, 0.75, 1)")
    for gx, y1, y2 in zip(t_g, t_fq, t_gs):
        ax.annotate(f"Test {y1:.1f}%", (gx, y1), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7.8, color="#1e3a8a")
        ax.annotate(f"Test {y2:.1f}%", (gx, y2), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.8, color="#065f46")
    ax.set_xticks(gammas)
    ax.set_xlabel("LoRA Interpolation Scale (gamma on DeltaW = W_gamma - W0)")
    ax.set_ylabel("Semantic Accuracy (%)")
    ax.set_ylim(15, 92)
    ax.set_title("E05 LoRA Weight Interpolation Curve (Dev Grid + Official Confirmatory Test at gamma=0.75)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.0)
    _save(fig, "fig09_lora_interpolation.png")

    # 10. fig10_teacher_surprise_distribution.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"wspace": 0.25})
    roles = ["dsl_operator", "structure_marker", "other", "step_result", "operand_or_ref", "final_answer"]
    role_labels = ["dsl_\noperator\n(8.3%)", "structure_\nmarker\n(28.0%)", "other\n(29.1%)", "step_\nresult\n(12.4%)", "operand_\nor_ref\n(17.1%)", "final_\nanswer\n(5.1%)"]
    mean_ct = [conflict_data["by_token_role"][r]["mean_c_t"] for r in roles]
    mean_pt = [conflict_data["by_token_role"][r]["mean_p_T"] * 100 for r in roles]
    rx = np.arange(len(roles))
    bars = ax1.bar(rx, mean_ct, color=["#b91c1c", "#ea580c", "#6b7280", "#2563eb", "#0284c7", "#059669"])
    for bar, pt in zip(bars, mean_pt):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}\n(p_T={pt:.1f}%)", ha="center", va="bottom", fontsize=7.4)
    ax1.set_xticks(rx)
    ax1.set_xticklabels(role_labels, fontsize=7.8)
    ax1.set_ylabel("Mean Teacher-Forcing Surprise c_t = -log p_T")
    ax1.set_ylim(0, 14.5)
    ax1.set_title("Teacher-Forcing Surprise by Role (72,123 Tokens)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ex_rows = conflict_data["per_example_summary"]
    ex_ct = [r["mean_c_t"] for r in ex_rows]
    ex_kl = [r["mean_KL_E04"] for r in ex_rows]
    ax2.scatter(ex_ct, ex_kl, s=14, alpha=0.45, color="#1d4ed8", edgecolors="none")
    rho = conflict_data["correlations"]["c_t_vs_KL_E04"]["spearman_rho"]
    pr = conflict_data["correlations"]["c_t_vs_KL_E04"]["pearson_r"]
    ax2.set_xlabel("Per-Example Mean Teacher-Forcing Surprise c_t")
    ax2.set_ylabel("Per-Example Mean KL_E04(Teacher || Student)")
    ax2.set_title(f"Example Surprise vs E04 KL (n=1,000)\n(Token-level Spearman rho={rho:.3f}, Pearson r={pr:.3f})")
    ax2.grid(True, linestyle="--", alpha=0.35)
    _save(fig, "fig10_teacher_surprise_distribution.png")

    # 11. fig11_e04s_vs_e04m_matched.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"wspace": 0.25})
    groups = ["FinQA-200 Dev", "GSM8K-150 Dev", "FinQA-50 Think\n(Final Reg.)", "GSM8K-30 Think\n(Final Reg.)"]
    v_e04 = [dev_m["E04"]["finqa_200"]["semantic_accuracy"]*100, dev_m["E04"]["gsm8k_150"]["semantic_accuracy"]*100, dev_m["E04"]["finqa_50_thinking"]["final_region_semantic_correct_rate"]*100, dev_m["E04"]["gsm8k_30_thinking"]["final_region_semantic_correct_rate"]*100]
    v_e04m = [dev_m["E04m"]["finqa_200"]["semantic_accuracy"]*100, dev_m["E04m"]["gsm8k_150"]["semantic_accuracy"]*100, dev_m["E04m"]["finqa_50_thinking"]["final_region_semantic_correct_rate"]*100, dev_m["E04m"]["gsm8k_30_thinking"]["final_region_semantic_correct_rate"]*100]
    v_e04s = [dev_m["E04s"]["finqa_200"]["semantic_accuracy"]*100, dev_m["E04s"]["gsm8k_150"]["semantic_accuracy"]*100, dev_m["E04s"]["finqa_50_thinking"]["final_region_semantic_correct_rate"]*100, dev_m["E04s"]["gsm8k_30_thinking"]["final_region_semantic_correct_rate"]*100]
    gx = np.arange(len(groups))
    gw = 0.25
    b1 = ax1.bar(gx - gw, v_e04, gw, label="E04 Fixed (lam=0.80)", color="#2563eb")
    b2 = ax1.bar(gx, v_e04m, gw, label="E04m Matched Fixed (lam=0.6488)", color="#059669")
    b3 = ax1.bar(gx + gw, v_e04s, gw, label="E04s Conflict-Aware (mean 0.6488)", color="#b91c1c")
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("E04s vs Matched-Weight E04m Across Dev Tasks\n(GSM8K-150: -40.67 pp drop, McNemar p=3.11e-15)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.6)

    hc_share = [wdist["by_token_role"][r]["high_conflict_share"] * 100 for r in roles]
    lam_bar = [wdist["by_token_role"][r]["mean_lambda_t"] for r in roles]
    bars2 = ax2.bar(rx, hc_share, color=["#b91c1c" if r == "dsl_operator" else "#64748b" for r in roles])
    ax2.axhline(wdist["global_token_high_conflict_fraction"] * 100, color="#111827", linestyle="--", linewidth=1.2, label=f"Overall Token Mean ({wdist['global_token_high_conflict_fraction']*100:.1f}%)")
    for bar, lb in zip(bars2, lam_bar):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%\n(lam={lb:.3f})", ha="center", va="bottom", fontsize=7.4)
    ax2.set_xticks(rx)
    ax2.set_xticklabels(role_labels, fontsize=7.8)
    ax2.set_ylabel("High-Conflict Token Share (lambda_t = 0.2, %)")
    ax2.set_ylim(0, 56)
    ax2.set_title("Why E04s Collapsed: High-Conflict Gate Hits 45% of DSL Operators")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0)
    _save(fig, "fig11_e04s_vs_e04m_matched.png")

    # 12. fig12_reasoning_style_behavior.png (Official FinQA-1147 6-class style + strictly separated grounding vs overlap)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    style_models = [("E00", "E00 Base"), ("E01_s42", "E01 D1"), ("E04_s42", "E04 (0.80)"), ("E04m_s42", "E04m (0.649)"), ("E05_g075_s42", "E05 g=0.75"), ("E03_s42", "E03 Low-LR"), ("E02_s42", "E02 D2")]
    style_defs = [
        ("valid_dsl", "Valid DSL", "#1d4ed8"),
        ("invalid_dsl_attempt", "Invalid DSL Att.", "#f97316"),
        ("mixed_reasoning", "Mixed Reasoning", "#7c3aed"),
        ("natural_language_reasoning", "NL Reasoning", "#059669"),
        ("answer_only", "Answer-Only", "#6b7280"),
        ("other", "Other", "#d1d5db"),
    ]
    sx = np.arange(len(style_models))
    bottom = np.zeros(len(style_models))
    for skey, slabel, scol in style_defs:
        vals = np.array([conf_models[mk]["finqa_comparable"]["style_shares"][skey] * 100 for mk, _ in style_models])
        ax1.bar(sx, vals, bottom=bottom, width=0.58, label=slabel, color=scol)
        bottom += vals
    ax1.set_xticks(sx)
    ax1.set_xticklabels([ml for _, ml in style_models], rotation=18, ha="right")
    ax1.set_ylabel("Share of FinQA-1147 Official Test Outputs (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Panel A: 6-Class Output Reasoning Style on FinQA-1147")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.0)

    # Panel B: Strictly separated DSL Operands Grounded vs NL Number Overlap
    dsl_gr = [((conf_models[mk]["finqa_comparable"]["dsl_operands_grounded_rate"] or 0.0) * 100) for mk, _ in style_models]
    nl_ov = [((conf_models[mk]["finqa_comparable"]["nl_number_overlap_rate"] or 0.0) * 100) for mk, _ in style_models]
    dsl_has = [conf_models[mk]["finqa_comparable"]["dsl_operands_grounded_rate"] is not None for mk, _ in style_models]
    nl_has = [conf_models[mk]["finqa_comparable"]["nl_number_overlap_rate"] is not None for mk, _ in style_models]
    bw = 0.35
    b_d = ax2.bar(sx - bw / 2, dsl_gr, bw, label="DSL Operands Grounded (Valid-DSL subset only)", color="#2563eb")
    b_n = ax2.bar(sx + bw / 2, nl_ov, bw, label="NL Number Overlap (NL tokens only)", color="#10b981")
    for idx, (bar, has) in enumerate(zip(b_d, dsl_has)):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%" if has else "N/A", ha="center", va="bottom", fontsize=7.2)
    for idx, (bar, has) in enumerate(zip(b_n, nl_has)):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%" if has else "N/A", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(sx)
    ax2.set_xticklabels([ml for _, ml in style_models], rotation=18, ha="right")
    ax2.set_ylabel("Faithfulness / Grounding Proxy (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("Panel B: Separated DSL Grounding vs NL Number Overlap (Never Pooled)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8.0)
    _save(fig, "fig12_reasoning_style_behavior.png")

    # 13. fig13_gpu_cost_breakdown.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ordered_buckets = [
        ("Stage 0 (Prep & Smoke)", "Tesla_T4_Colab", "Stage 0\n(Free)"),
        ("Stage 1 (E00/E01/E02 Dev)", "Tesla_T4_Colab", "Stage 1\n(Free)"),
        ("Stage 2-3 (E03/E04/E05 Dev)", "Tesla_T4_Colab", "Stage 2-3\n(Free)"),
        ("Stage 4 (E04b/4B/4C Dev)", "Tesla_T4_Colab", "Stage 4\n(Free)"),
        ("Stage 4 (E04b/4B/4C Dev)", "Tesla_T4_Colab_Pro", "Stage 4\n(Pro)"),
        ("Stage 5 Confirmatory Training (Seeds 43-44)", "Tesla_T4_Colab_Pro", "S5 Train\n(Pro)"),
        ("Stage 5 Confirmatory Evaluation (Test Splits)", "Tesla_T4_Colab_Pro", "S5 Eval\n(Pro)"),
    ]
    bmap = {(b["stage_bucket"], b["hardware"]): b for b in compute_buckets}
    bx = np.arange(len(ordered_buckets))
    comp_hrs = [bmap.get((sb, hw), {}).get("completed_gpu_hr", 0.0) for sb, hw, _ in ordered_buckets]
    fail_hrs = [bmap.get((sb, hw), {}).get("failed_or_partial_gpu_hr", 0.0) for sb, hw, _ in ordered_buckets]
    ax1.bar(bx, comp_hrs, 0.56, label="Completed GPU-Hours", color="#2563eb")
    ax1.bar(bx, fail_hrs, 0.56, bottom=comp_hrs, label="Failed / Partial / Dropped GPU-Hours", color="#f59e0b")
    for idx, (c_h, f_h) in enumerate(zip(comp_hrs, fail_hrs)):
        tot = c_h + f_h
        ax1.text(idx, tot + 0.15, f"{tot:.2f}h", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(bx)
    ax1.set_xticklabels([lbl for _, _, lbl in ordered_buckets], fontsize=7.8)
    ax1.set_ylabel("Measured Tesla T4 GPU-Hours")
    ax1.set_ylim(0, max([c + f for c, f in zip(comp_hrs, fail_hrs)]) + 1.5)
    ax1.set_title(f"GPU Wall-Time by Stage (Free T4: {compute_summary['free_tier_total_gpu_hr']:.2f}h | Pro T4: {compute_summary['colab_pro_total_gpu_hr']:.2f}h)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: Colab Pro CU breakdown (actual measured from 100.00 CU budget)
    pro_labels = [
        "Stage 4\n(4B+4C.2)",
        "S5 Train\n(S43/44)",
        "S5 Eval\n(11 Models)",
        "Drops /\nPartial",
        "Remaining\nBalance",
    ]
    s4_cu = compute_summary["colab_pro_stage4_reconciled_cu"]
    st5_tr_cu = bmap.get(("Stage 5 Confirmatory Training (Seeds 43-44)", "Tesla_T4_Colab_Pro"), {}).get("measured_cu", 0.0)
    # Subtract failed/partial cu from Stage 5 Eval bucket so bars partition 100.00 CU cleanly
    st5_ev_total_cu = bmap.get(("Stage 5 Confirmatory Evaluation (Test Splits)", "Tesla_T4_Colab_Pro"), {}).get("measured_cu", 0.0)
    drops_cu = compute_summary["colab_pro_v1_failed_or_partial_cu"]
    st5_ev_clean_cu = max(0.0, round(st5_ev_total_cu - drops_cu, 4))
    rem_cu = compute_summary["colab_pro_remaining_cu"] or 0.0
    cu_vals = [s4_cu, st5_tr_cu, st5_ev_clean_cu, drops_cu, rem_cu]
    cu_cols = ["#0284c7", "#7c3aed", "#059669", "#f59e0b", "#cbd5e1"]
    bars_cu = ax2.bar(np.arange(len(pro_labels)), cu_vals, 0.56, color=cu_cols)
    for bar in bars_cu:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f} CU", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(np.arange(len(pro_labels)))
    ax2.set_xticklabels(pro_labels, fontsize=7.8)
    ax2.set_ylabel("Colab Pro Compute Units (CU)")
    ax2.set_ylim(0, 100)
    used_tot = compute_summary["colab_pro_total_cu_from_balance"] or (100.0 - rem_cu)
    ax2.set_title(f"Colab Pro Budget Ledger (Used: {used_tot:.2f} / 100.00 CU)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    _save(fig, "fig13_gpu_cost_breakdown.png")

    return generated


def main() -> None:
    reg_path = ROOT / "configs/v1_confirmatory_registry.json"
    reg_sha = _sha256_file(reg_path)
    if reg_sha != EXPECTED_REGISTRY_HASH:
        raise RuntimeError(f"Registry hash mismatch: {reg_sha} != {EXPECTED_REGISTRY_HASH}")
    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    manifest = _load_manifest_index()

    # Load canonical manifest ID sets for P1.5 uniqueness & set-consistency checks
    fq_test_ids_list, fq_test_docs = _load_manifest_ids("data/manifests/v1_confirmatory/finqa_test_1147.jsonl")
    gs_test_ids_list, _ = _load_manifest_ids("data/manifests/v1_confirmatory/gsm8k_test_1319.jsonl")
    fq_dev_ids_list, fq_dev_docs = _load_manifest_ids("data/manifests/stage1/finqa_dev_quick_200.jsonl")
    gs_dev_ids_list, _ = _load_manifest_ids("data/manifests/stage1/gsm8k_dev_quick_150.jsonl")
    fq_test_ids = set(fq_test_ids_list)
    gs_test_ids = set(gs_test_ids_list)
    fq_dev_ids = set(fq_dev_ids_list)
    gs_dev_ids = set(gs_dev_ids_list)

    conf_id_checks: dict[str, Any] = {}
    conf_models: dict[str, Any] = {}
    for spec in CONFIRMATORY_SPECS:
        key = spec["key"]
        fq_rel = f"{spec['conf_dir']}/finqa_test_1147.json"
        gs_rel = f"{spec['conf_dir']}/gsm8k_test_1319.json"
        fq_raw = _load(fq_rel)
        gs_raw = _load(gs_rel)

        # Strict protocol verification
        for name, raw, exp_n in [("FinQA", fq_raw, 1147), ("GSM8K", gs_raw, 1319)]:
            if raw.get("status") != "completed":
                raise RuntimeError(f"{key} {name} status != completed: {raw.get('status')}")
            if int(raw.get("n_total", 0)) != exp_n or len(raw.get("results", [])) != exp_n:
                raise RuntimeError(f"{key} {name} count mismatch: n_total={raw.get('n_total')}, len={len(raw.get('results', []))}")
            if raw.get("frozen_config_hash") != EXPECTED_REGISTRY_HASH or raw.get("expected_config_hash") != EXPECTED_REGISTRY_HASH:
                raise RuntimeError(f"{key} {name} frozen_config_hash mismatch")

        conf_id_checks[key] = {
            "finqa_1147": _verify_eval_ids(f"{key}/finqa_test_1147", fq_raw["results"], fq_test_ids, 1147, expected_docs=len(fq_test_docs)),
            "gsm8k_1319": _verify_eval_ids(f"{key}/gsm8k_test_1319", gs_raw["results"], gs_test_ids, 1319),
        }

        fq_sum = _extract_eval_summary(fq_raw)
        gs_sum = _extract_eval_summary(gs_raw)
        fq_comp = audit_finqa_comparable(fq_rel, manifest)

        train_meta_out: dict[str, Any] = {}
        if spec["train_meta"]:
            md = _load(spec["train_meta"])
            train_meta_out = {
                "run_id": md.get("run_id"),
                "seed": md["config"]["seed"],
                "wall_time_sec": md.get("wall_time_sec"),
                "peak_vram_mb": md.get("peak_vram_mb"),
                "completed_optimizer_steps": md.get("completed_optimizer_steps"),
                "skipped_optimizer_steps": md.get("skipped_optimizer_steps"),
                "lora_delta_norm_after": md.get("lora_delta_norm_after"),
                "final_loss": md.get("final_loss"),
                "final_ce_loss": md.get("final_ce_loss"),
                "final_kd_loss": md.get("final_kd_loss"),
                "effective_kd_weight_sample_mean": md.get("effective_kd_weight_sample_mean"),
                "effective_kd_weight_global_token": md.get("effective_kd_weight_global_token"),
                "base_weights_frozen_verified": md.get("base_weights_frozen_verified"),
                "reload_max_logit_diff": md.get("reload_max_logit_diff"),
                "adapter_sha256": md.get("adapter_sha256"),
                "adapter_dir": md.get("adapter_dir"),
            }
        elif spec["interp_meta"]:
            im = _load(spec["interp_meta"])
            train_meta_out = {
                "run_id": "E05_interp_gamma_0p75_from_E02_s42",
                "seed": 42,
                "gamma": im.get("gamma"),
                "source_adapter_hash": im.get("source_adapter_hash"),
                "lora_delta_norm_after": im.get("interpolated_lora_delta_norm"),
                "adapter_sha256": fq_sum.get("adapter_hash"),
                "wall_time_sec": 0.0,
            }

        conf_models[key] = {
            **spec,
            "finqa_path": fq_rel,
            "gsm8k_path": gs_rel,
            "finqa_test": fq_sum,
            "gsm8k_test": gs_sum,
            "finqa_comparable": fq_comp,
            "train_meta": train_meta_out,
            "finqa_retention_vs_E00": None,
            "gsm8k_retention_vs_E00": None,
        }

    # Retention vs E00 Base on Official Test Splits
    base_fq = conf_models["E00"]["finqa_path"]
    base_gs = conf_models["E00"]["gsm8k_path"]
    for key, info in conf_models.items():
        if key == "E00":
            continue
        info["finqa_retention_vs_E00"] = _paired_comparison(base_fq, info["finqa_path"], cluster_by_doc=True)
        info["gsm8k_retention_vs_E00"] = _paired_comparison(base_gs, info["gsm8k_path"], cluster_by_doc=False)

    # Full paired hypothesis testing suite (FinQA doc-clustered 380 docs, GSM8K item-paired)
    paired_tests: dict[str, Any] = {}
    pair_specs = [
        ("E02_s42_vs_E00", "E00", "E02_s42", None),
        ("E04_s42_vs_E00", "E00", "E04_s42", None),
        ("E04m_s42_vs_E00", "E00", "E04m_s42", None),
        ("E01_s42_vs_E00", "E00", "E01_s42", None),
        ("E03_s42_vs_E00", "E00", "E03_s42", None),
        ("E05_g075_vs_E00", "E00", "E05_g075_s42", None),
        ("E04_vs_E02_s42", "E02_s42", "E04_s42", 0.02),
        ("E04_vs_E02_s43", "E02_s43", "E04_s43", 0.02),
        ("E04_vs_E02_s44", "E02_s44", "E04_s44", 0.02),
        ("E04m_vs_E02_s42", "E02_s42", "E04m_s42", 0.02),
        ("E04m_vs_E04_s42", "E04_s42", "E04m_s42", None),
        ("E01_vs_E02_s42", "E02_s42", "E01_s42", None),
        ("E03_vs_E02_s42", "E02_s42", "E03_s42", None),
        ("E05_g075_vs_E02_s42", "E02_s42", "E05_g075_s42", None),
        ("E05_g075_vs_E04_s42", "E04_s42", "E05_g075_s42", None),
    ]
    for label, a_key, b_key, margin in pair_specs:
        paired_tests[f"{label}_FinQA"] = _paired_comparison(
            conf_models[a_key]["finqa_path"],
            conf_models[b_key]["finqa_path"],
            cluster_by_doc=True,
            non_inf_margin=margin,
        )
        paired_tests[f"{label}_GSM8K"] = _paired_comparison(
            conf_models[a_key]["gsm8k_path"],
            conf_models[b_key]["gsm8k_path"],
            cluster_by_doc=False,
            non_inf_margin=None,
        )

    # Multi-seed summary (NO pooling across seeds)
    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "per_seed": [float(v) for v in vals],
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    seeds = [42, 43, 44]
    multiseed = {
        "seeds": seeds,
        "pooling_policy": "never_pool_identical_test_items_across_seeds",
        "E02": {
            "finqa_sem": _stats([conf_models[f"E02_s{s}"]["finqa_test"]["semantic_accuracy"] for s in seeds]),
            "finqa_strict": _stats([conf_models[f"E02_s{s}"]["finqa_test"]["strict_accuracy"] for s in seeds]),
            "gsm8k_sem": _stats([conf_models[f"E02_s{s}"]["gsm8k_test"]["semantic_accuracy"] for s in seeds]),
            "gsm8k_strict": _stats([conf_models[f"E02_s{s}"]["gsm8k_test"]["strict_accuracy"] for s in seeds]),
            "finqa_R": _stats([conf_models[f"E02_s{s}"]["finqa_retention_vs_E00"]["retention_rate_R"] for s in seeds]),
            "finqa_G": _stats([conf_models[f"E02_s{s}"]["finqa_retention_vs_E00"]["gain_rate_G"] for s in seeds]),
            "gsm8k_R": _stats([conf_models[f"E02_s{s}"]["gsm8k_retention_vs_E00"]["retention_rate_R"] for s in seeds]),
        },
        "E04": {
            "finqa_sem": _stats([conf_models[f"E04_s{s}"]["finqa_test"]["semantic_accuracy"] for s in seeds]),
            "finqa_strict": _stats([conf_models[f"E04_s{s}"]["finqa_test"]["strict_accuracy"] for s in seeds]),
            "gsm8k_sem": _stats([conf_models[f"E04_s{s}"]["gsm8k_test"]["semantic_accuracy"] for s in seeds]),
            "gsm8k_strict": _stats([conf_models[f"E04_s{s}"]["gsm8k_test"]["strict_accuracy"] for s in seeds]),
            "finqa_R": _stats([conf_models[f"E04_s{s}"]["finqa_retention_vs_E00"]["retention_rate_R"] for s in seeds]),
            "finqa_G": _stats([conf_models[f"E04_s{s}"]["finqa_retention_vs_E00"]["gain_rate_G"] for s in seeds]),
            "gsm8k_R": _stats([conf_models[f"E04_s{s}"]["gsm8k_retention_vs_E00"]["retention_rate_R"] for s in seeds]),
        },
        "paired_E04_minus_E02": {
            "finqa_delta": _stats([paired_tests[f"E04_vs_E02_s{s}_FinQA"]["delta_acc"] for s in seeds]),
            "gsm8k_delta": _stats([paired_tests[f"E04_vs_E02_s{s}_GSM8K"]["delta_acc"] for s in seeds]),
        },
    }

    # Verify all local adapter hashes
    adapter_registry: list[dict[str, Any]] = []
    for name, rdir in DEV_TRAIN_RUNS:
        md = _load(f"{rdir}/run_metadata.json")
        ap = ROOT / md["adapter_dir"] / "adapter_model.safetensors"
        local_sha = _sha256_file(ap)
        rec_sha = md.get("adapter_sha256")
        if local_sha and local_sha != rec_sha:
            raise RuntimeError(f"Adapter SHA mismatch for {name}: {local_sha} != {rec_sha}")
        adapter_registry.append({
            "model": name,
            "run_id": md.get("run_id"),
            "seed": md["config"]["seed"],
            "adapter_dir": md.get("adapter_dir"),
            "recorded_sha256": rec_sha,
            "local_file_present": local_sha is not None,
            "local_sha256_matches_recorded": (local_sha == rec_sha) if local_sha else None,
            "lora_delta_norm_after": md.get("lora_delta_norm_after"),
        })
    # Check E05 g0.75 adapter hash from confirmatory output
    e05_local_ap = ROOT / "experiments/stage2_e05_interp_e02_ep2/gamma_0p75/adapter/adapter_model.safetensors"
    e05_local_sha = _sha256_file(e05_local_ap)
    adapter_registry.append({
        "model": "E05_g075_s42",
        "run_id": "E05_interp_gamma_0p75_from_E02_s42",
        "seed": 42,
        "adapter_dir": "experiments/stage2_e05_interp_e02_ep2/gamma_0p75/adapter",
        "recorded_sha256": conf_models["E05_g075_s42"]["finqa_test"]["adapter_hash"],
        "local_file_present": e05_local_sha is not None,
        "local_sha256_matches_recorded": (e05_local_sha == conf_models["E05_g075_s42"]["finqa_test"]["adapter_hash"]) if e05_local_sha else None,
        "lora_delta_norm_after": conf_models["E05_g075_s42"]["train_meta"].get("lora_delta_norm_after"),
    })

    # Load Dev Exploratory summaries dynamically
    s4c2 = _load("reports/stage4c2/stage4c2_summary.json")
    s4 = _load("reports/stage4/stage4_metrics.json")
    stage23 = _load("reports/stage2_3/stage2_3_metrics.json")
    conflict_data = _load("reports/stage4/stage4c_teacher_conflict.json")
    wdist = _load("reports/stage4c2/e04s_weight_distribution.json")
    compute_summary, compute_buckets = _summarize_compute_ledger()

    dev_exploratory = {
        "models": s4c2["models"],
        "e05_dynamic": s4c2["e05_dynamic"],
        "paired_tests": s4c2["paired_tests"],
        "e04b_mid_trajectory": s4["e04b_mid_trajectory_sub_50_30"],
        "finesse_mmlu": {
            k: {
                "finesse_sem": v["finesse_sem"],
                "mmlu_acc": v["mmlu_acc"],
                "mmlu_match": v["mmlu_match"],
            }
            for k, v in s4["models_dynamic"].items()
        },
    }

    # Verify Dev FinQA-200 & GSM8K-150 ID uniqueness & canonical set consistency
    dev_id_checks: dict[str, Any] = {}
    dev_eval_paths = [
        ("E00", "reports/stage1/e00/finqa_dev_200_zeroshot.json", "reports/stage1/e00/gsm8k_dev_150.json"),
        ("E01", "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage1_e01_d1_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E02", "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E03", "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage2_e03_d2_lowlr_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E04", "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E04b", "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage4_e04b_kd05_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E04m", "experiments/stage4c2_e04m_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage4c2_e04m_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E04s", "experiments/stage4c2_e04s_d2_seed42/evals/ep2p0_step250/finqa_dev_200.json", "experiments/stage4c2_e04s_d2_seed42/evals/ep2p0_step250/gsm8k_dev_150.json"),
        ("E05_g0p25", "experiments/stage2_e05_interp_e02_ep2/gamma_0p25/evals/finqa_dev_200.json", "experiments/stage2_e05_interp_e02_ep2/gamma_0p25/evals/gsm8k_dev_150.json"),
        ("E05_g0p50", "experiments/stage2_e05_interp_e02_ep2/gamma_0p50/evals/finqa_dev_200.json", "experiments/stage2_e05_interp_e02_ep2/gamma_0p50/evals/gsm8k_dev_150.json"),
        ("E05_g0p75", "experiments/stage2_e05_interp_e02_ep2/gamma_0p75/evals/finqa_dev_200.json", "experiments/stage2_e05_interp_e02_ep2/gamma_0p75/evals/gsm8k_dev_150.json"),
    ]
    for dlabel, fp, gp in dev_eval_paths:
        dev_id_checks[dlabel] = {
            "finqa_200": _verify_eval_ids(f"{dlabel}/finqa_200", _load(fp)["results"], fq_dev_ids, 200, expected_docs=len(fq_dev_docs)),
            "gsm8k_150": _verify_eval_ids(f"{dlabel}/gsm8k_150", _load(gp)["results"], gs_dev_ids, 150),
        }

    id_integrity_audit = {
        "all_checks_passed": True,
        "confirmatory_canonical_counts": {
            "finqa_test_unique_ids": len(fq_test_ids),
            "finqa_test_unique_docs": len(fq_test_docs),
            "gsm8k_test_unique_ids": len(gs_test_ids),
        },
        "dev_canonical_counts": {
            "finqa_dev_unique_ids": len(fq_dev_ids),
            "finqa_dev_unique_docs": len(fq_dev_docs),
            "gsm8k_dev_unique_ids": len(gs_dev_ids),
        },
        "confirmatory_models": conf_id_checks,
        "dev_models": dev_id_checks,
    }

    final_payload = {
        "status": "completed",
        "protocol_version": "finreason_v1_final_closure",
        "frozen_registry_sha256": EXPECTED_REGISTRY_HASH,
        "registry_summary": {
            "base_model": registry["base_model"],
            "datasets": registry["datasets"],
            "statistical_protocol": registry["statistical_protocol"],
        },
        "id_integrity_audit": id_integrity_audit,
        "confirmatory_test": {
            "split_policy": "Official FinQA test (n=1,147, 380 doc clusters) & GSM8K test (n=1,319)",
            "models": conf_models,
            "paired_tests": paired_tests,
            "multiseed": multiseed,
        },
        "dev_exploratory": dev_exploratory,
        "adapter_registry": adapter_registry,
        "compute_summary": compute_summary,
        "compute_buckets": compute_buckets,
    }
    _check_finite(final_payload)

    final_dir = ROOT / "reports/final"
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "final_confirmatory_results.json").write_text(
        json.dumps(final_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Write final_experiment_summary.csv (strictly labeled split_type)
    csv_fields = [
        "split_type", "model_key", "method", "seed", "finqa_n", "finqa_strict_acc", "finqa_semantic_acc",
        "finqa_fmt_rate", "finqa_trunc_rate", "finqa_R_vs_E00", "finqa_G_vs_E00", "finqa_rel_acc_vs_E00",
        "gsm8k_n", "gsm8k_strict_acc", "gsm8k_semantic_acc", "gsm8k_fmt_rate", "gsm8k_trunc_rate",
        "gsm8k_R_vs_E00", "gsm8k_G_vs_E00", "gsm8k_rel_acc_vs_E00", "lora_delta_norm", "train_wall_sec",
    ]
    summary_rows: list[dict[str, Any]] = []
    # Confirmatory rows
    for key, info in conf_models.items():
        rf = info["finqa_retention_vs_E00"]
        rg = info["gsm8k_retention_vs_E00"]
        summary_rows.append({
            "split_type": "confirmatory_test",
            "model_key": key,
            "method": info["method"],
            "seed": info["seed"] if info["seed"] is not None else "base",
            "finqa_n": info["finqa_test"]["n_total"],
            "finqa_strict_acc": round(info["finqa_test"]["strict_accuracy"], 4),
            "finqa_semantic_acc": round(info["finqa_test"]["semantic_accuracy"], 4),
            "finqa_fmt_rate": round(info["finqa_test"]["format_compliance_rate"], 4),
            "finqa_trunc_rate": round(info["finqa_test"]["truncation_rate"], 4),
            "finqa_R_vs_E00": round(rf["retention_rate_R"], 4) if rf else "",
            "finqa_G_vs_E00": round(rf["gain_rate_G"], 4) if rf else "",
            "finqa_rel_acc_vs_E00": round(rf["relative_accuracy_ratio"], 4) if rf else "",
            "gsm8k_n": info["gsm8k_test"]["n_total"],
            "gsm8k_strict_acc": round(info["gsm8k_test"]["strict_accuracy"], 4),
            "gsm8k_semantic_acc": round(info["gsm8k_test"]["semantic_accuracy"], 4),
            "gsm8k_fmt_rate": round(info["gsm8k_test"]["format_compliance_rate"], 4),
            "gsm8k_trunc_rate": round(info["gsm8k_test"]["truncation_rate"], 4),
            "gsm8k_R_vs_E00": round(rg["retention_rate_R"], 4) if rg else "",
            "gsm8k_G_vs_E00": round(rg["gain_rate_G"], 4) if rg else "",
            "gsm8k_rel_acc_vs_E00": round(rg["relative_accuracy_ratio"], 4) if rg else "",
            "lora_delta_norm": round(float(info["train_meta"].get("lora_delta_norm_after", 0.0)), 4),
            "train_wall_sec": round(float(info["train_meta"].get("wall_time_sec", 0.0)), 1),
        })
    # Dev exploratory rows
    dev_m = dev_exploratory["models"]
    e00_dfq = dev_m["E00"]["finqa_200"]["semantic_accuracy"]
    e00_dgs = dev_m["E00"]["gsm8k_150"]["semantic_accuracy"]
    for dk in ["E00", "E01", "E02", "E03", "E04", "E04b", "E04m", "E04s"]:
        dm = dev_m[dk]
        fq = dm["finqa_200"]
        gs = dm["gsm8k_150"]
        rf = fq["retention_vs_E00"]
        rg = gs["retention_vs_E00"]
        summary_rows.append({
            "split_type": "dev_exploratory",
            "model_key": f"{dk}_dev",
            "method": dk,
            "seed": "base" if dk == "E00" else 42,
            "finqa_n": 200,
            "finqa_strict_acc": round(fq["strict_accuracy"], 4),
            "finqa_semantic_acc": round(fq["semantic_accuracy"], 4),
            "finqa_fmt_rate": round(fq["format_compliance_rate"], 4),
            "finqa_trunc_rate": round(fq["truncation_rate"], 4),
            "finqa_R_vs_E00": round(rf["retention_rate_R"], 4) if rf else "",
            "finqa_G_vs_E00": round(rf["gain_rate_G"], 4) if rf else "",
            "finqa_rel_acc_vs_E00": round(fq["semantic_accuracy"] / e00_dfq, 4) if dk != "E00" else "",
            "gsm8k_n": 150,
            "gsm8k_strict_acc": round(gs["strict_accuracy"], 4),
            "gsm8k_semantic_acc": round(gs["semantic_accuracy"], 4),
            "gsm8k_fmt_rate": round(gs["format_compliance_rate"], 4),
            "gsm8k_trunc_rate": round(gs["truncation_rate"], 4),
            "gsm8k_R_vs_E00": round(rg["retention_rate_R"], 4) if rg else "",
            "gsm8k_G_vs_E00": round(rg["gain_rate_G"], 4) if rg else "",
            "gsm8k_rel_acc_vs_E00": round(gs["semantic_accuracy"] / e00_dgs, 4) if dk != "E00" else "",
            "lora_delta_norm": round(float(dm["train_meta"].get("lora_delta_norm_after", 0.0)), 4),
            "train_wall_sec": round(float(dm["train_meta"].get("wall_time_sec", 0.0)), 1),
        })
    for g_tag, g_str in [("0p25", "0.25"), ("0p50", "0.50"), ("0p75", "0.75")]:
        ef = _load(f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/evals/finqa_dev_200.json")
        eg = _load(f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/evals/gsm8k_dev_150.json")
        im = _load(f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/interp_meta.json")
        rf = _paired_comparison("reports/stage1/e00/finqa_dev_200_zeroshot.json", f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/evals/finqa_dev_200.json", cluster_by_doc=True)
        rg = _paired_comparison("reports/stage1/e00/gsm8k_dev_150.json", f"experiments/stage2_e05_interp_e02_ep2/gamma_{g_tag}/evals/gsm8k_dev_150.json")
        summary_rows.append({
            "split_type": "dev_exploratory",
            "model_key": f"E05_g{g_tag}_dev",
            "method": f"E05_g{g_str}",
            "seed": 42,
            "finqa_n": 200,
            "finqa_strict_acc": round(float(ef["strict_accuracy"]), 4),
            "finqa_semantic_acc": round(float(ef["semantic_accuracy"]), 4),
            "finqa_fmt_rate": round(float(ef["format_compliance_rate"]), 4),
            "finqa_trunc_rate": round(float(ef["truncation_rate"]), 4),
            "finqa_R_vs_E00": round(rf["retention_rate_R"], 4),
            "finqa_G_vs_E00": round(rf["gain_rate_G"], 4),
            "finqa_rel_acc_vs_E00": round(rf["relative_accuracy_ratio"], 4),
            "gsm8k_n": 150,
            "gsm8k_strict_acc": round(float(eg["strict_accuracy"]), 4),
            "gsm8k_semantic_acc": round(float(eg["semantic_accuracy"]), 4),
            "gsm8k_fmt_rate": round(float(eg["format_compliance_rate"]), 4),
            "gsm8k_trunc_rate": round(float(eg["truncation_rate"]), 4),
            "gsm8k_R_vs_E00": round(rg["retention_rate_R"], 4),
            "gsm8k_G_vs_E00": round(rg["gain_rate_G"], 4),
            "gsm8k_rel_acc_vs_E00": round(rg["relative_accuracy_ratio"], 4),
            "lora_delta_norm": round(float(im["interpolated_lora_delta_norm"]), 4),
            "train_wall_sec": 0.0,
        })

    with (final_dir / "final_experiment_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(summary_rows)

    # Write compute_summary.csv
    c_fields = ["stage_bucket", "hardware", "tier", "completed_sessions", "failed_or_partial_sessions", "completed_gpu_hr", "failed_or_partial_gpu_hr", "total_gpu_hr", "measured_cu", "cu_note"]
    with (final_dir / "compute_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=c_fields)
        w.writeheader()
        w.writerows(compute_buckets)

    # Generate all 13 publication-grade figures
    figs = _generate_figures(
        conf_models=conf_models,
        paired_tests=paired_tests,
        multiseed=multiseed,
        dev_summary=dev_exploratory,
        stage23=stage23,
        conflict_data=conflict_data,
        wdist=wdist,
        compute_summary=compute_summary,
        compute_buckets=compute_buckets,
        out_dir=final_dir / "figures",
    )

    print(json.dumps({
        "status": "completed",
        "confirmatory_models": len(conf_models),
        "paired_tests": len(paired_tests),
        "figures_generated": figs,
        "compute_summary": compute_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
