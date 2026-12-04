"""Prepare sealed V1.0 confirmatory test manifests (FinQA-1147, GSM8K-1319) and audit train/dev/test isolation."""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finreason_lab.data import format_oracle_evidence, load_json, load_jsonl, save_jsonl, sha256_file  # noqa: E402
from finreason_lab.verify import extract_gsm8k_gold  # noqa: E402


def _extract_doc_key(rid: str) -> str:
    if ".pdf-" in rid:
        return rid.rsplit("-", 1)[0]
    return rid.split("-")[0] if "-" in rid else rid


def _norm_text(txt: str) -> str:
    return re.sub(r"\s+", " ", str(txt or "").strip().lower())


def _download_finqa_test(dst: Path, revision: str) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/czyssrs/FinQA/{revision}/dataset/test.json"
    req = urllib.request.Request(url, headers={"User-Agent": "FinReason-Lab/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dst.write_bytes(resp.read())


def main() -> None:
    reg = json.loads((ROOT / "configs/v1_confirmatory_registry.json").read_text(encoding="utf-8"))
    fq_rev = reg["datasets"]["finqa_test"]["revision"]
    gs_rev = reg["datasets"]["gsm8k_test"]["revision"]

    raw_fq_test_path = ROOT / "data/raw/finqa/test.json"
    _download_finqa_test(raw_fq_test_path, fq_rev)
    fq_test_raw: list[dict[str, Any]] = load_json(raw_fq_test_path)
    if len(fq_test_raw) != 1147:
        raise RuntimeError(f"Expected 1147 FinQA test items, got {len(fq_test_raw)}")

    fq_test_rows: list[dict[str, Any]] = []
    for rec in fq_test_raw:
        rid = str(rec.get("id", ""))
        qa = rec.get("qa", {}) or {}
        fq_test_rows.append(
            {
                "id": rid,
                "doc_id": _extract_doc_key(rid),
                "split": "test",
                "question": str(qa.get("question", "")).strip(),
                "prompt": format_oracle_evidence(rec),
                "gold_answer": str(qa.get("answer", "")),
                "gold_exe_ans": qa.get("exe_ans"),
                "gold_program": str(qa.get("program", "")).strip(),
                "gold_inds": qa.get("gold_inds", {}) or {},
                "table": rec.get("table", []),
            }
        )

    out_dir = ROOT / "data/manifests/v1_confirmatory"
    fq_manifest_path = out_dir / "finqa_test_1147.jsonl"
    save_jsonl(fq_manifest_path, fq_test_rows)

    # Official GSM8K test split (1,319 items)
    gsm_test_ds = load_dataset("openai/gsm8k", "main", split="test", revision=gs_rev)
    if len(gsm_test_ds) != 1319:
        raise RuntimeError(f"Expected 1319 GSM8K test items, got {len(gsm_test_ds)}")

    gs_test_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(gsm_test_ds):
        gold_num, gold_raw = extract_gsm8k_gold(row["answer"])
        if gold_num is None:
            raise RuntimeError(f"Could not parse GSM8K test gold at idx={idx}: {row['answer']}")
        q_txt = row["question"].strip()
        gs_test_rows.append(
            {
                "id": f"gsm8k_test_{idx}",
                "split": "test",
                "question": q_txt,
                "prompt": (
                    "Solve the grade-school math problem carefully and wrap the final numeric answer in <answer>...</answer>.\n\n"
                    f"Question: {q_txt}"
                ),
                "gold_answer": gold_raw,
                "gold_number": gold_num,
            }
        )

    gs_manifest_path = out_dir / "gsm8k_test_1319.jsonl"
    save_jsonl(gs_manifest_path, gs_test_rows)

    # Strict train / dev / test isolation audit
    fq_train_1000 = load_jsonl(ROOT / "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl")
    fq_dev_200 = load_jsonl(ROOT / "data/manifests/stage1/finqa_dev_quick_200.jsonl")
    gs_dev_150 = load_jsonl(ROOT / "data/manifests/stage1/gsm8k_dev_quick_150.jsonl")
    gs_replay_500 = load_jsonl(ROOT / "data/manifests/stage1/gsm8k_replay_pool_500.jsonl")

    fq_train_raw_ids = {str(r.get("id", "")) for r in load_json(ROOT / "data/raw/finqa/train.json")}
    fq_dev_raw_ids = {str(r.get("id", "")) for r in load_json(ROOT / "data/raw/finqa/dev.json")}
    fq_test_ids = {r["id"] for r in fq_test_rows}

    fq_t1000_ids = {r["id"] for r in fq_train_1000}
    fq_d200_ids = {r["id"] for r in fq_dev_200}

    fq_t1000_docs = {str(r.get("doc_id") or _extract_doc_key(r["id"])) for r in fq_train_1000}
    fq_d200_docs = {str(r.get("doc_id") or _extract_doc_key(r["id"])) for r in fq_dev_200}
    fq_test_docs = {r["doc_id"] for r in fq_test_rows}

    fq_raw_train_qs = {_norm_text((r.get("qa") or {}).get("question", "")) for r in load_json(ROOT / "data/raw/finqa/train.json")}
    fq_t1000_qs = {_norm_text(r.get("question", r.get("prompt", "").split("Question:")[-1])) for r in fq_train_1000}
    fq_d200_qs = {_norm_text(r.get("question", r.get("prompt", "").split("Question:")[-1])) for r in fq_dev_200}
    fq_test_qs = {_norm_text(r["question"]) for r in fq_test_rows}

    gsm_dev_qs = {_norm_text(r["question"]) for r in gs_dev_150}
    gsm_rep_qs = {_norm_text(r["question"]) for r in gs_replay_500}
    gsm_test_qs = {_norm_text(r["question"]) for r in gs_test_rows}

    gsm_train_ds = load_dataset("openai/gsm8k", "main", split="train", revision=gs_rev)
    gsm_raw_train_qs = {_norm_text(r["question"]) for r in gsm_train_ds}

    audit = {
        "status": "completed",
        "registry_sha256": sha256_file(ROOT / "configs/v1_confirmatory_registry.json"),
        "manifests": {
            "finqa_raw_test_json": {"path": "data/raw/finqa/test.json", "count": len(fq_test_raw), "sha256": sha256_file(raw_fq_test_path)},
            "finqa_test_1147": {"path": "data/manifests/v1_confirmatory/finqa_test_1147.jsonl", "count": len(fq_test_rows), "sha256": sha256_file(fq_manifest_path)},
            "gsm8k_test_1319": {"path": "data/manifests/v1_confirmatory/gsm8k_test_1319.jsonl", "count": len(gs_test_rows), "sha256": sha256_file(gs_manifest_path)},
        },
        "finqa_isolation": {
            "raw_train_vs_test_id_overlap": len(fq_train_raw_ids & fq_test_ids),
            "raw_dev_vs_test_id_overlap": len(fq_dev_raw_ids & fq_test_ids),
            "train_1000_vs_dev_200_id_overlap": len(fq_t1000_ids & fq_d200_ids),
            "train_1000_vs_test_id_overlap": len(fq_t1000_ids & fq_test_ids),
            "dev_200_vs_test_id_overlap": len(fq_d200_ids & fq_test_ids),
            "train_1000_docs": len(fq_t1000_docs),
            "dev_200_docs": len(fq_d200_docs),
            "test_1147_docs": len(fq_test_docs),
            "train_1000_vs_test_doc_overlap": sorted(fq_t1000_docs & fq_test_docs),
            "dev_200_vs_test_doc_overlap": sorted(fq_d200_docs & fq_test_docs),
            "train_1000_vs_test_norm_question_overlap": sorted(fq_t1000_qs & fq_test_qs),
            "dev_200_vs_test_norm_question_overlap": sorted(fq_d200_qs & fq_test_qs),
            "raw_train_vs_test_norm_question_overlap_count": len(fq_raw_train_qs & fq_test_qs),
        },
        "gsm8k_isolation": {
            "dev_150_vs_test_id_overlap": len({r["id"] for r in gs_dev_150} & {r["id"] for r in gs_test_rows}),
            "dev_150_vs_test_norm_question_overlap": sorted(gsm_dev_qs & gsm_test_qs),
            "replay_500_vs_test_norm_question_overlap": sorted(gsm_rep_qs & gsm_test_qs),
            "raw_train_vs_test_norm_question_overlap": sorted(gsm_raw_train_qs & gsm_test_qs),
        },
    }

    audit_path = ROOT / "reports/final/data_isolation_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
