"""Freeze fixed 50-item FinQA dev subset for Stage 4B and Stage 4A intermediate checks.

Strictly samples from data/manifests/stage1/finqa_dev_quick_200.jsonl (dev split only)
and freezes item IDs + SHA256 metadata before any GPU execution.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finreason_lab.data import sha256_file  # noqa: E402


def main() -> None:
    src_path = ROOT / "data" / "manifests" / "stage1" / "finqa_dev_quick_200.jsonl"
    stage0_path = ROOT / "data" / "manifests" / "stage0" / "finqa_dev_50.jsonl"
    out_dir = ROOT / "data" / "manifests" / "stage4"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "finqa_stage4b_cond_50.jsonl"
    out_meta = out_dir / "finqa_stage4b_cond_50_meta.json"

    with open(src_path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    assert len(items) == 200, f"Expected 200 dev items, got {len(items)}"

    # Group by stratum for proportional deterministic sampling (n=50 out of 200 = 1/4 per stratum)
    rng = random.Random(42)
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for row in items:
        key = str(row.get("stratum", f"step_{row.get('step_count', 1)}"))
        by_stratum[key].append(row)

    selected: list[dict] = []
    strata = sorted(by_stratum.keys())
    # First allocate floor(len * 50 / 200), then distribute remainder greedily by largest fractional part
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for k in strata:
        exact = len(by_stratum[k]) * 50.0 / len(items)
        q = int(exact)
        quotas[k] = q
        remainders.append((exact - q, k))
    rem_need = 50 - sum(quotas.values())
    for _, k in sorted(remainders, reverse=True)[:rem_need]:
        quotas[k] += 1

    for k in strata:
        pool = list(by_stratum[k])
        pool.sort(key=lambda r: str(r["id"]))
        rng.shuffle(pool)
        selected.extend(pool[: quotas[k]])

    # Preserve original 200-dev manifest ordering for deterministic index alignment
    pos_map = {str(r["id"]): idx for idx, r in enumerate(items)}
    selected.sort(key=lambda r: pos_map[str(r["id"])])
    assert len(selected) == 50

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stage0_ids: set[str] = set()
    if stage0_path.exists():
        with open(stage0_path, encoding="utf-8") as f:
            stage0_ids = {str(json.loads(line)["id"]) for line in f if line.strip()}

    sel_ids = [str(r["id"]) for r in selected]
    meta = {
        "status": "frozen_pre_gpu",
        "split": "validation_dev_only",
        "seed": 42,
        "n_total": len(selected),
        "source_manifest": str(src_path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha256_file(src_path),
        "output_manifest": str(out_jsonl.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": sha256_file(out_jsonl),
        "stratum_counts": dict(sorted(Counter(str(r.get("stratum", "")) for r in selected).items())),
        "step_count_counts": dict(sorted(Counter(int(r.get("step_count", 0)) for r in selected).items())),
        "overlap_with_stage0_dev_50": len(set(sel_ids) & stage0_ids) if stage0_ids else None,
        "item_ids": sel_ids,
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Froze {len(selected)} dev items -> {out_jsonl} (sha256={meta['output_sha256']})")
    print(f"Metadata -> {out_meta}")


if __name__ == "__main__":
    main()
