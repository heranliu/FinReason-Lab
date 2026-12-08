"""Recompute the seed-42 development aggregates from archived correctness flags."""

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "replay_grpo_seed42"
sys.path.insert(0, str(ROOT / "src"))

from finreason_lab.retention import compute_learning_retention, paired_bootstrap_ci

SIZES = {"finqa": 200, "gsm8k": 150}
MODELS = {"E00", "E02", "E04", "E06", "E04_CONT", "E09"}
PAIRS = ("E06-E02", "E09-E04", "E09-E04_CONT")
ARCHIVE = {"E02": "stage1_e02_d2_seed42", "E04": "stage3_e04_kd_d2_seed42"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path, expected_hash):
    # Windows checkouts may convert LF to CRLF.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == expected_hash, f"SHA-256 mismatch: {path.name}")
    return [json.loads(line) for line in data.splitlines()]


def check_values(label, recorded, **expected):
    for key, value in expected.items():
        actual = recorded[key]
        require(type(actual) in (int, float) and math.isclose(actual, value, rel_tol=0, abs_tol=1e-12),
                f"{label}.{key}: recorded {actual!r}, computed {value!r}")


def check_task(task, scores, run, summary):
    n = SIZES[task]
    name = f"{task}_dev_quick_{n}.jsonl"
    manifest = read_jsonl(ROOT / "data/manifests/stage1" / name, run["dev_manifest_sha256"][name])
    reference = {item["id"]: item for item in manifest}
    rows = [row for row in scores if row["task"] == task]
    index = {row["id"]: row for row in rows}
    require(len(manifest) == len(reference) == len(rows) == n and index.keys() == reference.keys(),
            f"{task}: missing, duplicate or unexpected item IDs")
    ids = sorted(index)
    pages = [reference[i]["doc_id"] for i in ids] if task == "finqa" else None
    for row in rows:
        for kind in ("semantic", "strict"):
            flags = row[kind]
            require(flags.keys() == MODELS and all(type(v) is int and v in (0, 1) for v in flags.values()),
                    f"{row['id']}: invalid {kind} flags")
        require(all(row["strict"][m] <= row["semantic"][m] for m in MODELS),
                f"{row['id']}: strict score exceeds semantic score")

    sem = {m: [index[i]["semantic"][m] for i in ids] for m in MODELS}
    strict = {m: sum(row["strict"][m] for row in rows) / n for m in MODELS}
    retention = {}
    for model in sorted(MODELS):
        stats = compute_learning_retention(sem["E00"], sem[model])
        retention[model] = stats.retention_rate_R
        result = summary["models"][model][task]
        check_values(f"{model}/{task}", result, n=n, semantic_accuracy=stats.trained_acc,
                     strict_accuracy=strict[model], semantic_correct=sum(sem[model]),
                     strict_correct=sum(row["strict"][model] for row in rows),
                     base_correct=sum(sem["E00"]), retained=stats.n11, lost=stats.n10,
                     gained=stats.n01, retention_rate=stats.retention_rate_R)
        if model != "E00":
            require(result["adapter_hash"] == run["training"][model]["adapter_sha256"],
                    f"{model}/{task}: adapter hash mismatch")

    for pair in PAIRS:
        left, right = pair.split("-")
        stats = compute_learning_retention(sem[right], sem[left])
        ci = paired_bootstrap_ci(sem[right], sem[left], cluster_ids=pages,
                                 n_resamples=5000, seed=42)["delta_acc"]
        check_values(f"{pair}/{task}", summary["comparisons"][pair][task],
                     n=n, n_units=len(set(pages)) if pages else n, wins=stats.n01, losses=stats.n10,
                     delta_accuracy=stats.delta_acc, ci_low=ci["ci_low"], ci_high=ci["ci_high"],
                     delta_strict=strict[left] - strict[right],
                     delta_retention=retention[left] - retention[right])
        print(f"{task} {pair}: {stats.n01} wins, {stats.n10} losses, {stats.delta_acc * 100:+.2f} pp")

    for model, directory in ARCHIVE.items():
        path = ROOT / "experiments" / directory / "evals/ep2p0_step250" / f"{task}_dev_{n}.json"
        old = json.loads(path.read_text(encoding="utf-8"))["results"]
        previous = {r["id"]: r["semantic_correct"] for r in old}
        require(len(old) == n and previous.keys() == index.keys(), f"{model}/{task}: archived IDs differ")
        delta = compute_learning_retention([previous[i] for i in ids], sem[model])
        print(f"{task} {model} retrained vs archived: {sum(previous.values())} -> {sum(sem[model])}/{n}, "
              f"{delta.n01} wins, {delta.n10} losses")


def main():
    run = json.loads((REPORT / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((REPORT / "summary.json").read_text(encoding="utf-8"))
    require(run["split"] == summary["split"] == "dev" and run["seed"] == 42
            and not summary["custom_sizes"] and summary["eval_dtype"] == run["evaluation"]["eval_dtype"] == "fp16",
            "Expected the FP16 seed-42 development study")
    require(summary["models"].keys() == MODELS and summary["comparisons"].keys() == set(PAIRS),
            "Unexpected models or comparisons")
    check_values("bootstrap", summary["bootstrap"], n_resamples=5000, seed=42, confidence=0.95)
    scores = read_jsonl(REPORT / "scores.jsonl", run["scores_sha256"])
    require(len(scores) == sum(SIZES.values()), "Expected 350 items")
    for task in SIZES:
        check_task(task, scores, run, summary)
    print("Verified 350 items, 2,100 model answers and 6 paired comparisons.")


if __name__ == "__main__":
    main()
