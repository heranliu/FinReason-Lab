"""Non-interactive, subprocess-isolated Stage 0 Colab GPU runner invoked via `google-colab-cli`.

Running each model-loading step in its own `finreason_lab.cli` subprocess guarantees
100% OS-level CPU RAM and CUDA VRAM reclamation between steps on 12.7 GB Colab T4 VMs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

if Path("/content/FinReason-Lab").exists():
    os.chdir("/content/FinReason-Lab")
    _src = "/content/FinReason-Lab/src"
    if _src not in sys.path:
        sys.path.insert(0, _src)

import torch
import yaml

from finreason_lab.cost_model import project_budget
from finreason_lab.data import sha256_file
from finreason_lab.evaluate import compare_backends, evaluate_finqa_vllm
from finreason_lab.retention import compute_learning_retention


def _run_cli(args: list[str]) -> None:
    cmd = [sys.executable, "-u", "-m", "finreason_lab.cli", *args]
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected on Colab runtime.")

    print(f"[GPU] {torch.cuda.get_device_name(0)} | cap={torch.cuda.get_device_capability(0)}", flush=True)

    for meta_file in ("data/manifests/stage0/manifest_meta.json", "data/manifests/stage1/stage1_manifest_meta.json"):
        meta = json.loads(Path(meta_file).read_text(encoding="utf-8"))
        for name, info in meta["manifests"].items():
            actual = sha256_file(Path(info["path"].replace("\\", "/")))
            assert actual == info["sha256"], f"SHA256 mismatch on {name}"
    print("[OK] All Stage 0 & Stage 1 manifest SHA256 hashes verified.", flush=True)

    cfg = yaml.safe_load(Path("configs/stage0.yaml").read_text(encoding="utf-8"))
    m_name = cfg["model"]["name_or_path"]
    m_rev = cfg["model"]["revision"]
    max_tok = int(cfg["evaluation"]["max_new_tokens_non_thinking"])
    bsz = int(cfg["evaluation"]["batch_size"])

    print("[STEP 1/4] Running E00 baseline dev evaluations...", flush=True)
    _run_cli(
        [
            "evaluate",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/finqa_stage0_dev_50.jsonl",
            "--output", "reports/stage0/baseline_dev.json",
            "--split", "dev",
            "--max-new-tokens", str(max_tok),
            "--batch-size", str(bsz),
        ]
    )
    _run_cli(
        [
            "eval-gsm8k",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/gsm8k_stage0_dev_30.jsonl",
            "--output", "reports/stage0/baseline_gsm8k_dev_30.json",
            "--split", "dev",
            "--max-new-tokens", str(max_tok),
            "--batch-size", str(bsz),
        ]
    )
    _run_cli(
        [
            "eval-finesse",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/finesse_clean_dev_30.jsonl",
            "--output", "reports/stage0/baseline_finesse_dev_30.json",
            "--split", "dev",
            "--max-new-tokens", "128",
            "--batch-size", str(bsz),
        ]
    )
    _run_cli(
        [
            "eval-mmlu",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/mmlu_nonfin_val_50.jsonl",
            "--fewshot-dev-path", "data/manifests/stage0/mmlu_nonfin_fewshot_dev.json",
            "--output", "reports/stage0/baseline_mmlu_val_50.json",
            "--split", "validation",
        ]
    )

    print("[STEP 2/4] Running Stage 0 Smoke LoRA SFT (100 D2 samples, seed=42)...", flush=True)
    _run_cli(
        [
            "train-sft",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/finqa_stage0_train_100_d2.jsonl",
            "--output-dir", "experiments/stage0_smoke_d2_seed42",
            "--run-name", "stage0_smoke_d2_seed42",
        ]
    )

    print("[STEP 3/4] Running trained adapter dev evals + optional vLLM check...", flush=True)
    adapter_path = Path("experiments/stage0_smoke_d2_seed42/adapter")
    _run_cli(
        [
            "evaluate",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/finqa_stage0_dev_50.jsonl",
            "--output", "experiments/stage0_smoke_d2_seed42/dev_eval_hf.json",
            "--split", "dev",
            "--adapter-dir", str(adapter_path),
            "--max-new-tokens", str(max_tok),
            "--batch-size", str(bsz),
        ]
    )
    _run_cli(
        [
            "eval-gsm8k",
            "--config", "configs/stage0.yaml",
            "--manifest", "data/manifests/stage0/gsm8k_stage0_dev_30.jsonl",
            "--output", "experiments/stage0_smoke_d2_seed42/gsm8k_dev_30_hf.json",
            "--split", "dev",
            "--adapter-dir", str(adapter_path),
            "--max-new-tokens", str(max_tok),
            "--batch-size", str(bsz),
        ]
    )

    baseline_rep = json.loads(Path("reports/stage0/baseline_dev.json").read_text(encoding="utf-8"))
    e00_gsm = json.loads(Path("reports/stage0/baseline_gsm8k_dev_30.json").read_text(encoding="utf-8"))
    trained_hf = json.loads(Path("experiments/stage0_smoke_d2_seed42/dev_eval_hf.json").read_text(encoding="utf-8"))
    trained_gsm = json.loads(Path("experiments/stage0_smoke_d2_seed42/gsm8k_dev_30_hf.json").read_text(encoding="utf-8"))
    train_meta = json.loads(Path("experiments/stage0_smoke_d2_seed42/run_metadata.json").read_text(encoding="utf-8"))

    finqa_ret = compute_learning_retention(
        [r["correct"] for r in baseline_rep["results"]],
        [r["correct"] for r in trained_hf["results"]],
    )
    gsm_ret = compute_learning_retention(
        [r["correct"] for r in e00_gsm["results"]],
        [r["correct"] for r in trained_gsm["results"]],
    )
    Path("experiments/stage0_smoke_d2_seed42/smoke_retention.json").write_text(
        json.dumps({"finqa": finqa_ret.to_dict(), "gsm8k": gsm_ret.to_dict()}, indent=2),
        encoding="utf-8",
    )

    vllm_status: dict[str, object] = {"supported": False, "error": None, "comparison": None}
    try:
        import vllm  # noqa: F401

        trained_vllm = evaluate_finqa_vllm(
            model_name_or_path=m_name,
            model_revision=m_rev,
            manifest_path=Path("data/manifests/stage0/finqa_stage0_dev_50.jsonl"),
            output_path=Path("experiments/stage0_smoke_d2_seed42/dev_eval_vllm.json"),
            split_name="dev",
            adapter_dir=adapter_path,
            enable_thinking=False,
            max_new_tokens=max_tok,
            do_sample=False,
        )
        vllm_status["supported"] = True
        vllm_status["comparison"] = compare_backends(trained_hf, trained_vllm)
    except Exception as exc:
        vllm_status["error"] = str(exc)

    print("[STEP 4/4] Saving compute_profile.json & budget_projection.json...", flush=True)
    prof_path = Path("reports/stage0/compute_profile.json")
    prof = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}
    prof["status"] = "measured_gpu"
    prof["measured_gpu"] = {
        "hardware": train_meta["hardware"],
        "sft_100_d2_wall_time_sec": train_meta["wall_time_sec"],
        "sft_tokens_per_sec": train_meta["tokens_per_sec"],
        "sft_peak_vram_mb": train_meta["peak_vram_mb"],
        "hf_eval_50_cold_start_sec": baseline_rep["cold_start_sec"],
        "hf_eval_50_gen_time_sec": baseline_rep["gen_time_sec"],
        "hf_eval_tokens_per_sec": baseline_rep["gen_tokens_per_sec"],
        "hf_eval_examples_per_hour": baseline_rep["examples_per_hour"],
        "hf_eval_peak_vram_mb": baseline_rep["peak_vram_mb"],
        "vllm_check": vllm_status,
    }
    prof_path.write_text(json.dumps(prof, indent=2, ensure_ascii=False), encoding="utf-8")

    assumed_rate = float(os.environ.get("COLAB_CU_PER_HOUR", "1.24"))
    proj = project_budget(prof["measured_gpu"], cu_per_hour=assumed_rate, remaining_cu=190.0)
    Path("reports/stage0/budget_projection.json").write_text(json.dumps(proj, indent=2), encoding="utf-8")

    bundle_path = Path("/content/stage0_artifacts.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tf:
        for p in [
            Path("reports/stage0/baseline_dev.json"),
            Path("reports/stage0/baseline_gsm8k_dev_30.json"),
            Path("reports/stage0/baseline_finesse_dev_30.json"),
            Path("reports/stage0/baseline_mmlu_val_50.json"),
            Path("reports/stage0/compute_profile.json"),
            Path("reports/stage0/budget_projection.json"),
            Path("experiments/stage0_smoke_d2_seed42"),
        ]:
            if p.exists():
                tf.add(p, arcname=str(p))
    print(f"[DONE] Bundled Stage 0 GPU artifacts to {bundle_path}", flush=True)


if __name__ == "__main__":
    main()
