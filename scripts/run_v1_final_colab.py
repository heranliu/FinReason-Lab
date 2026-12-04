"""Remote GPU execution script for FinReason-Lab V1.0 confirmatory evaluation and multi-seed training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_REL = "configs/v1_confirmatory_registry.json"
TRAIN_MANIFEST = "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl"
FINQA_TEST = "data/manifests/v1_confirmatory/finqa_test_1147.jsonl"
GSM8K_TEST = "data/manifests/v1_confirmatory/gsm8k_test_1319.jsonl"

TRAIN_JOBS = {
    "train_e02_s43": {
        "cmd": "train-sft",
        "cfg": "configs/stage5_e02_d2_seed43.yaml",
        "out_dir": "experiments/stage5_e02_d2_seed43",
    },
    "train_e04_s43": {
        "cmd": "train-kd",
        "cfg": "configs/stage5_e04_kd_seed43.yaml",
        "out_dir": "experiments/stage5_e04_kd_d2_seed43",
    },
    "train_e02_s44": {
        "cmd": "train-sft",
        "cfg": "configs/stage5_e02_d2_seed44.yaml",
        "out_dir": "experiments/stage5_e02_d2_seed44",
    },
    "train_e04_s44": {
        "cmd": "train-kd",
        "cfg": "configs/stage5_e04_kd_seed44.yaml",
        "out_dir": "experiments/stage5_e04_kd_d2_seed44",
    },
}

EVAL_JOBS = {
    "eval_e00": {
        "cfg": "configs/stage0.yaml",
        "adapter": None,
        "out_dir": "experiments/v1_confirmatory/E00_base",
    },
    "eval_e02_s42": {
        "cfg": "configs/stage1_e02_d2.yaml",
        "adapter": "experiments/stage1_e02_d2_seed42/adapter",
        "out_dir": "experiments/v1_confirmatory/E02_d2_seed42",
    },
    "eval_e04_s42": {
        "cfg": "configs/stage3_e04_kd.yaml",
        "adapter": "experiments/stage3_e04_kd_d2_seed42/adapter",
        "out_dir": "experiments/v1_confirmatory/E04_kd08_seed42",
    },
    "eval_e04m_s42": {
        "cfg": "configs/stage4c2_e04m.yaml",
        "adapter": "experiments/stage4c2_e04m_d2_seed42/adapter",
        "out_dir": "experiments/v1_confirmatory/E04m_kd0649_seed42",
    },
    "eval_e02_s43": {
        "cfg": "configs/stage5_e02_d2_seed43.yaml",
        "adapter": "experiments/stage5_e02_d2_seed43/adapter",
        "out_dir": "experiments/v1_confirmatory/E02_d2_seed43",
    },
    "eval_e04_s43": {
        "cfg": "configs/stage5_e04_kd_seed43.yaml",
        "adapter": "experiments/stage5_e04_kd_d2_seed43/adapter",
        "out_dir": "experiments/v1_confirmatory/E04_kd08_seed43",
    },
    "eval_e02_s44": {
        "cfg": "configs/stage5_e02_d2_seed44.yaml",
        "adapter": "experiments/stage5_e02_d2_seed44/adapter",
        "out_dir": "experiments/v1_confirmatory/E02_d2_seed44",
    },
    "eval_e04_s44": {
        "cfg": "configs/stage5_e04_kd_seed44.yaml",
        "adapter": "experiments/stage5_e04_kd_d2_seed44/adapter",
        "out_dir": "experiments/v1_confirmatory/E04_kd08_seed44",
    },
    "eval_e01_s42": {
        "cfg": "configs/stage1_e01_d1.yaml",
        "adapter": "experiments/stage1_e01_d1_seed42/adapter",
        "out_dir": "experiments/v1_confirmatory/E01_d1_seed42",
    },
    "eval_e03_s42": {
        "cfg": "configs/stage2_e03_lowlr.yaml",
        "adapter": "experiments/stage2_e03_d2_lowlr_seed42/adapter",
        "out_dir": "experiments/v1_confirmatory/E03_lowlr_seed42",
    },
    "eval_e05_g075": {
        "cfg": "configs/stage1_e02_d2.yaml",
        "adapter": "experiments/stage1_e02_d2_seed42/adapter",
        "interp_gamma": 0.75,
        "interp_out": "experiments/stage2_e05_interp_e02_ep2/gamma_0p75/adapter",
        "out_dir": "experiments/v1_confirmatory/E05_interp_g075_seed42",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cli(args: list[str]) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, "-u", "-m", "finreason_lab.cli", *args]
    print(f"\n>>> CLI: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)


def _is_completed(json_path: Path, expected_n: int) -> bool:
    if not json_path.exists():
        return False
    try:
        d = json.loads(json_path.read_text(encoding="utf-8"))
        return d.get("status") == "completed" and len(d.get("results", [])) == expected_n
    except Exception:
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, choices=list(TRAIN_JOBS) + list(EVAL_JOBS))
    p.add_argument("--task", choices=["finqa", "gsm8k", "all"], default="all")
    args = p.parse_args()

    reg_path = ROOT / REGISTRY_REL
    if not reg_path.exists():
        raise FileNotFoundError(f"Missing frozen registry: {reg_path}")
    reg_hash = _sha256(reg_path)

    import torch
    print(f"=== V1.0 Final Runner job={args.job} task={args.task} cuda={torch.cuda.is_available()} reg_sha={reg_hash[:12]} ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    if args.job in TRAIN_JOBS:
        spec = TRAIN_JOBS[args.job]
        _run_cli([spec["cmd"], "--config", spec["cfg"], "--manifest", TRAIN_MANIFEST, "--output-dir", spec["out_dir"]])
        meta_path = ROOT / spec["out_dir"] / "run_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("base_weights_frozen_verified"):
            raise RuntimeError("base_weights_frozen_verified is False!")
        if float(meta.get("reload_max_logit_diff", 1.0)) != 0.0:
            raise RuntimeError(f"reload_max_logit_diff != 0.0: {meta.get('reload_max_logit_diff')}")
        if int(meta.get("attempted_steps", 0)) != 250 or int(meta.get("skipped_optimizer_steps", 99)) > 5:
            raise RuntimeError(f"Unexpected optimizer steps: attempted={meta.get('attempted_steps')} completed={meta.get('completed_optimizer_steps')} skipped={meta.get('skipped_optimizer_steps')}")
        print(f"Training invariants PASSED for {args.job}.", flush=True)
        return

    spec = EVAL_JOBS[args.job]
    out_dir = ROOT / spec["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_arg = spec["adapter"]

    if "interp_gamma" in spec:
        interp_dir = ROOT / spec["interp_out"]
        if not (interp_dir / "adapter_model.safetensors").exists():
            _run_cli([
                "interpolate",
                "--config", spec["cfg"],
                "--adapter-dir", spec["adapter"],
                "--gamma", str(spec["interp_gamma"]),
                "--output-dir", spec["interp_out"],
            ])
        adapter_arg = spec["interp_out"]

    base_flags = [
        "--config", spec["cfg"],
        "--split", "test",
        "--allow-confirmatory-test",
        "--frozen-registry", REGISTRY_REL,
        "--frozen-config-hash", reg_hash,
        "--max-new-tokens", "512",
        "--batch-size", "8",
    ]
    if adapter_arg is not None:
        base_flags += ["--adapter-dir", adapter_arg, "--merge-adapter"]

    if args.task in ("finqa", "all"):
        fq_out = out_dir / "finqa_test_1147.json"
        if _is_completed(fq_out, 1147):
            print(f"[skip] {fq_out} already completed (1147/1147).", flush=True)
        else:
            _run_cli(["evaluate", "--manifest", FINQA_TEST, "--output", str(fq_out.relative_to(ROOT)), *base_flags])

    if args.task in ("gsm8k", "all"):
        gs_out = out_dir / "gsm8k_test_1319.json"
        if _is_completed(gs_out, 1319):
            print(f"[skip] {gs_out} already completed (1319/1319).", flush=True)
        else:
            _run_cli(["eval-gsm8k", "--manifest", GSM8K_TEST, "--output", str(gs_out.relative_to(ROOT)), *base_flags])


if __name__ == "__main__":
    main()
