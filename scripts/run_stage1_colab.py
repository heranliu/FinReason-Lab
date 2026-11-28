"""Non-interactive, subprocess-isolated Stage 1 Colab T4 runner (P1 merge, E00, E01, E02).

Runs each model-loading step in its own `finreason_lab.cli` subprocess to prevent 12.7 GB
Colab System RAM accumulation across consecutive training and evaluation jobs.
Splits work into sub-25-min phases (`session1a`, `session1b`, `session2a`, `session2b`,
`session2c`, `session3a`, `session3b`, `session3c`) so Colab proxy tokens stay fresh.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if Path("/content/FinReason-Lab").exists():
    os.chdir("/content/FinReason-Lab")
    _src = "/content/FinReason-Lab/src"
    if _src not in sys.path:
        sys.path.insert(0, _src)

import torch
import yaml

from finreason_lab.data import sha256_file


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


def _already_done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("status") == "completed" or "merge_benchmark.json" in str(path)
    except Exception:
        return False


def _eval_checkpoint_suite(
    run_dir: Path,
    cfg_path: str,
    ckpt_label: str,
    adapter_dir: Path,
    merge_flag: bool,
    run_thinking_and_retention: bool,
    force: bool = False,
) -> None:
    eval_dir = run_dir / "evals" / ckpt_label
    eval_dir.mkdir(parents=True, exist_ok=True)
    merge_args = ["--merge-adapter"] if merge_flag else []

    finqa_out = eval_dir / "finqa_dev_200.json"
    if force or not _already_done(finqa_out):
        _run_cli(
            [
                "evaluate",
                "--config", cfg_path,
                "--manifest", "data/manifests/stage1/finqa_dev_quick_200.jsonl",
                "--output", str(finqa_out),
                "--split", "dev",
                "--adapter-dir", str(adapter_dir),
                "--max-new-tokens", "512",
                "--batch-size", "8",
                *merge_args,
            ]
        )

    gsm_out = eval_dir / "gsm8k_dev_150.json"
    if force or not _already_done(gsm_out):
        _run_cli(
            [
                "eval-gsm8k",
                "--config", cfg_path,
                "--manifest", "data/manifests/stage1/gsm8k_dev_quick_150.jsonl",
                "--output", str(gsm_out),
                "--split", "dev",
                "--adapter-dir", str(adapter_dir),
                "--max-new-tokens", "512",
                "--batch-size", "8",
                *merge_args,
            ]
        )

    if run_thinking_and_retention:
        finqa_th = eval_dir / "finqa_dev_50_thinking.json"
        if force or not _already_done(finqa_th):
            _run_cli(
                [
                    "evaluate",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/finqa_stage0_dev_50.jsonl",
                    "--output", str(finqa_th),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--enable-thinking",
                    "--max-new-tokens", "1024",
                    "--batch-size", "4",
                    *merge_args,
                ]
            )
        gsm_th = eval_dir / "gsm8k_dev_30_thinking.json"
        if force or not _already_done(gsm_th):
            _run_cli(
                [
                    "eval-gsm8k",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/gsm8k_stage0_dev_30.jsonl",
                    "--output", str(gsm_th),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--enable-thinking",
                    "--max-new-tokens", "1024",
                    "--batch-size", "4",
                    *merge_args,
                ]
            )
        fin_ret = eval_dir / "finesse_dev_30.json"
        if force or not _already_done(fin_ret):
            _run_cli(
                [
                    "eval-finesse",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/finesse_clean_dev_30.jsonl",
                    "--output", str(fin_ret),
                    "--split", "dev",
                    "--adapter-dir", str(adapter_dir),
                    "--max-new-tokens", "128",
                    "--batch-size", "8",
                    *merge_args,
                ]
            )
        mmlu_ret = eval_dir / "mmlu_val_50.json"
        if force or not _already_done(mmlu_ret):
            _run_cli(
                [
                    "eval-mmlu",
                    "--config", cfg_path,
                    "--manifest", "data/manifests/stage0/mmlu_nonfin_val_50.jsonl",
                    "--fewshot-dev-path", "data/manifests/stage0/mmlu_nonfin_fewshot_dev.json",
                    "--output", str(mmlu_ret),
                    "--split", "validation",
                    "--adapter-dir", str(adapter_dir),
                    *merge_args,
                ]
            )


def _should_use_merge(cfg_path: str) -> bool:
    bench = Path("reports/stage1/p1_merge_benchmark/merge_benchmark.json")
    if bench.exists():
        b = json.loads(bench.read_text(encoding="utf-8"))
        ok_agree = (
            b.get("mean_logit_diff", 99.0) < 0.05
            and b.get("strict_verdict_agreement_rate", 0.0) >= 0.98
            and b.get("semantic_verdict_agreement_rate", 0.0) >= 0.98
        )
        faster = b.get("speedup_ratio", 0.0) >= 1.10
        print(
            f"[P1 Merge Decision] speedup={b.get('speedup_ratio'):.3f}x, "
            f"mean_logit_diff={b.get('mean_logit_diff'):.5f}, "
            f"strict_agree={b.get('strict_verdict_agreement_rate'):.3f} -> merge={ok_agree and faster}",
            flush=True,
        )
        return ok_agree and faster
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    return bool(cfg.get("evaluation", {}).get("merge_adapter_for_hf_eval", True))


def run_session1a(force: bool = False) -> None:
    print("\n=== STAGE 1 SESSION 1A: P1 merge_and_unload() + E00 FinQA-200 Zero-shot + GSM8K-150 ===", flush=True)
    p1_dir = Path("reports/stage1/p1_merge_benchmark")
    if force or not (p1_dir / "merge_benchmark.json").exists():
        _run_cli(
            [
                "benchmark-merge",
                "--config", "configs/stage0.yaml",
                "--manifest", "data/manifests/stage0/finqa_stage0_dev_50.jsonl",
                "--adapter-dir", "experiments/stage0_smoke_d2_seed42/adapter",
                "--output-dir", str(p1_dir),
                "--split", "dev",
                "--batch-size", "8",
                "--max-new-tokens", "512",
            ]
        )

    e00_dir = Path("reports/stage1/e00")
    e00_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            e00_dir / "finqa_dev_200_zeroshot.json",
            [
                "evaluate",
                "--config", "configs/stage1_e01_d1.yaml",
                "--manifest", "data/manifests/stage1/finqa_dev_quick_200.jsonl",
                "--output", str(e00_dir / "finqa_dev_200_zeroshot.json"),
                "--split", "dev",
                "--max-new-tokens", "512",
                "--batch-size", "8",
            ],
        ),
        (
            e00_dir / "gsm8k_dev_150.json",
            [
                "eval-gsm8k",
                "--config", "configs/stage1_e01_d1.yaml",
                "--manifest", "data/manifests/stage1/gsm8k_dev_quick_150.jsonl",
                "--output", str(e00_dir / "gsm8k_dev_150.json"),
                "--split", "dev",
                "--max-new-tokens", "512",
                "--batch-size", "8",
            ],
        ),
    ]
    for out_p, cmd in jobs:
        if force or not _already_done(out_p):
            _run_cli(cmd)


def run_session1b(force: bool = False) -> None:
    print("\n=== STAGE 1 SESSION 1B: E00 FinQA-200 3-shot + Thinking (FinQA-50 & GSM8K-30) ===", flush=True)
    e00_dir = Path("reports/stage1/e00")
    e00_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            e00_dir / "finqa_dev_200_3shot.json",
            [
                "evaluate",
                "--config", "configs/stage1_e01_d1.yaml",
                "--manifest", "data/manifests/stage1/finqa_dev_quick_200.jsonl",
                "--output", str(e00_dir / "finqa_dev_200_3shot.json"),
                "--fewshot-path", "data/manifests/stage0/finqa_e00_fewshot_3.json",
                "--split", "dev",
                "--max-new-tokens", "512",
                "--batch-size", "4",
            ],
        ),
        (
            e00_dir / "finqa_dev_50_thinking.json",
            [
                "evaluate",
                "--config", "configs/stage1_e01_d1.yaml",
                "--manifest", "data/manifests/stage0/finqa_stage0_dev_50.jsonl",
                "--output", str(e00_dir / "finqa_dev_50_thinking.json"),
                "--split", "dev",
                "--enable-thinking",
                "--max-new-tokens", "1024",
                "--batch-size", "4",
            ],
        ),
        (
            e00_dir / "gsm8k_dev_30_thinking.json",
            [
                "eval-gsm8k",
                "--config", "configs/stage1_e01_d1.yaml",
                "--manifest", "data/manifests/stage0/gsm8k_stage0_dev_30.jsonl",
                "--output", str(e00_dir / "gsm8k_dev_30_thinking.json"),
                "--split", "dev",
                "--enable-thinking",
                "--max-new-tokens", "1024",
                "--batch-size", "4",
            ],
        ),
    ]
    for out_p, cmd in jobs:
        if force or not _already_done(out_p):
            _run_cli(cmd)


def _train_if_needed(cfg_path: str, manifest_path: str, out_dir: Path, run_name: str, force: bool) -> list[dict]:
    meta_file = out_dir / "run_metadata.json"
    if force or not meta_file.exists():
        train_args = [
            "train-sft",
            "--config", cfg_path,
            "--manifest", manifest_path,
            "--output-dir", str(out_dir),
            "--run-name", run_name,
        ]
        if not force and not meta_file.exists() and out_dir.exists():
            ckpts = sorted(out_dir.glob("checkpoint_step_*"), key=lambda p: int(p.name.rsplit("_", 1)[-1]))
            if ckpts and (ckpts[-1] / "trainer_state.pt").exists():
                train_args.extend(["--resume-from", str(ckpts[-1])])
        _run_cli(train_args)

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    return sorted(meta["intermediate_checkpoints"], key=lambda c: int(c["step"]))


def _eval_ckpt_slice(
    cfg_path: str,
    out_dir: Path,
    ckpt_indices: list[int],
    run_thinking_last: bool,
    force: bool,
) -> None:
    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    ckpts = sorted(meta["intermediate_checkpoints"], key=lambda c: int(c["step"]))
    merge_flag = _should_use_merge(cfg_path)
    last_idx = len(ckpts) - 1
    for idx in ckpt_indices:
        c = ckpts[idx]
        step = int(c["step"])
        ep = float(c.get("milestone", c.get("epoch", 0.0)))
        label = f"ep{ep:.1f}_step{step}".replace(".", "p")
        _eval_checkpoint_suite(
            out_dir,
            cfg_path,
            label,
            Path(c["path"]),
            merge_flag,
            run_thinking_and_retention=(run_thinking_last and idx == last_idx),
            force=force,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Colab GPU Runner")
    parser.add_argument(
        "--phase",
        choices=[
            "session1a",
            "session1b",
            "session2a",
            "session2b",
            "session2c",
            "session2_rest",
            "session3a",
            "session3b",
            "session3c",
            "session3_rest",
            "all",
        ],
        required=True,
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected on Colab runtime.")
    print(f"[GPU] {torch.cuda.get_device_name(0)} | cap={torch.cuda.get_device_capability(0)}", flush=True)

    for meta_file in ("data/manifests/stage0/manifest_meta.json", "data/manifests/stage1/stage1_manifest_meta.json"):
        meta = json.loads(Path(meta_file).read_text(encoding="utf-8"))
        for name, info in meta["manifests"].items():
            actual = sha256_file(Path(info["path"].replace("\\", "/")))
            assert actual == info["sha256"], f"SHA256 mismatch on {name}"
    print("[OK] All Stage 0 & Stage 1 manifest SHA256 hashes verified.", flush=True)

    e01_dir = Path("experiments/stage1_e01_d1_seed42")
    e02_dir = Path("experiments/stage1_e02_d2_seed42")

    if args.phase in ("session1a", "all"):
        run_session1a(force=args.force)
    if args.phase in ("session1b", "all"):
        run_session1b(force=args.force)

    if args.phase in ("session2a", "all"):
        print("\n=== STAGE 1 SESSION 2A: E01 D1 Train (2 epochs) + Eval ep0.5 ===", flush=True)
        _train_if_needed(
            "configs/stage1_e01_d1.yaml",
            "data/manifests/stage1/finqa_stage1_train_1000_d1.jsonl",
            e01_dir,
            "stage1_e01_d1_seed42",
            args.force,
        )
        _eval_ckpt_slice("configs/stage1_e01_d1.yaml", e01_dir, [0], False, args.force)
    if args.phase in ("session2b", "all"):
        print("\n=== STAGE 1 SESSION 2B: E01 D1 Eval ep1.0 + ep1.5 ===", flush=True)
        _eval_ckpt_slice("configs/stage1_e01_d1.yaml", e01_dir, [1, 2], False, args.force)
    if args.phase in ("session2c", "all"):
        print("\n=== STAGE 1 SESSION 2C: E01 D1 Eval ep2.0 + Thinking + Retention ===", flush=True)
        _eval_ckpt_slice("configs/stage1_e01_d1.yaml", e01_dir, [3], True, args.force)
    if args.phase == "session2_rest":
        print("\n=== STAGE 1 SESSION 2_REST: E01 D1 Eval ep1.0, ep1.5, ep2.0 + Thinking + Retention ===", flush=True)
        _eval_ckpt_slice("configs/stage1_e01_d1.yaml", e01_dir, [1, 2, 3], True, args.force)

    if args.phase in ("session3a", "all"):
        print("\n=== STAGE 1 SESSION 3A: E02 D2 Train (2 epochs) + Eval ep0.5 ===", flush=True)
        _train_if_needed(
            "configs/stage1_e02_d2.yaml",
            "data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl",
            e02_dir,
            "stage1_e02_d2_seed42",
            args.force,
        )
        _eval_ckpt_slice("configs/stage1_e02_d2.yaml", e02_dir, [0], False, args.force)
    if args.phase in ("session3b", "all"):
        print("\n=== STAGE 1 SESSION 3B: E02 D2 Eval ep1.0 + ep1.5 ===", flush=True)
        _eval_ckpt_slice("configs/stage1_e02_d2.yaml", e02_dir, [1, 2], False, args.force)
    if args.phase in ("session3c", "all"):
        print("\n=== STAGE 1 SESSION 3C: E02 D2 Eval ep2.0 + Thinking + Retention ===", flush=True)
        _eval_ckpt_slice("configs/stage1_e02_d2.yaml", e02_dir, [3], True, args.force)
    if args.phase == "session3_rest":
        print("\n=== STAGE 1 SESSION 3_REST: E02 D2 Eval ep1.0, ep1.5, ep2.0 + Thinking + Retention ===", flush=True)
        _eval_ckpt_slice("configs/stage1_e02_d2.yaml", e02_dir, [1, 2, 3], True, args.force)


if __name__ == "__main__":
    main()
