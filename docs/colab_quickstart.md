# Colab GPU Quickstart Guide — FinReason-Lab Stage 0 (G0 Validation)

This guide runs **Stage 0 real GPU validation** for `Qwen/Qwen3-1.7B` within the pre-registered **10 CU** ceiling (`notebooks/01_sft_smoke_test.ipynb`).

## 1. Before Launching Colab (Budget & Approvals)
1. Confirm initiator approval for Stage 0 GPU budget (recommended cap: **10 CU** out of 200 CU monthly plan).
2. Record your starting Colab Compute Units balance in `reports/stage0/compute_ledger.csv` (`cu_before`).
3. Recommended runtime: **L4 (24 GB VRAM, BF16)** (~5 CU/h scenario estimate) or **T4 (16 GB VRAM, FP16)** if L4 is unavailable. Avoid idle GPU time after model download.

## 2. Running `notebooks/01_sft_smoke_test.ipynb`
1. Push or upload this repository to GitHub / Google Drive.
2. Open `notebooks/01_sft_smoke_test.ipynb` in Google Colab and attach GPU runtime.
3. Run cells sequentially:
   - **Cell 1–2 (Setup & Hardware Check):** Verifies `nvidia-smi`, installs `finreason-lab` in editable mode, and checks `manifest_meta.json` SHA256 hashes.
   - **Cell 3 (E00 Baseline Dev Eval):** Evaluates frozen `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, `enable_thinking=False`, greedy, `max_new_tokens=512`) on `data/manifests/stage0/finqa_stage0_dev_50.jsonl`, saving `reports/stage0/baseline_dev.json`.
   - **Cell 4 (Stage 0 Smoke LoRA SFT on 100 D2 samples):** Trains `r=16, alpha=32`, `lr=5e-5`, 1 epoch, `seed=42`, saving adapter + `training_log.jsonl` + `run_metadata.json` under `experiments/stage0_smoke_d2_seed42/` and verifying base weight freeze + reload logit consistency.
   - **Cell 5 (Trained Dev Eval + HF vs vLLM Profiling):** Evaluates the trained adapter on the same 50 dev examples with HF batched generation, optionally tests `vllm` offline LoRA inference on the same 50 dev items (falling back cleanly to HF if incompatible), and records throughput/VRAM into `reports/stage0/compute_profile.json`.
   - **Cell 6 (Export Artifacts):** Bundles `reports/stage0/*` and `experiments/stage0_smoke_d2_seed42/` (excluding redundant base weights) for commit back to the repo.
4. Record your ending Colab Compute Units balance (`cu_after`) and update `reports/stage0/compute_ledger.csv`.

## 3. Returning Artifacts to Pass Gate G0
Copy back from Colab/Drive:
- `reports/stage0/baseline_dev.json`
- `reports/stage0/compute_profile.json`
- `reports/stage0/compute_ledger.csv`
- `experiments/stage0_smoke_d2_seed42/run_metadata.json`
- `experiments/stage0_smoke_d2_seed42/training_log.jsonl`
- `experiments/stage0_smoke_d2_seed42/dev_eval_hf.json` (and `dev_eval_vllm.json` if supported)
- Adapter directory (`experiments/stage0_smoke_d2_seed42/adapter/` stored in Drive/HF or authorized location).

Do **not** proceed to Stage 1 (`E01/E02`) until Gate G0 is reviewed against these real GPU outputs.
