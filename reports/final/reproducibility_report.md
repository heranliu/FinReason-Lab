# FinReason-Lab V1.0 — Reproducibility & Integrity Report

---

## 1. Frozen Protocol & Split-Guard Scope

- **Confirmatory Protocol Registry**: [`configs/v1_confirmatory_registry.json`](../../configs/v1_confirmatory_registry.json)
- **Registry SHA-256 (verified pre-test & post-test)**: `a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`
- **Actual Protection Scope of `enforce_split_guard()` (`src/finreason_lab/evaluate.py`)**:
  - **What it enforces**: Any CLI/function evaluation whose `--split` contains `test`, `confirmatory`, or `holdout` raises `PermissionError` unless both `--allow-confirmatory-test` and a `--frozen-config-hash` matching the `--frozen-registry` (or `--config`) file SHA-256 are supplied. Every evaluation JSON also logs `frozen_config_hash`, `expected_config_hash`, `adapter_hash`, `source_tree_sha256`, `model_revision`, and `generation_config`.
  - **What it does NOT enforce (honest boundary)**: It is an engineering guardrail against accidental test reads and configuration drift, **not** cryptographic tamper-proofing against intentional local modification. In particular, `evaluate.py` trusts the caller-supplied `--split` string and local JSON/YAML files on disk without enforcing manifest SHA-256 or per-item ID integrity inside `evaluate.py` itself; end-to-end sample ID uniqueness, canonical manifest set equality, and adapter binary SHA-256 verification are enforced offline across all artifacts by [`scripts/build_v1_final_artifacts.py`](../../scripts/build_v1_final_artifacts.py).

| Component | Repository / HuggingFace ID | Pinned Revision Commit | License |
|---|---|---|---|
| **Base Model** | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 |
| **FinQA** | `https://github.com/czyssrs/FinQA` | `0f16e2867befa6840783e58be38c9efb9229d742` | MIT |
| **GSM8K** | `openai/gsm8k` (`main`) | `740312add88f781978c0658806c59bc2815b9866` | MIT |
| **FINESSE-Bench** | `https://github.com/LimexAILab/FINESSE-Bench` | `3ad5870a99a8598d2c8cae5746493adf9252da2a` | Code: Apache-2.0 / Data: CC BY-NC 4.0 |
| **MMLU** | `cais/mmlu` | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT |

---

## 2. Software & Hardware Environment

- **Local CPU Audit, Stats & Plotting Environment**: Windows 11 (`x86_64`), Python `3.12.0`, `torch 2.14.0+cpu`, `transformers 5.17.0`, `peft 0.22.0`, `accelerate 1.16.0`, `datasets 5.2.0`, `scipy 1.18.1`, `numpy 2.5.4`, `matplotlib 3.11.2`.
- **GPU Training & Inference Environment**: Google Colab Tesla T4 (`16 GB` VRAM; Free Tier + Colab Pro T4), Colab CUDA `torch 2.14.1+cu130`, `FP16` LoRA (`r=16, alpha=32, dropout=0.0`, target modules `q/k/v/o/gate/up/down_proj`, `micro_batch_size=1`, `grad_accum_steps=8`, `lr=5e-5` except `E03` `2.5e-5`, `max_seq_len=2048`, cosine schedule, `warmup_ratio=0.05`).

---

## 3. Data Isolation, Overlap Disclosure & Sample ID Verification

Audited by [`scripts/prepare_v1_confirmatory_tests.py`](../../scripts/prepare_v1_confirmatory_tests.py) in [`data_isolation_audit.json`](data_isolation_audit.json) and verified per-row by [`scripts/build_v1_final_artifacts.py`](../../scripts/build_v1_final_artifacts.py):

- **Manifest SHA-256**:
  - `finqa_stage1_train_1000_d1.jsonl`: `7c953afa849073881e5ef185d8f23244a454d443a4b6f677daa117113ecae8db` (`10,583` sup tokens/ep)
  - `finqa_stage1_train_1000_d2.jsonl`: `b740e3b1d3487c5b59f3f73b03201a5c84d8a8c8b92518845815a38ac5fa51fb` (`72,123` sup tokens/ep)
  - `finqa_dev_quick_200.jsonl`: `6d61219fcfd69073afe0d72bc8ca636a214cfce53835f99f289441046bcd66e8` (`151` docs)
  - `gsm8k_dev_quick_150.jsonl`: `9137d04b8a725ae4c7a15e9a815047d01aacd21cd342ac0b568bc386ada3d39`
  - `finqa_test_1147.jsonl`: `37134cbe3a9acd284d36d9b078eeb433be898c23b20cf3f0660e704e71e4689e` (`1,147` items, `380` docs)
  - `gsm8k_test_1319.jsonl`: `793a14758e4aa956f795ed7170ca37fbb84f62be2caaad5407c93ee6b8fe31e` (`1,319` items)
- **Honest Leakage & Overlap Disclosure (not blanket "zero leakage")**:
  - **Item ID & Document Isolation**: **`0`** overlapping sample IDs across all FinQA (`train_1000`, `dev_200`, `test_1147`) and GSM8K (`dev_150`, `replay_500`, `test_1319`) splits; **`0`** overlapping `doc_id` source documents across FinQA `train_1000` (`820` docs), `dev_200` (`151` docs), and `test_1147` (`380` docs).
  - **Normalized Question-Text Overlap**: FinQA shares **`1`** normalized template question between `train_1000` and `test_1147` (`"what percentage of the estimated purchase price is goodwill?"`), **`1`** between `dev_200` and `test_1147` (`"what is the percent change in annual long-term debt maturities from 2018 to 2019?"`), and **`7`** between full raw FinQA `train` (`6,251` rows) and `test_1147` — all recurring financial phrasing templates across distinct companies/documents. GSM8K has **`0`** normalized question overlaps against `test_1319`.
  - **Unknown Pretraining Contamination**: Because both FinQA (2021) and GSM8K (2021) predate `Qwen/Qwen3-1.7B`, upstream base-model pretraining/post-training exposure cannot be excluded.
- **Confirmatory & Dev Sample ID Integrity (`id_integrity_audit.all_checks_passed = true`)**: All `11` confirmatory models × `2` test splits and all `11` Dev runs contain strictly unique IDs matching canonical manifest ID sets 1-to-1 (`1,147` FinQA IDs / `380` docs; `1,319` GSM8K IDs; `200` / `150` Dev IDs).

---

## 4. Actual Adapter Weights, Persistent Storage, Loading & SHA-256 Registry

All `11` trained final adapters (`69,782,384` bytes = `66.55 MB` each) are archived locally in `experiments/<run>/adapter/adapter_model.safetensors` alongside their intermediate checkpoints (`39` total `.safetensors` files under `experiments/`). Because `*.safetensors` binaries are ignored by `.gitignore` to keep the Git repository lightweight, persistent archival relies on local storage plus planned attachment as an archive asset to the `v1.0.0` GitHub Release (upon manual approval). `E05_g075_s42` (`5d8812ad...`) is deterministically derived on demand from `E02_s42` via `finreason-lab interpolate --gamma 0.75`.

| Model | Seed | Steps (Skip) | `\|\|\Delta W\|\|_F` | Archived Local Weight Path | Verified `adapter_model.safetensors` SHA-256 | Local Check |
|---|---:|---:|---:|---|---|---|
| `E01` | 42 | 249 / 1 | `2.4659` | `experiments/stage1_e01_d1_seed42/adapter/adapter_model.safetensors` | `1947c739b472dc77c7de3f76a596016b442396118e7c92bcfa320978f47a77e7` | `MATCH` |
| `E02_s42` | 42 | 250 / 0 | `3.9004` | `experiments/stage1_e02_d2_seed42/adapter/adapter_model.safetensors` | `6094534f2a5c887150d6bf82a1ef326f94bdb399c4320b1f0d942268e01f7b78` | `MATCH` |
| `E02_s43` | 43 | 250 / 0 | `3.9472` | `experiments/stage5_e02_d2_seed43/adapter/adapter_model.safetensors` | `588c788ac44ed39ce9d1eaaad9e8c0a7bcbb347035ba27d58a01a433c48e24e3` | `MATCH` |
| `E02_s44` | 44 | 250 / 0 | `3.8977` | `experiments/stage5_e02_d2_seed44/adapter/adapter_model.safetensors` | `df35e53eb9869b492166ff2fea2c58f146de119454fd21d3bcd6b0f3e1d10497` | `MATCH` |
| `E03` | 42 | 250 / 0 | `2.7372` | `experiments/stage2_e03_d2_lowlr_seed42/adapter/adapter_model.safetensors` | `16cb250c6da18ff888e29be576e531a2901bb26341e24ad1312be93192d6919e` | `MATCH` |
| `E04_s42` | 42 | 250 / 0 | `3.0767` | `experiments/stage3_e04_kd_d2_seed42/adapter/adapter_model.safetensors` | `927f58be4f6bef0fc706c6fabea4d9d0709ffc7cfba4f11026d4e2e372795bd9` | `MATCH` |
| `E04_s43` | 43 | 249 / 1 | `3.0610` | `experiments/stage5_e04_kd_d2_seed43/adapter/adapter_model.safetensors` | `d461229ab0e79185b8bfdf65547a7d39842ba7684021b5473671e5afeff798fa` | `MATCH` |
| `E04_s44` | 44 | 249 / 1 | `3.0933` | `experiments/stage5_e04_kd_d2_seed44/adapter/adapter_model.safetensors` | `63e99e5e2edcf0efe481f261b01eebea3e5eb920a3f3b0d0788ff6f9bd79d27f` | `MATCH` |
| `E04b` | 42 | 250 / 0 | `3.5040` | `experiments/stage4_e04b_kd05_d2_seed42/adapter/adapter_model.safetensors` | `80449b9fe59655e0b7e5f256756573aa7b28bc87cb04207a814821bd29727378` | `MATCH` |
| `E04m` | 42 | 250 / 0 | `3.3472` | `experiments/stage4c2_e04m_d2_seed42/adapter/adapter_model.safetensors` | `14f455561928feb3cdf40d22d3cb3b852ef5be35401b5c31a60ff7fc48475db1` | `MATCH` |
| `E04s` | 42 | 250 / 0 | `3.7533` | `experiments/stage4c2_e04s_d2_seed42/adapter/adapter_model.safetensors` | `93635697b8f8554cbdef4588a2ba011da7472c7c3b4ec4bf8376d90f9210e735` | `MATCH` |
| `E05_g075_s42` | 42 | — (interp) | `2.9253` | Derive on demand via `interpolate --gamma 0.75` from `E02_s42` | `5d8812ad810ba6a7a4260f05595176d54a50b1ebe301d541028091f3c6870cd3` | Verified on-VM |

### Loading & Verifying an Archived Adapter (Python)

```python
import hashlib, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter_path = "experiments/stage3_e04_kd_d2_seed42/adapter"
sha = hashlib.sha256(open(f"{adapter_path}/adapter_model.safetensors", "rb").read()).hexdigest()
assert sha == "927f58be4f6bef0fc706c6fabea4d9d0709ffc7cfba4f11026d4e2e372795bd9"

rev = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision=rev)
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", revision=rev, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
```

> **Bitwise Retraining Scope**: Re-running `train-sft` / `train-kd` from a fresh environment reproduces the exact data order, LoRA initialization rule, hyperparameters, and expected statistical trends, **not necessarily bit-for-bit identical `.safetensors` binary SHA-256 hashes** across different PyTorch/CUDA/cuBLAS/GPU hardware builds due to FP16 non-associativity and GradScaler dynamics. The SHA-256 hashes above authenticate the exact archived V1.0 weights evaluated in this repository.

---

## 5. Fresh-Environment End-to-End Reproduction Guide

```bash
# 1. Clone and install in a clean Python >= 3.10 environment
git clone https://github.com/wwc76934-cyber/FinReason-Lab.git
cd FinReason-Lab
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev]"

# 2. Verify CPU unit suite (add HF_HUB_OFFLINE=1 if Qwen3 tokenizer is already cached)
pytest -v

# 3. Download & build pinned Stage 0/1 Dev manifests and V1.0 Confirmatory Test manifests
finreason-lab prepare --config configs/stage0.yaml
finreason-lab prepare-retention --config configs/stage0.yaml
python scripts/freeze_v1_protocol.py
python scripts/prepare_v1_confirmatory_tests.py

# 4. Run GPU training (T4 16GB FP16 LoRA; exact required --manifest and --output-dir args)
finreason-lab train-sft \
  --config configs/stage5_e02_d2_seed43.yaml \
  --manifest data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl \
  --output-dir experiments/stage5_e02_d2_seed43

finreason-lab train-kd \
  --config configs/stage5_e04_kd_seed43.yaml \
  --manifest data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl \
  --output-dir experiments/stage5_e04_kd_d2_seed43

# 5. Derive E05 interpolated LoRA adapter (gamma=0.75 on DeltaW)
finreason-lab interpolate \
  --config configs/stage1_e02_d2.yaml \
  --adapter-dir experiments/stage1_e02_d2_seed42/adapter \
  --gamma 0.75 \
  --output-dir experiments/stage2_e05_interp_e02_ep2/gamma_0p75/adapter

# 6. Run confirmatory test evaluation (enforces split guard + registry hash)
finreason-lab evaluate \
  --manifest data/manifests/v1_confirmatory/finqa_test_1147.jsonl \
  --output experiments/v1_confirmatory/E04_kd08_seed43/finqa_test_1147.json \
  --config configs/stage5_e04_kd_seed43.yaml \
  --split test --allow-confirmatory-test \
  --frozen-registry configs/v1_confirmatory_registry.json \
  --frozen-config-hash a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f \
  --adapter-dir experiments/stage5_e04_kd_d2_seed43/adapter --merge-adapter

finreason-lab eval-gsm8k \
  --manifest data/manifests/v1_confirmatory/gsm8k_test_1319.jsonl \
  --output experiments/v1_confirmatory/E04_kd08_seed43/gsm8k_test_1319.json \
  --config configs/stage5_e04_kd_seed43.yaml \
  --split test --allow-confirmatory-test \
  --frozen-registry configs/v1_confirmatory_registry.json \
  --frozen-config-hash a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f \
  --adapter-dir experiments/stage5_e04_kd_d2_seed43/adapter --merge-adapter

# 7. Regenerate all V1.0 final JSON/CSV summaries and 13 300-DPI figures (0 GPU)
python scripts/build_v1_final_artifacts.py
```

---

## 6. Post-Revision CPU Verification Record

Executed locally after all code, ledger, and documentation revisions:
- `python scripts/build_v1_final_artifacts.py`: Exit `0`, `id_integrity_audit.all_checks_passed = True`, `colab_pro_reconciled_sum_cu = 19.73`, `colab_pro_residual_cu = 0.0` (explaining `19.68` direct row sum + `0.05` delayed settlement on `eval_e00_bc43be`).
- Relative-link & numerical consistency audit: `0` `file:///` links, `0` broken relative links across `README.md`, `docs/future_work_v2.md`, and `reports/final/*.md`; all headline metrics consistent across Markdown, CSV, and JSON artifacts.
- `$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest -v`: **`31 passed in 36.67s`** (`0` failed, `0` skipped).
