# FinReason-Lab V1.0 — Reproducibility & Integrity Report

---

## 1. Frozen Protocol & Upstream Revisions

- **Confirmatory Protocol Registry**: [`configs/v1_confirmatory_registry.json`](file:///d:/FinReason/configs/v1_confirmatory_registry.json)
- **Registry SHA-256 (verified pre-test & post-test)**: `a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`
- **Enforced Split Guard**: `enforce_split_guard()` in [`src/finreason_lab/evaluate.py`](file:///d:/FinReason/src/finreason_lab/evaluate.py) rejects any `test`/`confirmatory` evaluation unless both `--allow-confirmatory-test` and an exact `expected_config_hash` matching the locked registry/config are supplied. All 22 official test JSON files (`11 models × 2 benchmarks`) record exact matching `frozen_config_hash` and `expected_config_hash`.

| Component | Repository / HuggingFace ID | Pinned Revision Commit | License |
|---|---|---|---|
| **Base Model** | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 |
| **FinQA** | `https://github.com/czyssrs/FinQA` | `0f16e2867befa6840783e58be38c9efb9229d742` | MIT |
| **GSM8K** | `openai/gsm8k` (`main`) | `740312add88f781978c0658806c59bc2815b9866` | MIT |
| **FINESSE-Bench** | `https://github.com/LimexAILab/FINESSE-Bench` | `3ad5870a99a8598d2c8cae5746493adf9252da2a` | Code: Apache-2.0 / Data: CC BY-NC 4.0 |
| **MMLU** | `cais/mmlu` | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT |

---

## 2. Software & Hardware Environment

- **Local Analysis & CPU Test Suite**:
  - OS: Windows 11 (`x86_64`)
  - Python `3.12.0`
  - `torch 2.14.0+cpu`, `transformers 5.17.0`, `peft 0.22.0`, `accelerate 1.16.0`, `datasets 5.2.0`, `scipy 1.18.1`, `numpy 2.5.4`, `matplotlib 3.11.2`
- **GPU Training & Inference Hardware**:
  - Google Colab Tesla T4 (`16 GB` VRAM; Free Tier + Colab Pro T4)
  - Colab CUDA PyTorch: `2.14.1+cu130` (`FP16` LoRA `r=16, alpha=32, dropout=0.0`, target modules `q/k/v/o/gate/up/down_proj`; `micro_batch_size=1`, `grad_accum_steps=8`, `lr=5e-5` except `E03` `2.5e-5`, `max_seq_len=2048`, cosine schedule, `warmup_ratio=0.05`).

---

## 3. Data Isolation & Manifest Audit

Verified by [`scripts/prepare_v1_confirmatory_tests.py`](file:///d:/FinReason/scripts/prepare_v1_confirmatory_tests.py) in [`reports/final/data_isolation_audit.json`](file:///d:/FinReason/reports/final/data_isolation_audit.json):
- **Manifest Hashes**:
  - `finqa_stage1_train_1000_d1.jsonl`: `7c953afa849073881e5ef185d8f23244a454d443a4b6f677daa117113ecae8db`
  - `finqa_stage1_train_1000_d2.jsonl`: `b740e3b1d3487c5b59f3f73b03201a5c84d8a8c8b92518845815a38ac5fa51fb`
  - `finqa_dev_quick_200.jsonl`: `6d61219fcfd69073afe0d72bc8ca636a214cfce53835f99f289441046bcd66e8`
  - `gsm8k_dev_quick_150.jsonl`: `9137d04b8a725ae4c7a15e9a815047d01aacd21cd342ac0b568bc386ada3d39`
  - `finqa_test_1147.jsonl`: `37134cbe3a9acd284d36d9b078eeb433be898c23b20cf3f0660e704e71e4689e` (`1,147` items, `380` docs)
  - `gsm8k_test_1319.jsonl`: `793a14758e4aa956f795ed7170ca37fbb84f62be2caaad5407c93ee6b8fe31e` (`1,319` items)
- **Zero Overlap Verified**:
  - FinQA ID overlap across `raw_train / train_1000 / dev_200 / test_1147`: **`0`**.
  - FinQA document (`doc_id`) overlap across `train_1000 (820 docs) / dev_200 (151 docs) / test_1147 (380 docs)`: **`0`**.
  - GSM8K ID and normalized question overlap across `raw_train / dev_150 / replay_500 / test_1319`: **`0`**.

---

## 4. Complete Adapter Weights & SHA-256 Registry

All 11 trained LoRA adapters have `adapter_model.safetensors` verified locally on disk against `run_metadata.json` (`11/11 MATCH`). `E05_g075_s42` was deterministically derived on-VM from `E02_s42` (`6094534f...`) via `interpolate --gamma 0.75` and verified by `evaluate.py`'s recorded `adapter_hash`.

| Model | Seed | Steps (Skip) | Base Frozen / Reload Diff | `\|\|\Delta W\|\|_F` | `adapter_model.safetensors` SHA-256 | Local Verified |
|---|---:|---:|---|---:|---|---|
| `E01` | 42 | 249 / 1 | `True` / `0.0` | `2.4659` | `1947c739b472dc77c7de3f76a596016b442396118e7c92bcfa320978f47a77e7` | `MATCH` |
| `E02_s42` | 42 | 250 / 0 | `True` / `0.0` | `3.9004` | `6094534f2a5c887150d6bf82a1ef326f94bdb399c4320b1f0d942268e01f7b78` | `MATCH` |
| `E02_s43` | 43 | 250 / 0 | `True` / `0.0` | `3.9472` | `588c788ac44ed39ce9d1eaaad9e8c0a7bcbb347035ba27d58a01a433c48e24e3` | `MATCH` |
| `E02_s44` | 44 | 250 / 0 | `True` / `0.0` | `3.8977` | `df35e53eb9869b492166ff2fea2c58f146de119454fd21d3bcd6b0f3e1d10497` | `MATCH` |
| `E03` | 42 | 250 / 0 | `True` / `0.0` | `2.7372` | `16cb250c6da18ff888e29be576e531a2901bb26341e24ad1312be93192d6919e` | `MATCH` |
| `E04_s42` | 42 | 250 / 0 | `True` / `0.0` | `3.0767` | `927f58be4f6bef0fc706c6fabea4d9d0709ffc7cfba4f11026d4e2e372795bd9` | `MATCH` |
| `E04_s43` | 43 | 249 / 1 | `True` / `0.0` | `3.0610` | `d461229ab0e79185b8bfdf65547a7d39842ba7684021b5473671e5afeff798fa` | `MATCH` |
| `E04_s44` | 44 | 249 / 1 | `True` / `0.0` | `3.0933` | `63e99e5e2edcf0efe481f261b01eebea3e5eb920a3f3b0d0788ff6f9bd79d27f` | `MATCH` |
| `E04b` | 42 | 250 / 0 | `True` / `0.0` | `3.5040` | `80449b9fe59655e0b7e5f256756573aa7b28bc87cb04207a814821bd29727378` | `MATCH` |
| `E04m` | 42 | 250 / 0 | `True` / `0.0` | `3.3472` | `14f455561928feb3cdf40d22d3cb3b852ef5be35401b5c31a60ff7fc48475db1` | `MATCH` |
| `E04s` | 42 | 250 / 0 | `True` / `0.0` | `3.7533` | `93635697b8f8554cbdef4588a2ba011da7472c7c3b4ec4bf8376d90f9210e735` | `MATCH` |
| `E05_g075_s42` | 42 | — (interp) | Linear from `E02_s42` | `2.9253` | `5d8812ad810ba6a7a4260f05595176d54a50b1ebe301d541028091f3c6870cd3` | Recorded on-VM (`interp_meta` present) |

> **Weight Storage Note**: Binary `*.safetensors` weights are ignored via `.gitignore` to keep the Git repository lightweight (`~66 MB` per adapter; `12` adapters), while full JSON metadata, training logs, frozen configs, and SHA-256 verification hashes are tracked in Git. Any adapter above can be deterministically regenerated from the locked YAML config + manifest + seed.

---

## 5. Exact Reproduction Commands

```powershell
# 1. Verify unit tests offline (uses cached Qwen3 tokenizer; 31 tests covering CE/KL/masking/LoRA/NI stats)
$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest -v

# 2. Reproduce frozen protocol registry & confirmatory test manifests (0 GPU)
.\.venv\Scripts\python.exe scripts/freeze_v1_protocol.py
.\.venv\Scripts\python.exe scripts/prepare_v1_confirmatory_tests.py

# 3. Reproduce training on GPU (e.g., E02 and E04 paired seed=43)
finreason-lab train-sft --config configs/stage5_e02_d2_seed43.yaml
finreason-lab train-kd  --config configs/stage5_e04_kd_seed43.yaml

# 4. Reproduce confirmatory test evaluation (enforces frozen registry hash)
finreason-lab evaluate `
  --manifest data/manifests/v1_confirmatory/finqa_test_1147.jsonl `
  --output experiments/v1_confirmatory/E04_kd08_seed43/finqa_test_1147.json `
  --config configs/stage5_e04_kd_seed43.yaml `
  --split test --allow-confirmatory-test `
  --frozen-registry configs/v1_confirmatory_registry.json `
  --frozen-config-hash a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f `
  --adapter-dir experiments/stage5_e04_kd_d2_seed43/adapter --merge-adapter

# 5. Regenerate all V1.0 final JSON, CSVs, and 13 300-DPI figures dynamically (0 GPU)
.\.venv\Scripts\python.exe scripts/build_v1_final_artifacts.py
```
