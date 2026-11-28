# FinReason-Lab Stage 1 Report (P1 Validation, E00 Full Baseline, E01 D1 Training & `ep0.5` Dev Analysis)

> **Honest Hardware & Quota Status (AGENTS.md §4):**
> Stage 1 P1 validation, complete `E00` baselines (`FinQA-200` 0-shot & 3-shot, `GSM8K-150`, `Thinking` `FinQA-50` & `GSM8K-30`), and **full 2-epoch `E01` (D1 Answer-only) training** + all 5 saved LoRA checkpoints + `E01 ep0.5` dev evaluations ran on real **Free Colab Tesla T4 GPU** (~`2.2+` cumulative GPU hours today). Subsequent Colab T4 allocation requests (`session2_rest`) returned `HTTP 503 Service Unavailable` across 8 retries (next free T4 refill timestamp: `2026-11-29T09:13:44Z`). Therefore:
> - **Completed on T4 GPU & saved locally:** P1 `merge_and_unload()`, all `E00` evaluations, full `E01` 2-epoch SFT (5 adapters under [experiments/stage1_e01_d1_seed42/](file:///d:/FinReason/experiments/stage1_e01_d1_seed42/)), and `E01 ep0.5` dev evals (`200 + 150`).
> - **`GPU execution pending free Colab T4 refill`:** `E01` evaluations for already-trained `ep1.0`, `ep1.5`, `ep2.0` + Thinking/Retention (`session2_rest`), and `E02` (D2 Program-derived Reasoning) 2-epoch SFT + checkpoint evaluations (`session3a`, `session3_rest`).

---

## 1. P1 Verification: `merge_and_unload()` & GPU-Hour Cost Model

Measured on `Qwen/Qwen3-1.7B` (FP16, Tesla T4) with Stage 0 LoRA adapter ([merge_benchmark.json](file:///d:/FinReason/reports/stage1/p1_merge_benchmark/merge_benchmark.json)) on `finqa_stage0_dev_50.jsonl`:

| Mode | Cold+Eval Gen Time (s) | Throughput (tok/s) | Peak VRAM (MB) | Strict Acc | Semantic Acc | Adapter SHA256 Unchanged |
|---|---:|---:|---:|---:|---:|---|
| Unmerged `PeftModel` | 222.46 | 31.42 | 4,230.1 | 0.14 | 0.24 | Baseline (`b10077bb...`) |
| Merged `merge_and_unload()` (isolated instance) | **133.25** | **54.28** | **4,163.6** | **0.14** | **0.24** | **True** (`b10077bb...`) |

- **Speedup**: **`1.727x`** tokens/sec (`-40.1%` generation wall time, `-66.5 MB` peak VRAM).
- **Numerical & Verdict Equivalence**: `strict_verdict_agreement_rate = 1.000`, `semantic_verdict_agreement_rate = 1.000`, `exact_text_match_rate = 0.900`, `mean_logit_diff = 0.01316`, `max_logit_diff = 0.38281` (expected FP16 summation discrepancy across 151k logits). Original training adapter files remained byte-for-byte untouched.
- **Decision**: Enabled `--merge-adapter` for Stage 1 HF evaluation; vLLM kept optional.
- **Cost Model Refactored** ([cost_model.py](file:///d:/FinReason/src/finreason_lab/cost_model.py), [budget_projection.json](file:///d:/FinReason/reports/stage0/budget_projection.json)): Removed hardcoded `190.0` CU wallet assumption; primary budget metric is `cumulative_gpu_hours` (`4.57` projected GPUh for full Stage 1, `16.40` GPUh for 1-seed confirmatory core).

---

## 2. E00 Complete Baseline Results (`Qwen/Qwen3-1.7B`, Zero-shot / 3-shot / Thinking)

Source metrics: [stage1_metrics.json](file:///d:/FinReason/reports/stage1/stage1_metrics.json) and [reports/stage1/e00/](file:///d:/FinReason/reports/stage1/e00/).

| Eval Condition | N | Strict Acc (`<answer>`) | Semantic Acc | Format Compliance | Truncation Rate | Ambiguous Rate | Gen Tok/s | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 FinQA-200 Zero-shot (non-thinking) | 200 | **0.5450** | **0.5550** | 0.8000 | 0.0150 | 0.0150 | 82.47 | 4,203.1 |
| E00 FinQA-200 3-shot (`finqa_e00_fewshot_3`) | 200 | 0.4250 | 0.4250 | **0.9800** | 0.0000 | 0.0000 | 43.16 | 4,133.2 |
| E00 GSM8K-150 Zero-shot (non-thinking) | 150 | 0.4867 | **0.8333** | 0.5467 | 0.0133 | 0.0000 | 92.44 | 3,949.9 |
| E00 FinQA-50 Thinking (`max_new_tokens=1024`) | 50 | 0.2600 | 0.2600 | 0.3600 | **0.6200** | 0.0200 | 65.86 | 3,970.9 |
| E00 FinQA-50 Non-thinking (Stage 0 rescore ref) | 50 | 0.5000 | 0.5400 | 0.7400 | 0.0200 | 0.0400 | 68.41 | — |
| E00 GSM8K-30 Thinking (`max_new_tokens=1024`) | 30 | **0.8667** | **0.8667** | **0.8667** | 0.1333 | 0.0000 | 49.53 | 3,843.7 |

### Key E00 Diagnostic Findings
1. **Strict vs. Semantic & Format Compliance (`GSM8K-150`):** E00 `GSM8K-150` has `34.67%` (`52/150`) `correct_answer_wrong_format` outputs (`\boxed{...}` without `<answer>` tags). Semantic Accuracy is `83.33%` vs. `48.67%` Strict Accuracy (`82` `<answer>`, `65` `\boxed{}`, only `3` parse failures).
2. **3-shot Format Gain vs. Reasoning Regression (`FinQA-200`):** Adding 3 D2-formatted FinQA exemplars pushed `<answer>` format compliance from `80.0%` to **`98.0%`** and eliminated truncation (`0.0%`), **but dropped accuracy `-12.0 pp` (`0.545 -> 0.425`)**. Error breakdown reveals `wrong_numeric_or_bool_value` doubled from `52` (`26.0%`) to `111` (`55.5%`): prompting with concise DSL `Step 0: op(...)` exemplars induced premature symbolic mimicry rather than reliable intermediate arithmetic.
3. **Thinking Mode Divergence (`FinQA-50` vs. `GSM8K-30`):** Under fixed `enable_thinking=True, max_new_tokens=1024`:
   - On `FinQA-50`, accuracy fell `0.500 -> 0.260` (Strict) / `0.540 -> 0.260` (Semantic) because **`62.0%` (`31/50`) truncated before finishing `<think>`**, while only `5/50` (`10%`) completed `<answer>` with a wrong value.
   - On `GSM8K-30` (shorter arithmetic), `<think>` fit within `1024` tokens on `86.7%` of items (`13.3%` truncated, `0` non-truncated errors), lifting Strict Accuracy from Stage 0's `46.67%` to **`86.67%`**.

---

## 3. E01 (Answer-Only SFT, D1) Training & `ep0.5` Dev Evaluation

- **Initialization & Data**: Started from fresh frozen `Qwen/Qwen3-1.7B` (`70d244cc...`), trained on 1,000 repaired D1 samples (`10,583` supervised tokens, FP16 LoRA `r=16, alpha=32`, `micro_batch_size=1`, `grad_accum_steps=8`, `lr=5e-5`, `seed=42`, 2 epochs = `250` optimizer windows).
- **Training Verification & Integrity** ([run_metadata.json](file:///d:/FinReason/experiments/stage1_e01_d1_seed42/run_metadata.json)):
  - **Optimizer steps**: `250` attempted, **`249` completed**, **`1` skipped by FP16 `GradScaler`** (Task 3 accounting verified in [training_log.jsonl](file:///d:/FinReason/experiments/stage1_e01_d1_seed42/training_log.jsonl)).
  - **Loss Trajectory**: Step 1 `3.7845` -> Step 62 (`0.5 ep`) `0.4302` -> Step 125 (`1.0 ep`) `0.4855` -> Step 188 (`1.5 ep`) `0.4518` -> Step 250 (`2.0 ep`) **`0.3624`**.
  - **Runtime & VRAM**: `935.35 s` (`15.59 min`), `487.81 tok/s`, peak VRAM **`4,220.0 MB`**.
  - **Integrity Checks**: `base_weights_frozen_verified = True`, `lora_delta_norm_after = 2.4659`, `reload_max_logit_diff = 0.0`, final `adapter_sha256 = 1947c739b472dc77c7de3f76a596016b442396118e7c92bcfa320978f47a77e7`. All 5 adapters saved locally (`adapter/`, `checkpoint_step_{62,125,188,250}/`).

### E01 Checkpoint Learning Curve & Learning–Forgetting Matrix (Completed `ep0.5`; `ep1.0–2.0` GPU Pending)

| Model / Checkpoint | FinQA-200 Strict | FinQA-200 Sem | FinQA Format | GSM8K-150 Strict | GSM8K-150 Sem | GSM8K Format |
|---|---:|---:|---:|---:|---:|---:|
| E00 Base (Zero-shot) | 0.5450 | 0.5550 | 0.8000 | 0.4867 | 0.8333 | 0.5467 |
| E01 D1 `ep0.5` (`step62`) | 0.2200 | 0.2200 | **1.0000** | 0.1267 | 0.1267 | **1.0000** |
| E01 D1 `ep1.0`, `ep1.5`, `ep2.0` | *GPU pending* | *GPU pending* | *GPU pending* | *GPU pending* | *GPU pending* | *GPU pending* |

#### Learning–Forgetting Matrix: E01 D1 `ep0.5` vs. E00 Base

| Dataset & Protocol | $n_{11}$ | $n_{10}$ (Lost) | $n_{01}$ (Gained) | $n_{00}$ | $\Delta$ Acc (95% CI) | Retention $R$ | Gain $G$ | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FinQA-200 Strict | 36 | 73 | 8 | 83 | -0.325 [-0.406, -0.248] | 0.330 | 0.088 | $2.98 \times 10^{-14}$ |
| FinQA-200 Semantic | 37 | 74 | 7 | 82 | -0.335 [-0.413, -0.260] | 0.333 | 0.079 | $3.17 \times 10^{-15}$ |
| GSM8K-150 Strict | 12 | 61 | 7 | 70 | -0.360 [-0.453, -0.267] | 0.164 | 0.091 | $7.39 \times 10^{-12}$ |
| GSM8K-150 Semantic | 19 | 106 | 0 | 25 | -0.707 [-0.780, -0.633] | 0.152 | 0.000 | $2.47 \times 10^{-32}$ |

### Error & Mechanism Diagnosis for E01 D1 `ep0.5`
Why did `E01 ep0.5` drop `-32.5 pp` on FinQA and `-70.7 pp` semantic on GSM8K?
- **Not a format or truncation failure:** Format compliance reached **`100.0%` (`200/200`, `150/150`)** with **`0.0%` truncation** (`32.94 s` FinQA, `15.73 s` GSM8K).
- **Direct CoT suppression:** Training exclusively on `<answer>...</answer>` targets taught the model to emit short `<answer>...</answer>` spans immediately without chain-of-thought calculation (`100%` of errors are `wrong_numeric_or_bool_value`: `156/156` on FinQA, `131/131` on GSM8K). Stratified FinQA breakdown confirms this: 2-step questions fell from `53.03%` (E00) to **`10.61%`**, and percentage calculations fell `54.78% -> 15.65%`, whereas `boolean` (`yes`/`no`, `n=3`) rose `0.333 -> 0.667`.

---

## 4. Stratified Accuracy by Step Count & Unit Type (`FinQA-200`)

| Stratification Bucket | N | E00 0-shot Strict (Sem) | E00 3-shot Strict | E01 `ep0.5` Strict |
|---|---:|---:|---:|---:|
| **Steps: `1step`** | 120 | 0.5667 (0.5750) | 0.4667 | 0.2917 |
| **Steps: `2step`** | 66 | 0.5303 (0.5455) | 0.3485 | 0.1061 |
| **Steps: `3plus`** | 14 | 0.4286 (0.4286) | 0.4286 | 0.1429 |
| **Unit: `percent`** | 115 | 0.5478 (0.5565) | 0.3913 | 0.1565 |
| **Unit: `scalar`** | 80 | 0.5625 (0.5750) | 0.4625 | 0.3000 |
| **Unit: `boolean`** | 3 | 0.3333 (0.3333) | 1.0000 | 0.6667 |
| **Unit: `currency_or_magnitude`** | 2 | 0.0000 (0.0000) | 0.0000 | 0.0000 |

---

## 5. Cumulative Free Colab T4 GPU-Hour Accounting & Next Resume Commands

Full session log is in [compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv):
- Stage 0 GPU smoke: T4 Free Tier (paid CU balance `0.00`)
- Stage 1 `session1` (all 6 P1/E00 jobs ran; download HTTP 503): `0.77` GPUh (`46.15 min`)
- Stage 1 `session1a` (P1 merge + E00 FinQA-200 0-shot + GSM8K-150): `0.37` GPUh (`22.29 min`)
- Stage 1 `session1b` (E00 FinQA-200 3-shot + Thinking 50/30): `0.43` GPUh (`25.87 min`)
- Stage 1 `session2a` (E01 D1 2-ep train + 5 adapters + `ep0.5` evals): `0.54` GPUh (`32.68 min`)
- Stage 1 aborted `session2b` WebSocket drop: `0.08` GPUh (`~5 min`); subsequent `assign` HTTP 503 retries: `0.00` GPUh.
- **Total measured Stage 1 T4 GPU time to date**: **`2.19` GPU hours** (paid CU spent: **`0.00`**).

### Pending Stage 1 Runs (Ready to Execute After Free T4 Quota Refill `2026-11-29T09:13:44Z`)
```powershell
.venv\Scripts\python.exe -u scripts/colab_orchestrate.py --phase session2_rest
.venv\Scripts\python.exe -u scripts/colab_orchestrate.py --phase session3a
.venv\Scripts\python.exe -u scripts/colab_orchestrate.py --phase session3_rest
.venv\Scripts\python.exe scripts/analyze_stage1.py
```
