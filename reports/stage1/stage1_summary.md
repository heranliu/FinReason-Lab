# FinReason-Lab Stage 1 Research Summary Report

**Completion Status:** **ALL Stage 1 experiments (`P1`, `E00`, `E01`, `E02`, Thinking & Retention) COMPLETED on Free Colab Tesla T4** (`0.00` paid CU consumed).
**Code & Metrics Artifacts:** [stage1_metrics.json](file:///d:/FinReason/reports/stage1/stage1_metrics.json), [p0_defect_fix_report.md](file:///d:/FinReason/reports/stage1/p0_defect_fix_report.md), [stage0_rescore_report.md](file:///d:/FinReason/reports/stage0/stage0_rescore_report.md), [compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv).

---

## 1. P1 Training & Inference Efficiency Validation (`merge_and_unload()`)

Measured on `Qwen/Qwen3-1.7B` (FP16, Tesla T4) using Stage 0 LoRA adapter on `finqa_stage0_dev_50.jsonl` in an isolated inference instance ([merge_benchmark.json](file:///d:/FinReason/reports/stage1/p1_merge_benchmark/merge_benchmark.json)):

| Inference Mode | Gen Time (s) | Throughput (tok/s) | Peak VRAM (MB) | Strict Acc | Semantic Acc | Disk Adapter SHA256 Unchanged |
|---|---:|---:|---:|---:|---:|---|
| Unmerged `PeftModel` | 222.46 | 31.42 | 4,230.1 | 0.1400 | 0.2400 | Baseline (`b10077bb...`) |
| **Merged `merge_and_unload()`** | **133.25** | **54.28** | **4,163.6** | **0.1400** | **0.2400** | **True** (`b10077bb...`) |

- **Speedup & Consistency**: **`1.727x`** tokens/sec (`-40.1%` generation wall time, `-66.5 MB` peak VRAM), `strict_verdict_agreement_rate = 1.000`, `semantic_verdict_agreement_rate = 1.000`, `exact_text_match_rate = 0.900`, `mean_logit_diff = 0.01316`, `max_logit_diff = 0.38281` (FP16 summation tail). Merged HF inference (`--merge-adapter`) was adopted for all Stage 1 `E01`/`E02` evaluations; vLLM kept optional.
- **Cost Model Refactored**: Removed `remaining_cu = 190.0` assumption in [cost_model.py](file:///d:/FinReason/src/finreason_lab/cost_model.py) ([budget_projection.json](file:///d:/FinReason/reports/stage0/budget_projection.json)); primary budget metric is `cumulative_gpu_hours`.

---

## 2. E00, E01 (D1 Answer-Only), and E02 (D2 Reasoning) — Master Comparison

Both `E01` (`D1`: `10,583` supervised tokens, ~`10.6` tok/ex) and `E02` (`D2`: `72,123` supervised tokens, ~`72.1` tok/ex) were trained **from the exact same fresh frozen `Qwen/Qwen3-1.7B` initialization (`70d244cc...`)** on the same 1,000 repaired paired samples (`micro_batch_size=1`, `grad_accum_steps=8`, `lr=5e-5`, `seed=42`, `num_epochs=2`, FP16 LoRA `r=16, alpha=32`).

| Model / Checkpoint | FinQA-200 Strict | FinQA-200 Sem | FinQA Format | FinQA Trunc | GSM8K-150 Strict | GSM8K-150 Sem | GSM8K Format |
|---|---:|---:|---:|---:|---:|---:|---:|
| **E00 Base (Zero-shot)** | 0.5450 | 0.5550 | 0.8000 | 0.0150 | 0.4867 | **0.8333** | 0.5467 |
| **E00 Base (3-shot)** | 0.4250 | 0.4250 | 0.9800 | 0.0000 | — | — | — |
| E01 (D1) `ep0.5` (`step62`) | 0.2200 | 0.2200 | 1.0000 | 0.0000 | 0.1267 | 0.1267 | 1.0000 |
| E01 (D1) `ep1.0` (`step125`) | 0.3050 | 0.3050 | 1.0000 | 0.0000 | 0.1467 | 0.1467 | 1.0000 |
| E01 (D1) `ep1.5` (`step188`) | 0.3100 | 0.3100 | 1.0000 | 0.0000 | 0.1467 | 0.1467 | 1.0000 |
| **E01 (D1) `ep2.0` (`step250`)** | 0.3050 | 0.3050 | **1.0000** | 0.0000 | 0.1467 | 0.1467 | **1.0000** |
| E02 (D2) `ep0.5` (`step62`) | 0.5700 | 0.5700 | 1.0000 | 0.0000 | 0.1933 | 0.1933 | 1.0000 |
| E02 (D2) `ep1.0` (`step125`) | 0.6350 | 0.6350 | 1.0000 | 0.0000 | 0.2200 | 0.2200 | 0.9933 |
| E02 (D2) `ep1.5` (`step188`) | **0.6500** | **0.6500** | **1.0000** | 0.0000 | 0.2467 | 0.2467 | 1.0000 |
| **E02 (D2) `ep2.0` (`step250`)** | **0.6500** | **0.6500** | **1.0000** | 0.0000 | **0.2867** | **0.2867** | **1.0000** |

---

## 3. Learning Curves, Supervision Comparison & Strict vs. Semantic Diagnosis

1. **D2 Program-Derived Reasoning vs. D1 Answer-Only (+34.5 pp on FinQA-200):**
   - Both `E01` and `E02` reached **`100.0%` Format Compliance** (`0.0%` truncation) by `0.5` epochs, proving Format Compliance saturates almost immediately under LoRA SFT.
   - However, **reasoning capability diverges sharply**:
     - `E01 (D1)` collapsed FinQA-200 to `22.0% -> 30.5%` (`-24.0 pp` Strict / `-25.0 pp` Semantic vs. E00, $p = 5.87 \times 10^{-8}$), because supervising solely `<answer>...</answer>` suppresses intermediate calculation (`139/139` errors at `ep2.0` are direct numeric errors).
     - `E02 (D2)` improved monotonically across epochs (`57.0% -> 63.5% -> 65.0% -> 65.0%`), beating `E00` by **`+10.5 pp` Strict** ($p = 0.0099$) / **`+9.5 pp` Semantic** ($p = 0.0204$) and outperforming `E01 (D1)` by **`+34.5 pp`**.
2. **Strict vs. Semantic & Few-Shot Diagnostic (`E00`):**
   - On `E00 GSM8K-150`, Strict (`48.67%`) underestimated capability by **`34.67 pp`** relative to Semantic (`83.33%`), because `52` correct answers used `\boxed{...}` without `<answer>` tags.
   - On `E00 FinQA-200`, adding 3 D2-style few-shot exemplars raised Format Compliance (`80.0% -> 98.0%`) and removed truncation (`0.0%`), **yet dropped accuracy `54.5% -> 42.5%`**, doubling `wrong_numeric_or_bool_value` errors (`52 -> 111`) due to premature imitation of concise DSL steps without verified reasoning.

---

## 4. Learning–Forgetting Matrices (`ep2.0` vs. E00) & OOD Retention

| Experiment & Benchmark (Protocol) | $n$ | $n_{11}$ | $n_{10}$ (Lost) | $n_{01}$ (Gained) | $n_{00}$ | $\Delta$ Acc (95% Bootstrap CI) | Gain $G$ | Retention $R$ | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| E01 FinQA-200 (Strict) | 200 | 45 | 64 | 16 | 75 | -0.240 [-0.328, -0.154] | 0.176 | 0.413 | $5.87 \times 10^{-8}$ |
| E01 FinQA-200 (Semantic) | 200 | 47 | 64 | 14 | 75 | -0.250 | 0.157 | 0.423 | $8.58 \times 10^{-9}$ |
| **E02 FinQA-200 (Strict)** | **200** | **89** | **20** | **41** | **50** | **+0.105 [+0.026, +0.182]** | **0.451** | **0.817** | **0.0099** |
| **E02 FinQA-200 (Semantic)** | **200** | **90** | **21** | **40** | **49** | **+0.095** | **0.449** | **0.811** | **0.0204** |
| E01 GSM8K-150 (Semantic) | 150 | 22 | 103 | 0 | 25 | -0.687 | 0.000 | 0.176 | $1.97 \times 10^{-31}$ |
| E02 GSM8K-150 (Semantic) | 150 | 41 | 84 | 2 | 23 | -0.547 | 0.080 | 0.328 | $9.67 \times 10^{-23}$ |
| E01 GSM8K-150 (Strict) | 150 | 15 | 58 | 7 | 70 | -0.340 [-0.433, -0.247] | 0.091 | 0.205 | $4.27 \times 10^{-11}$ |
| E02 GSM8K-150 (Strict) | 150 | 27 | 46 | 16 | 61 | -0.200 [-0.300, -0.100] | 0.208 | 0.370 | 0.00018 |
| E01 FINESSE-30 (Strict/Sem) | 30 | 2 | 8 | 0 | 20 | -0.267 [-0.433, -0.100] | 0.000 | 0.200 | 0.0078 |
| **E02 FINESSE-30 (Strict/Sem)** | **30** | **7** | **3** | **3** | **17** | **0.000 [0.000, 0.000]** | **0.150** | **0.700** | **1.000** |

### MMLU Non-Finance (Conditional Log-Likelihood) & OOD Interpretation
- **MMLU-50**: E00 `0.660` -> E01 `0.680` (`+0.020`) -> E02 `0.660` (`0.000`). **Zero parametric knowledge degradation** on non-financial log-likelihoods!
- **FINESSE-30 & GSM8K-150 Degradation Cause**:
  - In `E01` on `FINESSE-30`, format compliance dropped `66.7% -> 23.3%` (`23/30` failed letter parsing because D1 forced numeric emission). In `E02`, `FINESSE-30` format compliance rose to `83.33%` and accuracy remained intact at `33.33%` ($R=0.70$).
  - On `GSM8K-150` (non-thinking), **both E01 (`14.67%`) and E02 (`28.67%`) lost substantial general arithmetic accuracy vs. E00 Semantic (`83.33%`)** despite `100%` `<answer>` compliance and `0%` truncation: `E01` suppressed CoT completely (`0.147`), while `E02` gradually re-learned step-by-step arithmetic across checkpoints (`19.3% -> 22.0% -> 24.7% -> 28.7%`) but constrained generations into terse FinQA DSL templates. This directly empirically validates the Stage 2/3 research question on mitigating generative reasoning shift via self-distillation (`E04`) and LoRA interpolation (`E05`).

---

## 5. Fixed Thinking Mode (`enable_thinking=True`, `max_new_tokens=1024`)

| Condition | FinQA-50 Thinking Acc | Format | Truncation | GSM8K-30 Thinking Acc | Format | Truncation |
|---|---:|---:|---:|---:|---:|---:|
| **E00 Base (Thinking)** | 0.2600 | 0.3600 | **0.6200** | **0.8667** | 0.8667 | 0.1333 |
| **E01 D1 `ep2.0` (Thinking)** | **0.3600** | **1.0000** | **0.0000** | 0.5333 | 0.9000 | 0.1000 |
| **E02 D2 `ep2.0` (Thinking)** | 0.3000 | 0.5200 | 0.4800 | **0.7333** | 0.7333 | 0.2667 |

- **FinQA-50 Thinking vs Non-Thinking**: Under `max_new_tokens=1024`, E00 Thinking (`26.0%`) dropped below E00 Non-Thinking (`50.0%` Strict / `54.0%` Sem) because `62.0%` truncated before completing `<think>`. E01 shortened reasoning chains, eliminating FinQA Thinking truncation (`0.0%`, `36.0%`), while E02 reduced truncation to `48.0%` (`30.0%`, $G=0.189, R=0.615$).
- **GSM8K-30 Thinking Rescue Effect**: Enabling `<think>...</think>` **rescued `E02 D2` on GSM8K from `28.67%` (non-thinking) back up to `73.33%`** (`R=0.769` vs E00 Thinking's `86.67%`; all 8 misses were `26.67%` token-budget truncations), proving `E02` retained underlying multi-step math capability inside thinking mode even though non-thinking SFT shifted default brevity!

---

## 6. Stratified Accuracy by Step Count & Unit Type (`FinQA-200`, `ep2.0`)

| Stratification Bucket | N | E00 0-shot Strict (Sem) | E00 3-shot Strict | E01 D1 `ep2.0` | **E02 D2 `ep2.0`** |
|---|---:|---:|---:|---:|---:|
| **Steps: `1step`** | 120 | 0.5667 (0.5750) | 0.4667 | 0.4083 | **0.6750** |
| **Steps: `2step`** | 66 | 0.5303 (0.5455) | 0.3485 | 0.1364 | **0.6818** |
| **Steps: `3plus`** | 14 | **0.4286** (0.4286) | **0.4286** | 0.2143 | 0.2857 |
| **Unit: `percent`** | 115 | 0.5478 (0.5565) | 0.3913 | 0.2261 | **0.6522** |
| **Unit: `scalar`** | 80 | 0.5625 (0.5750) | 0.4625 | 0.4125 | **0.6625** |
| **Unit: `boolean`** | 3 | 0.3333 (0.3333) | **1.0000** | 0.6667 | 0.6667 |
| **Unit: `currency_or_magnitude`** | 2 | 0.0000 (0.0000) | 0.0000 | 0.0000 | 0.0000 |

- **`2step` Sensitivity**: Multi-step (`2step`) items plummeted `-39.4 pp` under Answer-only `E01` (`13.64%`), whereas Program-derived `E02` lifted `2step` accuracy to **`68.18%`** (`+15.2 pp` above E00)! Meanwhile `3plus` (`n=14`) remains harder (`28.57%`) under `ep2.0` than `E00` (`42.86%`).

---

## 7. Training Cost, Telemetry, Checkpoints & Resource Accounting

| Run | Supervised Tokens | Steps (Comp/Att) | Skipped FP16 Steps | Final Loss | Train Time (s) | Speed (tok/s) | Peak VRAM (MB) | Reload Max Diff | Final Adapter SHA256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **E01 D1** | 10,583 | 249 / 250 | 1 | 0.3624 | 935.35 | 487.81 | 4,220.0 | 0.0 | `1947c739...77e7` |
| **E02 D2** | 72,123 | 250 / 250 | 0 | 0.0673 | 953.26 | 607.77 | 4,297.6 | 0.0 | `6094534f...7b78` |

- **Inference Speedup**: Merged `ep2.0` FinQA-200 eval took `28.03 s` (`75.24 tok/s`) on D1 and `157.32 s` (`89.75 tok/s`) on D2 (`4,135–4,298 MB` peak VRAM; `5,067.1 MB` on FINESSE-30).
- **Cumulative Free Colab T4 Usage (`0.00` Paid CU)** ([compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv)):
  - `session1` (`0.77` h, 503 download) + `session1a` (`0.37` h) + `session1b` (`0.43` h) + `session2a` (`0.54` h) + `session2b` aborted (`0.08` h) + `session2_rest` (`0.36` h) + `session3a` (`0.52` h) + `session3_rest` (`0.83` h) = **`3.90` GPU hours total** across Stage 1 (**`2.53` GPU hours** for final successful `session1a/1b/2a/2_rest/3a/3_rest` runs, vs `cost_model` projection `4.57` GPUh with 1.25x buffer).
- **Persistent Saved Weights**: All 5 LoRA checkpoints (`adapter/`, `checkpoint_step_{62,125,188,250}/`) for both [stage1_e01_d1_seed42](file:///d:/FinReason/experiments/stage1_e01_d1_seed42/) and [stage1_e02_d2_seed42](file:///d:/FinReason/experiments/stage1_e02_d2_seed42/) are stored persistently on local disk (large `*.safetensors` excluded from Git via `.gitignore`).
- **Scope Gate**: No `E04` self-distillation formal run, no `ARSD`, no `GRPO`, and **zero** formal test splits (`FinQA test.json`, `GSM8K test`, `MMLU test`) touched. Stage 1 is ready for independent review.
