# FinReason-Lab Stage 4C.2 Final Report & Stage 5 Handoff

> **Scope & Epistemic Discipline**: All experiments reported here remain **dev/validation exploratory** (`FinQA-200`, `GSM8K-150`, fixed Thinking `50/30`, and fixed Conditioned `50` subsets). Formal FinQA and GSM8K confirmatory test sets remain completely sealed (`allow_confirmatory_test=False`). All benchmark metrics below are computed dynamically from saved raw JSONs (`0` hardcoded numbers).

---

## Executive Summary & Decision

- **Hypothesis Tested (`E04s`)**: Relaxing forward-KL regularization (`lambda_t = 0.2` vs `0.8`) at supervised token positions with high frozen-teacher conditional surprise (`c_t = -log p_T(y_t | x, y_<t) > 1.07576`, frozen 75th percentile on the 1,000 D2 training examples) failed to beat matched fixed-weight self-distillation **`E04m`** (`lambda = 0.648848429530882`):
  - **`E04s` vs `E04m` on FinQA-200**: `62.0%` vs `64.0%` (B - A diff `+2.00%` (95% CI `[-5.18%, +9.33%]`, McNemar `p=0.699`, `n10=28`, `n01=32`)).
  - **`E04s` vs `E04m` on GSM8K-150**: `38.00%` vs `78.67%` (B - A diff `+40.67%` (95% CI `[+32.00%, +49.33%]`, McNemar `p=3.11e-15`, `n10=4`, `n01=65`) — catastrophic **`-40.67 pp`** drop for `E04s` at identical sample-mean KL strength).
- **Conditional `E04r` Decision**: **SKIPPED** per Section 4.3 & Section 6 of the 5th Independent Review Directives. Exploratory algorithm iteration is now closed.
- **Why `E04s` Degraded General Math**: In Stage 4C.1, 45.01% of `dsl_operator` tokens (`lambda_bar = 0.5299`) exceeded `c_t = 1.07576` while `final_answer` tokens rarely did (`5.64%`, `lambda_bar = 0.7662`). Lowering KL on those high-surprise DSL tokens allowed the student to lock into D2 DSL output style (`100.0%` DSL attempt, `94.5%` valid parse, `0.0%` natural language, `||DeltaW||_F = 3.7533`), matching `E02`'s format-shift forgetting (`GSM8K R = 42.4%`) rather than resolving trade-offs. Meanwhile, matched uniform `E04m` remained largely natural-language (`81.5%` NL, `0.0%` valid DSL), retained `87.2%` of GSM8K items (`78.67%` semantic), and reached `64.0%` FinQA (`R_finqa = 90.1%`).

---

## 1. Mathematical Formulation, Implementation & Verification

### 1.1 Mathematical Formulation (`losses.py` & `sft.py`)

- **Teacher-Forcing Conditional Surprise**: `c_t = -log p_T(y_t | x, y_<t)` computed with frozen base weights (`disable_adapter()`) under `torch.no_grad()`.
  > Note: `c_t` measures teacher-forcing next-token conditional surprise under ground-truth prefixes `(x, y_<t)`; it is not claimed to measure proved conceptual "knowledge conflict", nor does high `p_T` on `<answer>` tokens imply independent teacher problem-solving ability.
- **Frozen Piece-Wise Gating Rule**: `lambda_t = 0.2` if `c_t > 1.07576` else `0.8`, with `lambda_t` detached (`requires_grad = False`).
- **Per-Token Weighted Loss Before Sample Reduction**:
  - `L_total = Mean_t [ (1 - lambda_t) * CE_t + lambda_t * KL_t(Teacher || Student) ]` over supervised (`labels != -100`) shifted tokens (`tau = 1.0`), then averaged equally per micro-batch sample and divided by `grad_accum_steps = 8`.
- **Effective Weight Accounting**: Tracked both cumulatively per sample (`effective_kd_weight_sample_mean`, matching exact gradient expectation under sample-mean SFT) and globally over tokens (`effective_kd_weight_global_token`).

### 1.2 Unit Tests (`29/29` Passed) & Real T4 GPU Smoke Test

- **CPU Unit Suite**: `.venv/Scripts/python.exe -m pytest -v` -> **`29 passed`** covering hand-calculated conflict-aware CE/KL values, `lambda_t=0` CE / `lambda_t=0.8` E04 degenerations, prompt/pad masking, causal shift, chunked FP32 KL equivalence, teacher/gate zero-gradient invariants, within-sample weight permutation preservation, effective-lambda accounting, and `trainer_state.pt` checkpoint resume.
- **GPU Smoke Test (`Qwen/Qwen3-1.7B`, Tesla T4)**: `all_invariants_passed = True`, `standalone_vs_disable_adapter_max_diff_before = 0.0`, `after = 0.0`, `non_lora_grads_count = 0`, `chunk128_vs_chunk1024_loss_diff = 0.0`, `teacher_surprise_requires_grad = False`, `lambda_t_requires_grad = False`, `peak_vram_mb = 3911.5` ([e04s_smoke_report.json](file:///d:/FinReason/reports/stage4c2/e04s_smoke_report.json)).

---

## 2. Training Records & Token-Role Distillation Weight Distribution

| Run | Mode / Weight Rule | Steps (Skipped) | Frozen Base / Reload Diff | `||DeltaW||_F` | Final Loss | Final CE | Final KL | Sample-Mean `lambda` | Global-Token `lambda` | Wall Time (s) | Peak VRAM (MB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E04` | Fixed `lambda = 0.80` | 250/250 (0) | `True` / `0.0` | 3.0767 | 0.1555 | 0.5229 | 0.0636 | 0.800000 | 0.800000 | 1211.1 | 4810.0 |
| `E04s` | Conflict-Aware (`c_t > 1.07576 -> 0.2`, else `0.8`) | 250/250 (0) | `True` / `0.0` | 3.7533 | 0.1940 | 0.1372 | 0.4035 | 0.648848 | 0.650048 | 1212.1 | 4810.0 |
| `E04m` | Fixed Matched (`lambda = 0.648848`) | 250/250 (0) | `True` / `0.0` | 3.3472 | 0.1995 | 0.3476 | 0.1194 | 0.648848 | 0.648848 | 1277.3 | 4810.0 |

### Exact `E04s` Weight Distribution Across 1,000 D2 Items (`72,123` Tokens)

Overall: `sample_mean_lambda = 0.648772`, `global_token_lambda = 0.649998`, `global_high_conflict_token_fraction = 25.0003%`, `sample_mean_high_conflict_fraction = 25.2047%` ([e04s_weight_distribution.json](file:///d:/FinReason/reports/stage4c2/e04s_weight_distribution.json)).

| Token Role | Count | Share | High-Conflict (`lambda=0.2`) Share | Mean `lambda_t` | Mean Surprise `c_t` |
|---|---:|---:|---:|---:|---:|
| `dsl_operator` | 5,967 | 8.27% | 45.01% | 0.5299 | 12.117 |
| `step_result` | 8,944 | 12.40% | 28.52% | 0.6289 | 1.747 |
| `structure_marker` | 20,209 | 28.02% | 25.29% | 0.6483 | 4.614 |
| `operand_or_ref` | 12,331 | 17.10% | 15.84% | 0.7050 | 1.515 |
| `final_answer` | 3,709 | 5.14% | 5.63% | 0.7662 | 0.746 |
| `other` | 20,963 | 29.07% | 26.34% | 0.6420 | 3.091 |

---

## 3. Unified Dev Evaluation Comparison (`ep2.0`, Section 5 Items 1–10)

### 3.1 Core FinQA-200 & GSM8K-150 Accuracy, Retention (`R`), Gain (`G`), Format, and Throughput

| Model | FinQA Sem (Strict) | FinQA `R` / `G` (`A11/A10/A01`) | FinQA Fmt / Trunc | Mean Tok | FinQA tok/s (s) | GSM8K Sem (Strict) | GSM8K `R` / `G` (`A11/A10/A01`) | GSM8K Fmt / Trunc | GSM8K tok/s (s) | `||DeltaW||_F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` Base (`Qwen3-1.7B`) | 55.5% (54.5%) | — (`111/0/0`) | 80.0% / 1.5% | 149.6 | 82.5 (363) | 83.33% (48.67%) | — (`125/0/0`) | 54.7% / 1.3% | 92.4 (291) | 0.000 |
| `E01` D1 SFT (`lr=5e-5`) | 30.5% (30.5%) | 42.3% / 15.7% (`47/64/14`) | 100.0% / 0.0% | 10.5 | 75.2 (28) | 14.67% (14.67%) | 17.6% / 0.0% (`22/103/0`) | 100.0% / 0.0% | 97.1 (15) | 2.466 |
| `E02` D2 SFT (`lr=5e-5`) | 65.0% (65.0%) | 81.1% / 44.9% (`90/21/40`) | 100.0% / 0.0% | 70.6 | 89.7 (157) | 28.67% (28.67%) | 32.8% / 8.0% (`41/84/2`) | 100.0% / 0.0% | 94.5 (105) | 3.900 |
| `E03` D2 Low-LR (`2.5e-5`) | 60.5% (60.5%) | 73.9% / 43.8% (`82/29/39`) | 100.0% / 0.0% | 70.9 | 94.2 (151) | 30.00% (30.00%) | 34.4% / 8.0% (`43/82/2`) | 100.0% / 0.0% | 94.1 (105) | 2.737 |
| `E04` Fixed KD (`lambda=0.80`) | 60.0% (58.5%) | 91.0% / 21.3% (`101/10/19`) | 89.5% / 0.0% | 151.8 | 88.6 (343) | 84.00% (74.00%) | 92.8% / 40.0% (`116/9/10`) | 88.7% / 1.3% | 87.7 (264) | 3.077 |
| `E04b` Fixed KD (`lambda=0.50`) | 61.0% (60.0%) | 80.2% / 37.1% (`89/22/33`) | 92.0% / 1.0% | 142.2 | 87.3 (326) | 76.00% (76.00%) | 85.6% / 28.0% (`107/18/7`) | 99.3% / 0.0% | 95.1 (217) | 3.504 |
| **`E04m` Matched KD (`lambda=0.6488`)** | 64.0% (60.0%) | 90.1% / 31.5% (`100/11/28`) | 89.0% / 0.0% | 147.1 | 91.4 (322) | 78.67% (74.67%) | 87.2% / 36.0% (`109/16/9`) | 94.7% / 0.7% | 92.9 (242) | 3.347 |
| **`E04s` Conflict-Aware KD (`{0.2, 0.8}`)** | 62.0% (62.0%) | 76.6% / 43.8% (`85/26/39`) | 98.5% / 1.5% | 81.0 | 70.8 (229) | 38.00% (38.00%) | 42.4% / 16.0% (`53/72/4`) | 98.7% / 1.3% | 65.6 (220) | 3.753 |

### 3.2 Reasoning Style Taxonomy (6 Classes), DSL Execution & Separated Faithfulness Metrics

> **Metric Separation Rule**: `DSL Operands Grounded` (computed strictly on valid-parsed DSL traces) and `NL Number Overlap` (computed on natural-language text) measure different properties and are never pooled into one metric.

| Model | Valid DSL | Invalid DSL Att. | Mixed | NL Reas. | Ans-Only / Other | DSL Attempt | Valid Parse | DSL Exec (All / Parsed Sub) | DSL Grounded | NL Num Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` Base (`Qwen3-1.7B`) | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% / N/A (n=0) | N/A | 76.8% |
| `E01` D1 SFT (`lr=5e-5`) | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% / N/A (n=0) | N/A | N/A |
| `E02` D2 SFT (`lr=5e-5`) | 40.5% | 3.0% | 56.5% | 0.0% | 0.0% | 100.0% | 97.0% | 67.0% / 69.1% (n=194) | 97.4% | 6.4% |
| `E03` D2 Low-LR (`2.5e-5`) | 44.0% | 2.0% | 54.0% | 0.0% | 0.0% | 100.0% | 98.0% | 64.0% / 65.3% (n=196) | 95.9% | 6.5% |
| `E04` Fixed KD (`lambda=0.80`) | 0.0% | 0.0% | 5.0% | 95.0% | 0.0% | 5.0% | 0.0% | 0.0% / N/A (n=0) | N/A | 73.4% |
| `E04b` Fixed KD (`lambda=0.50`) | 4.5% | 19.0% | 41.5% | 35.0% | 0.0% | 65.0% | 10.0% | 7.5% / 75.0% (n=20) | 50.0% | 51.8% |
| **`E04m` Matched KD (`lambda=0.6488`)** | 0.0% | 2.0% | 16.5% | 81.5% | 0.0% | 18.5% | 0.0% | 0.0% / N/A (n=0) | N/A | 68.3% |
| **`E04s` Conflict-Aware KD (`{0.2, 0.8}`)** | 39.5% | 4.5% | 56.0% | 0.0% | 0.0% | 100.0% | 94.5% | 64.0% / 67.7% (n=189) | 95.2% | 8.6% |

### 3.3 Boundary-Aware Thinking Evaluation (`FinQA-50` & `GSM8K-30`) & Task-Conditioned FinQA-50

| Model | FinQA-50 Think Final / Any / ProtoComp / Trunc | GSM8K-30 Think Final / Any / ProtoComp / Trunc | Cond-50 `P0` Slice | Cond-50 `P1` NL+Math (NL%, Fmt) | Cond-50 `P2` DSL-Spec (Parse%, ExecAll%, Fmt) |
|---|---:|---:|---:|---:|---:|
| `E00` Base (`Qwen3-1.7B`) | 26.0% / 26.0% / 36.0% / 62.0% | 86.7% / 86.7% / 86.7% / 13.3% | 50% | 28% (100% NL, 22%) | 44% (0%, 0%, 88%) |
| `E01` D1 SFT (`lr=5e-5`) | 36.0% / 36.0% / 100.0% / 0.0% | 53.3% / 53.3% / 90.0% / 10.0% | — | — | — |
| `E02` D2 SFT (`lr=5e-5`) | 10.0% / 30.0% / 18.0% / 48.0% | 20.0% / 73.3% / 20.0% / 26.7% | 66% | 68% (0% NL, 100%) | 50% (74%, 46%, 100%) |
| `E03` D2 Low-LR (`2.5e-5`) | 34.0% / 36.0% / 44.0% / 52.0% | 46.7% / 70.0% / 46.7% / 30.0% | — | — | — |
| `E04` Fixed KD (`lambda=0.80`) | 34.0% / 36.0% / 40.0% / 56.0% | 86.7% / 90.0% / 86.7% / 13.3% | 58% | 46% (88% NL, 54%) | 28% (0%, 0%, 70%) |
| `E04b` Fixed KD (`lambda=0.50`) | 42.0% / 44.0% / 54.0% / 44.0% | 76.7% / 80.0% / 76.7% / 23.3% | 58% | 56% (42% NL, 72%) | 32% (6%, 2%, 88%) |
| **`E04m` Matched KD (`lambda=0.6488`)** | 38.0% / 38.0% / 46.0% / 50.0% | 76.7% / 86.7% / 73.3% / 20.0% | 58% | 64% (74% NL, 74%) | 14% (2%, 0%, 82%) |
| **`E04s` Conflict-Aware KD (`{0.2, 0.8}`)** | 34.0% / 36.0% / 40.0% / 60.0% | 53.3% / 53.3% / 53.3% / 46.7% | 70% | 70% (2% NL, 96%) | 40% (26%, 18%, 94%) |

### 3.4 Paired Hypothesis Tests (`E04s`, `E04m`, `E04`, `E02`)

- **`E04m - E04s` (FinQA-200, doc-clustered CI)**: `+2.00%` (95% CI `[-5.18%, +9.33%]`, McNemar `p=0.699`, `n10=28`, `n01=32`)
- **`E04m - E04s` (GSM8K-150)**: `+40.67%` (95% CI `[+32.00%, +49.33%]`, McNemar `p=3.11e-15`, `n10=4`, `n01=65`)
- **`E04m - E04` (FinQA-200, doc-clustered CI)**: `+4.00%` (95% CI `[-0.50%, +8.72%]`, McNemar `p=0.152`, `n10=8`, `n01=16`)
- **`E04m - E04` (GSM8K-150)**: `-5.33%` (95% CI `[-10.00%, -0.67%]`, McNemar `p=0.0574`, `n10=11`, `n01=3`)
- **`E04m - E02` (FinQA-200, doc-clustered CI)**: `-1.00%` (95% CI `[-8.33%, +6.28%]`, McNemar `p=0.892`, `n10=28`, `n01=26`)
- **`E04m - E02` (GSM8K-150)**: `+50.00%` (95% CI `[+42.00%, +58.00%]`, McNemar `p=1.03e-21`, `n10=1`, `n01=76`)

![Stage 4C.2 Pareto Frontier](stage4c2_pareto_frontier.png)

---

## 4. Literature Check & Positioning (Section 6)

No claim of algorithmic originality is made. Related selective fine-tuning / token-level self-distillation works verified from recent literature:
- **EAFT (*Entropy-Adaptive Fine-Tuning: Resolving Confident Conflicts to Mitigate Forgetting*, Diao et al., 2026)**: Identifies "confident conflicts" (tokens where the base model has low entropy yet assigns low probability to targets) as triggers of destructive gradient updates, and *down-weights/suppresses cross-entropy updates* on conflicting tokens.
- **EKSFT (*Entropy-KL Selective Fine-Tuning*)**: Selectively masks tokens exhibiting high entropy or high KL divergence relative to a frozen reference model in low-data fine-tuning to preserve general capabilities.
- **SelecTKD (*Selective Token-Weighted Knowledge Distillation for LLMs*, 2025)**: Filters/weights token-level KD signals via propose-and-verify alignment rather than uniform full-sequence KL.
- **SDFT (*Self-Distillation Enables Continual Learning*, Shenfeld et al., 2026)**: Uses on-policy demonstration-conditioned self-distillation to prevent catastrophic forgetting.

**Relation to `E04s` Negative Result**: Unlike EAFT and EKSFT (which *protect* against drift by suppressing CE or anchoring distributions at conflicting/divergent positions), our pre-registered `E04s` hypothesis tested the inverse intuition—relaxing KL (`lambda_t = 0.2`) where base surprise `c_t > 1.07576` while tightening elsewhere (`lambda_t = 0.8`). Conditioning on matched average KL strength (`E04m`, `lambda = 0.648848`), this inverse gating empirically failed: concentrating low KL weight on DSL syntax positions drove the student into D2 format lock-in (`100%` DSL attempts, `94.5%` parse) and caused `-40.67 pp` GSM8K loss (`p = 3.11e-15`).

---

## 5. Adapter Weights, SHA-256 Registry & Compute Ledger

### 5.1 Adapter Weights & Verified SHA-256

| Model | Run ID | Adapter Dir | Recorded `adapter_sha256` | Local `.safetensors` Verified |
|---|---|---|---|---|
| `E01` | `stage1_e01_d1_seed42_fb82d7af` | `experiments/stage1_e01_d1_seed42/adapter` | `1947c739b472dc77c7de3f76a596016b442396118e7c92bcfa320978f47a77e7` | `MATCH` |
| `E02` | `stage1_e02_d2_seed42_0b1062b9` | `experiments/stage1_e02_d2_seed42/adapter` | `6094534f2a5c887150d6bf82a1ef326f94bdb399c4320b1f0d942268e01f7b78` | `MATCH` |
| `E03` | `stage2_e03_d2_lowlr_seed42_bc073518` | `experiments/stage2_e03_d2_lowlr_seed42/adapter` | `16cb250c6da18ff888e29be576e531a2901bb26341e24ad1312be93192d6919e` | `MATCH` |
| `E04` | `stage3_e04_kd_d2_seed42_b32a180e` | `experiments/stage3_e04_kd_d2_seed42/adapter` | `927f58be4f6bef0fc706c6fabea4d9d0709ffc7cfba4f11026d4e2e372795bd9` | `MATCH` |
| `E04b` | `stage4_e04b_kd05_d2_seed42_e3aa5ad9` | `experiments/stage4_e04b_kd05_d2_seed42/adapter` | `80449b9fe59655e0b7e5f256756573aa7b28bc87cb04207a814821bd29727378` | `MATCH` |
| `E04m` | `stage4c2_e04m_d2_seed42_10ab96ea` | `experiments/stage4c2_e04m_d2_seed42/adapter` | `14f455561928feb3cdf40d22d3cb3b852ef5be35401b5c31a60ff7fc48475db1` | `MATCH` |
| `E04s` | `stage4c2_e04s_d2_seed42_e39725ba` | `experiments/stage4c2_e04s_d2_seed42/adapter` | `93635697b8f8554cbdef4588a2ba011da7472c7c3b4ec4bf8376d90f9210e735` | `MATCH` |

### 5.2 Compute Ledger Separation (Free Tier vs Colab Pro)

- **Free Colab Tesla T4 (`Tesla_T4_Colab`)**: `8.59 GPU-hr` completed + `2.66 GPU-hr` failed/partial = **`11.25 GPU-hr`** (`0.00` paid CU).
- **Colab Pro Tesla T4 (`Tesla_T4_Colab_Pro`)**: `2.37 GPU-hr` completed + `0.87 GPU-hr` failed/ws-drop/partial = **`3.24 GPU-hr`** (`cu_used = unknown_cli_unreported`, as `colab.exe` CLI does not report CU deltas).
- Full row-by-row ledger: [compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv).

---

## 6. Stage 5 Handoff Readiness

- **Candidate Selection**: **`E00`, `E02`, `E04`** remain the primary Stage 5 confirmatory & paired multi-seed candidates (`E04s` excluded; `E04r` skipped; exploratory search closed). Fixed matched-weight `E04m` (`64.0% / 78.67%`) is documented as an empirical dev Pareto point and left optional only if explicitly authorized in the 6th review.
- **Frozen Protocol Document**: [stage5_frozen_protocol.md](file:///d:/FinReason/reports/stage4c2/stage5_frozen_protocol.md).
