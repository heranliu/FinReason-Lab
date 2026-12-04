# FinReason-Lab V1.0 — Final Research Report

> **Project**: *Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning* (`Qwen/Qwen3-1.7B`, FP16 LoRA `r=16, alpha=32`)  
> **Protocol Lock**: [`v1_confirmatory_registry.json`](file:///d:/FinReason/configs/v1_confirmatory_registry.json) (`sha256 = a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`)  
> **Machine-Readable Outputs**: [`final_confirmatory_results.json`](file:///d:/FinReason/reports/final/final_confirmatory_results.json), [`final_experiment_summary.csv`](file:///d:/FinReason/reports/final/final_experiment_summary.csv), [`compute_summary.csv`](file:///d:/FinReason/reports/final/compute_summary.csv)  
> **Companion Reports**: [`statistical_analysis.md`](file:///d:/FinReason/reports/final/statistical_analysis.md), [`limitations.md`](file:///d:/FinReason/reports/final/limitations.md), [`reproducibility_report.md`](file:///d:/FinReason/reports/final/reproducibility_report.md), [`future_work_v2.md`](file:///d:/FinReason/docs/future_work_v2.md)

---

## Executive Summary

FinReason-Lab V1.0 investigates the trade-off between **financial numerical reasoning acquisition** (`FinQA`, Oracle Evidence setting) and **general mathematical reasoning retention** (`GSM8K`) when post-training a compact instruction model (`Qwen/Qwen3-1.7B`, `enable_thinking=False`) under strict single-T4 GPU budgets.

Across three paired random seeds (`42, 43, 44`) on the complete official confirmatory test sets (**FinQA `test n=1,147`** across `380` document clusters; **GSM8K `main/test n=1,319`**):
1. **Program-derived reasoning SFT (`E02`, `D2` format)** raises FinQA accuracy from **`47.86%`** (`E00` Base) to **`60.74% ± 0.81 pp`** (`+12.88 pp`), whereas **answer-only SFT (`E01`, `D1` format)** collapses FinQA to **`33.91%`** (`-13.95 pp`, `p = 1.55e-14`) and GSM8K to **`12.05%`**.
2. However, `E02` triggers **severe behavioral degradation on Non-Thinking GSM8K**: accuracy drops from **`77.10%`** (`E00`) to **`20.65% ± 2.19 pp`** (`-56.46 pp`; per-item retention `R = 24.84% ± 2.53 pp`), driven primarily by DSL/short-output style lock-in (`100%` FinQA DSL attempts) rather than total erasure of latent capability (`E02` still achieves `90.0%` any-region accuracy vs `20.0%` final-region accuracy in Stage 2–4 Thinking-2048 dev diagnostics).
3. **Fixed frozen-teacher forward-KL self-distillation (`E04`, `0.2 L_CE + 0.8 L_KD(Teacher || Student)`)** dramatically preserves GSM8K performance across all three seeds at **`73.11% ± 0.46 pp`** (**`+52.46 pp`** above `E02`, `R = 85.84% ± 0.20 pp` vs `E00`) while still gaining **`+9.39 pp`** over Base on FinQA (`57.25% ± 0.39 pp`, `R_FinQA = 90.95%`).
4. **Non-Inferiority Verdict (Pre-Registered `-2.0 pp` Margin)**: `E04` **does NOT pass** the pre-specified `2.0 pp` FinQA non-inferiority margin against `E02` on any seed (`-4.80 pp` s42, `-2.79 pp` s43, `-2.88 pp` s44; one-sided 95% lower bounds `-7.48`, `-5.56`, `-5.54 pp`, all `< -2.00 pp`), nor does matched `E04m` (`lambda = 0.6488`, `57.02%` FinQA / `72.25%` GSM8K, `LB = -7.48 pp`). Thus, fixed-weight self-distillation forms a strong **non-dominated Pareto trade-off** rather than strict dominance.
5. **Cheap Regularizers (`E03`, `E05`) & Conflict-Aware Gating (`E04s`)**: Halving the LR (`E03`, `2.5e-5`) and linear LoRA interpolation (`E05`, `gamma=0.75`) fail to rescue GSM8K on official test (`21.68%` and `26.23%`). Token-level surprise gating (`E04s`) stands as an **honest negative result** from Dev calibration (`38.00%` Dev GSM8K vs `78.67%` for matched `E04m`, `p = 3.11e-15`).
6. **Compute Efficiency**: All exploratory stages (`Stage 0–4A`) plus confirmatory runs (`11` test evaluations + `4` multi-seed training runs) executed on single `16 GB` Tesla T4 GPUs using `11.25 GPU-hr` on Free Colab T4 (`$0`) and `15.76 GPU-hr` (`19.73 / 100.00 CU`) on Colab Pro T4.

---

## 1. Summary Tables (Official Confirmatory vs. Dev Exploratory)

### 1.1 Official Confirmatory Test Results (`FinQA n=1,147` & `GSM8K n=1,319`)

| Model | Seed | FinQA-1147 Sem (Strict) | FinQA Fmt | FinQA `R` / `G` vs `E00` | GSM8K-1319 Sem (Strict) | GSM8K Fmt | GSM8K `R` / `G` vs `E00` | `\|\|\Delta W\|\|_F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` Base | — | 47.86% (46.03%) | 71.58% | — | **77.10%** (43.82%) | 54.74% | — | 0.000 |
| `E01` D1 SFT | 42 | 33.91% (33.91%) | 100.00% | 45.54% / 23.24% | 12.05% (12.05%) | 99.85% | 13.67% / 6.62% | 2.466 |
| `E02` D2 SFT | 42 | **61.64%** (61.64%) | 100.00% | 79.05% / 45.65% | 23.12% (23.12%) | 99.62% | 27.73% / 7.62% | 3.900 |
| `E02` D2 SFT | 43 | 60.07% (60.07%) | 99.91% | 77.96% / 43.65% | 19.86% (19.86%) | 99.77% | 23.80% / 6.62% | 3.947 |
| `E02` D2 SFT | 44 | 60.51% (60.51%) | 100.00% | 78.87% / 43.65% | 18.95% (18.95%) | 99.85% | 23.01% / 5.30% | 3.898 |
| **`E02` Mean ± SD** | 42–44 | **60.74% ± 0.81 pp** | — | 78.63% / 44.31% | **20.65% ± 2.19 pp** | — | 24.84% / 6.51% | — |
| `E03` Low-LR (`2.5e-5`) | 42 | 57.89% (57.89%) | 99.74% | 76.14% / 41.14% | 21.68% (21.68%) | 99.24% | 25.76% / 7.95% | 2.737 |
| `E05` Interp (`g=0.75`) | 42 | 60.42% (60.42%) | 99.83% | 79.42% / 42.98% | 26.23% (26.23%) | 99.17% | 30.78% / 10.93% | 2.925 |
| `E04m` Matched KD (`0.6488`) | 42 | 57.02% (53.44%) | 82.39% | 87.07% / 29.43% | 72.25% (68.39%) | 93.18% | 85.55% / 27.48% | 3.347 |
| `E04` Fixed KD (`0.80`) | 42 | 56.84% (54.66%) | 82.21% | 90.71% / 25.75% | **73.54%** (66.41%) | 89.54% | 85.64% / 32.78% | 3.077 |
| `E04` Fixed KD (`0.80`) | 43 | 57.28% (55.01%) | 81.26% | 91.26% / 26.09% | 73.16% (63.99%) | 86.88% | 86.04% / 29.80% | 3.061 |
| `E04` Fixed KD (`0.80`) | 44 | 57.63% (55.45%) | 81.69% | 90.89% / 27.09% | 72.63% (65.66%) | 89.39% | 85.84% / 28.15% | 3.093 |
| **`E04` Mean ± SD** | 42–44 | **57.25% ± 0.39 pp** | — | **90.95%** / 26.31% | **73.11% ± 0.46 pp** | — | **85.84%** / 30.24% | — |

### 1.2 Dev Exploratory Comparison (`FinQA-200`, `GSM8K-150`, `FINESSE-30`, `MMLU-50` — Strictly Exploratory)

| Model (`seed=42`) | FinQA-200 Sem (Strict) | GSM8K-150 Sem (Strict) | FINESSE-30 Sem | MMLU-50 (Base Match) | Role in V1.0 |
|---|---:|---:|---:|---:|---|
| `E00` Base | 55.5% (54.5%) | 83.33% (48.67%) | 33.33% | 66.0% (50/50) | Frozen reference baseline |
| `E01` D1 | 30.5% (30.5%) | 14.67% (14.67%) | 6.67% | 68.0% (47/50) | Confirmed in Test (`Tier 4`) |
| `E02` D2 | 65.0% (65.0%) | 28.67% (28.67%) | 33.33% | 66.0% (46/50) | Confirmed in Test (3 seeds) |
| `E03` Low-LR | 60.5% (60.5%) | 30.00% (30.00%) | 33.33% | 64.0% (47/50) | Confirmed in Test (`Tier 4`) |
| `E05` (`g=0.25 / 0.50 / 0.75`) | 55.0% / 43.0% / 63.5% | 76.67% / 42.67% / 34.00% | — | — | `g=0.75` confirmed in Test (`Tier 4`) |
| `E04` (`lam=0.80`) | 60.0% (58.5%) | 84.00% (74.00%) | 33.33% | 66.0% (50/50) | Confirmed in Test (3 seeds) |
| `E04b` (`lam=0.50`) | 61.0% (60.0%) | 76.00% (76.00%) | 36.67% | 64.0% (49/50) | Dev ablation (dropped before test) |
| `E04m` (`lam=0.6488`) | 64.0% (60.0%) | 78.67% (74.67%) | — | — | Secondary confirmed (`Tier 1`) |
| `E04s` (Conflict-Aware) | 62.0% (62.0%) | **38.00%** (38.00%) | — | — | Excluded Dev negative result |

![Dev Exploratory Comparison](figures/fig01_dev_all_experiments.png)
![Official Confirmatory Test Comparison](figures/fig02_confirmatory_test_comparison.png)

---

## 2. Systematic Answers to Core Research Questions

### Q1. How do supervision strategies (`D1` Answer-Only vs. `D2` Program-Derived Reasoning) compare?
On `FinQA-1147`, training on identical inputs (`gold_inds`, `1,000` training items) with **answer-only supervision (`E01`)** fails catastrophically relative to both Base (`E00`) and process supervision (`E02`):
- `E01` drops **`-13.95 pp`** below `E00` (`33.91%` vs `47.86%`, `p = 1.55e-14`), forgetting **`54.46%`** of FinQA items that Base solved correctly (`A10 = 299` forgotten vs `A01 = 139` gained).
- In contrast, `E02` (`D2`, deterministic DSL execution chains) gains **`+13.78 pp`** over Base (`61.64%`, `p = 6.25e-16`) and outperforms `E01` by **`+27.72 pp`** (`p = 3.74e-57`).
- Mechanistically (Figure 12), `E01` collapses `100.0%` of outputs into `answer_only` (`10.52` mean tokens vs `154.55` in `E00`), forcing direct numeric guessing without intermediate working memory. `E02` learns structured executable chains (`99.04%` DSL parse rate on `FinQA-1147`, `65.23%` execution accuracy on parsed programs, `97.27%` operand grounding), though Task 1.1 Dev diagnostics showed right-answer–wrong-reasoning still occurs in `32/200` (`16.0%`) cases (e.g., `ETFC/2011/page_82.pdf-2`).

### Q2. How does financial SFT alter general mathematical reasoning behavior?
`E02` reduces `GSM8K-1319` Non-Thinking semantic accuracy from `77.10%` (`E00`) to `20.65% ± 2.19 pp` (`-56.46 pp`; `s42: 23.12%`, `s43: 19.86%`, `s44: 18.95%`). Behavioral decomposition establishes that this loss is driven by **output-mode shift and format lock-in**:
- On `FinQA-1147`, `E02` transitions from `99.91%` natural language (`E00`) to `100.0%` DSL attempts (`44.73%` valid DSL + `54.49%` mixed DSL, mean length `70.55` vs `154.55` tokens).
- On `GSM8K-1319`, `E02` compresses generation length from `195.15` tokens (`E00`) down to `64.82–69.09` tokens and imposes rigid `<answer>` formatting (`99.62%`–`99.85%` vs `54.74%` Base) while losing `72.27%–76.99%` of Base's solved problems (`A10 = 735` forgotten vs `A01 = 23` gained on `s42`).
- Stage 2–4 boundary-aware Thinking diagnostics (`GSM8K-30`) provide converging evidence that mathematical knowledge is suppressed rather than wholly erased: with `enable_thinking=True, max_new_tokens=2048`, `E02` solves `90.0%` (`27/30`) inside any region, yet achieves only `20.0%` (`6/30`) final-region accuracy and `20.0%` protocol completeness because `70.0%` (`21/30`) prematurely emit `<answer>` inside unclosed `<think>` blocks.

![2x2 Learning-Forgetting Matrices](figures/fig06_learning_forgetting_matrices.png)
![Reasoning Style & Grounding Separation](figures/fig12_reasoning_style_behavior.png)

### Q3. Does frozen-teacher self-distillation (`E04`, `E04m`) mitigate general math forgetting on official test?
**Yes — substantially and consistently across all three seeds.**
- **GSM8K-1319**: `E04` (`lambda=0.80`) attains `73.54%` (`s42`), `73.16%` (`s43`), and `72.63%` (`s44`) — a 3-seed mean of **`73.11% ± 0.46 pp`**, recovering **`+52.46 ± 1.78 pp`** over `E02` (`McNemar p <= 2.49e-166` per seed) and preserving **`85.84% ± 0.20 pp`** of the exact items Base answered correctly (while gaining `28.15%–32.78%` of items Base missed, aided by improved `<answer>` compliance `86.88%–89.54%` vs Base `54.74%`).
- **Behaviorally**, `E04` suppresses `D2` DSL lock-in (`94.77%–95.90%` NL reasoning, `0.0%` valid DSL on `FinQA-1147`), keeping generation lengths (`151.3–159.8` tokens) and Base item retention (`FinQA R = 90.95%` vs `E02 78.63%`) close to `E00`, while transferring FinQA gain primarily through natural-language numerical accuracy rather than DSL syntax.
- `E04m` (`lambda = 0.6488`) behaves very similarly on official test (`72.25%` GSM8K, `57.02%` FinQA; `p = 0.259` and `p = 0.939` vs `E04_s42`).

![Training Loss Curves](figures/fig04_training_loss_curves.png)
![Checkpoint Epoch Trajectories](figures/fig05_checkpoint_trajectories.png)

### Q4. Does self-distillation satisfy the pre-registered `2.0 pp` FinQA non-inferiority margin vs. `E02`?
**No.** Across all confirmatory runs using the document-clustered one-sided 95% lower bound (`380` FinQA test documents, `10,000` bootstrap resamples):
- `E04_s42 - E02_s42`: `Delta = -4.80 pp`, 95% two-sided CI `[-7.97, -1.67] pp`, **one-sided 95% lower bound = `-7.48 pp`** (< `-2.00 pp`, **FAIL**).
- `E04_s43 - E02_s43`: `Delta = -2.79 pp`, 95% CI `[-6.08, +0.52] pp`, **LB = `-5.56 pp`** (**FAIL**).
- `E04_s44 - E02_s44`: `Delta = -2.88 pp`, 95% CI `[-6.03, +0.27] pp`, **LB = `-5.54 pp`** (**FAIL**).
- `E04m_s42 - E02_s42`: `Delta = -4.62 pp`, 95% CI `[-8.03, -1.17] pp`, **LB = `-7.48 pp`** (**FAIL**).

Fixed forward-KL self-distillation yields **`+9.39 pp`** over Base (`57.25%` vs `47.86%`) — capturing **`72.9%`** of `E02`'s FinQA gain (`+12.88 pp`) — while preventing **`93%`** of `E02`'s GSM8K drop (`-3.99 pp` vs `-56.46 pp`). However, the `~3.5 pp` FinQA gap relative to unconstrained `E02` places `E04` and `E02` at opposite ends of an empirical Pareto frontier rather than establishing domain non-inferiority.

![Multi-Seed Stability & Non-Inferiority](figures/fig03_multiseed_stability.png)
![Pareto Frontier: Dev vs Confirmatory](figures/fig07_pareto_frontier.png)

### Q5. How do low-LR SFT (`E03`) and LoRA interpolation (`E05`) perform on official test?
Neither lightweight baseline resolves the trade-off:
- **Low-LR SFT (`E03`, `lr=2.5e-5`)**: Scores `57.89%` on FinQA-1147 (`-3.75 pp` below `E02_s42`, `p = 1.01e-4`) and still collapses on GSM8K-1319 to **`21.68%`** (`-1.44 pp` vs `E02_s42`, `p = 0.240`), confirming Dev trajectories (`fig05`) that halving LR merely slows early degradation without halting DSL format lock-in (`100%` DSL attempt, `97.65%` valid parse).
- **LoRA Interpolation (`E05`, `gamma=0.75`)**: Scores `60.42%` on FinQA-1147 (close to `E02_s42`, `-1.22 pp`, `p = 0.198`) and only **`26.23%`** on GSM8K-1319 (`+3.11 pp` vs `E02_s42`, `p = 2.69e-3`, yet **`-47.31 pp`** below `E04_s42`, `p = 3.66e-146`). Even with `25%` scaled-back `DeltaW`, `E05` retains `100%` FinQA DSL attempts and catastrophic math forgetting, consistent with Dev's non-monotonic `gamma=0.50` valley (`43.0% / 42.67%`).

![KD Weight Ablation](figures/fig08_kd_weight_ablation.png)
![LoRA Interpolation Curve](figures/fig09_lora_interpolation.png)

### Q6. Why did Conflict-Aware Token-Level KD (`E04s`) fail relative to matched `E04m`? (Honest Negative Result)
In Stage 4C.1 (`72,123` D2 tokens, `stage4c_teacher_conflict.json`), teacher-forcing conditional surprise `c_t = -log p_T(y_t | x, y_<t)` concentrated heavily on **`dsl_operator` tokens (`mean c_t = 12.117`, `45.01%` exceeding the 75th percentile `1.07576`)** and `structure_marker` tokens (`4.614`), whereas `final_answer` tokens had low surprise (`0.746`, `5.63%` high-conflict).
- When `E04s` lowered KL weight (`lambda_t = 0.2`) at `c_t > 1.07576` tokens while keeping `lambda_t = 0.8` elsewhere (`sample-mean lambda = 0.648848`), it selectively removed distribution anchoring on the exact DSL syntax tokens separating `D2` from Base's natural language style.
- As a result, `E04s` (`||DeltaW||_F = 3.753`) adopted `E02`-like `100%` DSL format (`94.5%` valid parse) and suffered **`-40.67 pp`** GSM8K collapse on Dev (`38.00%` vs `78.67%` for matched uniform `E04m`, `McNemar p = 3.11e-15`), while failing to improve FinQA (`62.0%` vs `64.0%`, `p = 0.699`). Thus, relaxing forward KL where `c_t` is highest is empirically counter-productive for retention.

![Teacher Surprise Distribution](figures/fig10_teacher_surprise_distribution.png)
![E04s vs Matched E04m Comparison](figures/fig11_e04s_vs_e04m_matched.png)

### Q7. How reliable are the findings statistically, and what are the validity boundaries?
- **High Paired Statistical Power & Seed Stability**: On FinQA (`n=1,147`, `380` doc clusters) and GSM8K (`n=1,319`), `E04` vs `E02` yields `McNemar p <= 1.16e-166` across all three seeds on GSM8K, with cross-seed standard deviations under `0.5 pp` for `E04` (`0.39 pp` FinQA, `0.46 pp` GSM8K) and zero item/document leakage (`0` ID overlap, `0` doc overlap).
- **Dev Variance Caution**: `E04m`'s shift from `64.00%` (`FinQA-200` Dev) to `57.02%` (`FinQA-1147` Test) illustrates that 200-item Dev splits are too noisy (`±5–7 pp`) to reliably resolve `~2–4 pp` differences — validating our pre-test decision not to optimize `lambda` on Dev.
- **Validity Boundaries**: Conclusions apply strictly to `Qwen/Qwen3-1.7B` (`FP16` LoRA, Non-Thinking mode) under FinQA **Oracle Evidence** (`gold_inds`) and GSM8K non-thinking arithmetic; they do **not** claim general knowledge preservation beyond math or end-to-end full-document retrieval (`limitations.md`).

### Q8. What is the real single-T4 GPU & Compute Unit cost profile?
Across the entire V1.0 lifecycle (`Stage 0` through `Stage 5 Confirmatory`, including all failed/reclaimed sessions logged in [`compute_summary.csv`](file:///d:/FinReason/reports/final/compute_summary.csv)):
- **Free Colab Tesla T4 (`Stages 0–4A`)**: `8.59 GPU-hr` completed + `2.66 GPU-hr` failed/dropped = **`11.25 GPU-hr`** (`0.00 CU` paid).
- **Colab Pro Tesla T4 (`Stage 4B–Stage 5 Confirmatory`)**: `13.34 GPU-hr` completed + `2.42 GPU-hr` failed/partial = **`15.76 GPU-hr`**, consuming **`19.73 CU` out of `100.00 CU`** (`80.27 CU` unused; `Stage 4B+4C.2`: `3.71 CU`; `Stage 5 Train S43/44`: `1.81 CU`; `Stage 5 Eval 11 Models`: `~11.94 CU`; early WS/idle drops before foreground heartbeat hardening: `2.27 CU`).
- **Per-Run Economics on T4**: Training `1,000` `D2` examples for `2` epochs (`250` steps) costs **`~15.5–16.6 min` (`0.38–0.43 CU`)** for SFT (`E02`) and **`~20.0–21.3 min` (`0.48–0.52 CU`)** for KD (`E04`, `+28%` training wall time), with peak VRAM `4.09 GB` vs `4.81 GB` — demonstrating that frozen-teacher chunked FP32 self-distillation runs comfortably inside a `16 GB` T4 budget.

![GPU & CU Cost Breakdown](figures/fig13_gpu_cost_breakdown.png)
