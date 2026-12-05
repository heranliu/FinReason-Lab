# FinReason-Lab V1.0 — Final Research Report

> **Project**: *Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning* (`Qwen/Qwen3-1.7B`, FP16 LoRA `r=16, alpha=32`)  
> **Protocol Lock**: [`v1_confirmatory_registry.json`](../../configs/v1_confirmatory_registry.json) (`sha256 = a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`)  
> **Machine-Readable Outputs**: [`final_confirmatory_results.json`](final_confirmatory_results.json), [`final_experiment_summary.csv`](final_experiment_summary.csv), [`compute_summary.csv`](compute_summary.csv)  
> **Companion Reports**: [`statistical_analysis.md`](statistical_analysis.md), [`limitations.md`](limitations.md), [`reproducibility_report.md`](reproducibility_report.md), [`course_project_facts.md`](course_project_facts.md), [`future_work_v2.md`](../../docs/future_work_v2.md)

---

## Executive Summary

FinReason-Lab V1.0 investigates the trade-off between **financial numerical reasoning acquisition** (`FinQA`, Oracle Evidence setting) and **general mathematical reasoning retention** (`GSM8K`) when post-training a compact instruction model (`Qwen/Qwen3-1.7B`, `enable_thinking=False`) under single-T4 GPU budgets.

Across three paired random seeds (`42, 43, 44`) on the complete official confirmatory test sets (**FinQA `test n=1,147`** across `380` document clusters; **GSM8K `main/test n=1,319`**):
1. **Program-derived reasoning SFT (`E02`, `D2` format)** raises FinQA accuracy from **`47.86%`** (`E00` Base) to **`60.74% ± 0.81 pp`** (`+12.88 pp`), whereas **answer-only SFT (`E01`, `D1` format)** drops to **`33.91%`** (`-13.95 pp`, `p = 1.55e-14`) on FinQA and **`12.05%`** on GSM8K. Because `D2` supplies `6.81×` more supervised tokens per epoch than `D1` (`72,123` vs `10,583`, with `250` vs `249` applied steps under identical `PAIRED_USER_INSTRUCTION` prompts), this gain reflects the combined `D2` trace format and higher supervision token volume rather than reasoning structure alone.
2. **Severe Behavioral Shift on Non-Thinking GSM8K**: `E02` reduces GSM8K accuracy from **`77.10%`** (`E00`) to **`20.65% ± 2.19 pp`** (`-56.46 pp`; per-item retention `R = 24.84% ± 2.53 pp`). Empirically, this degradation strongly co-occurs with a sharp output-style shift (`100%` FinQA DSL attempts, shortened GSM8K responses from `195.2` to `64.8–69.1` tokens) and `<think>` protocol disruption in Stage 2–4 diagnostics (`GSM8K-30` Thinking-2048: `90.0%` **any-region** accuracy vs `20.0%` **final-region** accuracy after `</think>`), indicating **output format/protocol lock-in as a plausible candidate mechanism** rather than isolated causal proof of erased knowledge.
3. **Fixed Frozen-Teacher Forward-KL Self-Distillation (`E04`, `0.2 L_CE + 0.8 L_KD(Teacher || Student)`)** recovers **`92.9%` of `E02`'s aggregate GSM8K accuracy loss** relative to `E00` (`+52.46 pp` over `E02` to **`73.11% ± 0.46 pp`**; `McNemar p <= 2.49e-166`) and preserves **`85.84% ± 0.20 pp`** of the exact items `E00` solved (`R`), while gaining **`+9.39 pp`** over Base on FinQA (`57.25% ± 0.39 pp`, `R_FinQA = 90.95%`).
4. **Pre-Registered Non-Inferiority Verdict (`-2.00 pp` Margin)**: `E04` **failed the pre-registered `2.0 pp` FinQA non-inferiority test** against `E02` across every seed (`-4.80 pp` s42, `-2.79 pp` s43, `-2.88 pp` s44; one-sided 95% lower bounds `-7.48`, `-5.56`, `-5.54 pp`, all `< -2.00 pp`), as did matched `E04m` (`lambda = 0.6488`, `57.02%` FinQA / `72.25%` GSM8K, `LB = -7.48 pp`). Fixed-weight self-distillation therefore forms an **empirical Pareto trade-off**, not non-inferiority.
5. **Cheap Regularizers (`E03`, `E05`) & Single-Seed Dev Negative Result (`E04s`)**: Halving LR (`E03`, `21.68%` GSM8K) and LoRA interpolation (`E05`, `gamma=0.75`, `26.23%` GSM8K) remain far below `E04` on official test. Token-level surprise gating (`E04s`) stands as an **honest negative result on our single-seed (`seed=42`) `Qwen3-1.7B` Dev setup** (`38.00%` Dev GSM8K vs `78.67%` matched `E04m`, `p = 3.11e-15`), without claiming cross-model or cross-seed generality.
6. **Compute Cost**: Executed completely on `16 GB` Tesla T4 GPUs using `11.25 GPU-hr` on Free Colab T4 (`$0`) and `15.76 GPU-hr` on Colab Pro T4 (`19.73 / 100.00 CU` net account usage, `80.27 CU` unused; `19.68 CU` direct ledger rows + `0.05 CU` delayed settlement).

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
On `FinQA-1147`, training on identical `1,000` paired examples and identical `PAIRED_USER_INSTRUCTION` prompts with **answer-only supervision (`E01`)** degrades performance sharply relative to both Base (`E00`) and process supervision (`E02`):
- `E01` drops **`-13.95 pp`** below `E00` (`33.91%` vs `47.86%`, `p = 1.55e-14`), forgetting **`54.46%`** of FinQA items that Base solved correctly (`A10 = 299` vs `A01 = 139`).
- `E02` (`D2`, deterministic DSL execution chains) gains **`+13.78 pp`** over Base (`61.64%`, `p = 6.25e-16`) and exceeds `E01` by **`+27.72 pp`** (`p = 3.74e-57`).
- **Supervision Confounders & Interpretation**: `D1` and `D2` match example count (`1,000`), item order, and prompt instruction (`1,000/1,000` identical `PAIRED_USER_INSTRUCTION`; note legacy `USER_INSTRUCTION_D1/D2` constants in `data.py` & `v1_confirmatory_registry.json` were unused in the manifests), **not supervised token count**: `D2` contains `72,123` supervised tokens per epoch versus `10,583` for `D1` (`6.81×` ratio), and `E01` skipped `1` optimizer step (`249/250`) under FP16 GradScaler backoff vs `0` skips for `E02`. Thus, the `+27.72 pp` gap reflects the joint bundle of intermediate DSL reasoning traces, target verbosity (`10.52` vs `70.55` mean FinQA tokens), and `6.81×` supervised token budget, rather than reasoning structure isolated under equal token compute. (See also Task 1.1 Dev diagnostics showing `32/200` `E02` outputs had right answers despite flawed steps, e.g., `ETFC/2011/page_82.pdf-2`.)

### Q2. How does financial SFT alter general mathematical reasoning behavior?
`E02` lowers `GSM8K-1319` Non-Thinking semantic accuracy from `77.10%` (`E00`) to `20.65% ± 2.19 pp` (`-56.46 pp`; `s42: 23.12%`, `s43: 19.86%`, `s44: 18.95%`). Rather than claiming proven parameter erasure, multi-task diagnostics establish **strong behavioral associations consistent with an output-style and protocol lock-in candidate mechanism**:
- On `FinQA-1147`, `E02` shifts from `99.91%` natural language (`E00`) to `100.0%` DSL attempts (`44.73%` valid DSL + `54.49%` mixed DSL, mean tokens `70.55` vs `154.55`).
- On `GSM8K-1319`, `E02` compresses output length from `195.15` tokens (`E00`) to `64.82–69.09` tokens with rigid `<answer>` compliance (`99.62%–99.85%` vs `54.74%` Base), losing `72.27%–76.99%` of Base-correct items (`A10 = 735` forgotten vs `A01 = 23` gained on `s42`).
- **Stage 2–4 Boundary-Aware Thinking Diagnostics (`GSM8K-30`, `enable_thinking=True, max_new_tokens=2048`)**: `E02` still achieves **`90.0%` (`27/30`) `any-region` semantic accuracy**, yet **`final-region` accuracy after `</think>` drops to only `20.0%` (`6/30`)** (`20.0%` protocol completeness; `70.0%` emitted `<answer>` inside unclosed `<think>` blocks). This co-occurrence points toward format/stopping-protocol disruption rather than pure mathematical knowledge destruction, though formal causal isolation between weight drift and format lock-in remains for future work.

![2x2 Learning-Forgetting Matrices](figures/fig06_learning_forgetting_matrices.png)
![Reasoning Style & Grounding Separation](figures/fig12_reasoning_style_behavior.png)

### Q3. Does frozen-teacher self-distillation (`E04`, `E04m`) mitigate general math forgetting on official test?
**Yes — substantially and consistently across all three seeds.**
- **GSM8K-1319**: `E04` (`lambda=0.80`) attains `73.54%` (`s42`), `73.16%` (`s43`), and `72.63%` (`s44`) — a 3-seed mean of **`73.11% ± 0.46 pp`**. Compared to `E02` (`20.65%`), `E04` gains **`+52.46 ± 1.78 pp`** (`McNemar p <= 2.49e-166` per seed), representing an **aggregate accuracy-loss recovery ratio of `92.9%`** ($52.464 / 56.457$). Separately, at the item level relative to `E00` (`1,017` items solved by Base), `E04` achieves a **per-item mathematical retention rate $R = 85.84\% \pm 0.20\,\text{pp}$** (`A11 = 871–875`, `A10 = 142–146`), offset in aggregate accuracy by `A01 = 85–99` newly correct answers alongside higher `<answer>` compliance (`86.88%–89.54%` vs `E00` `54.74%`).
- **Output Behavior**: `E04` keeps FinQA-1147 outputs predominantly natural language (`94.77%–95.90%` NL, `0.0%` valid DSL) with generation lengths (`151.3–159.8` tokens) close to Base (`154.55`), preserving `90.95%` of `E00`'s FinQA-correct items (`R_FinQA`).
- `E04m` (`lambda = 0.6488`) matches `E04_s42` closely on official test (`72.25%` GSM8K, `57.02%` FinQA; `p = 0.259` and `p = 0.939`).

![Training Loss Curves](figures/fig04_training_loss_curves.png)
![Checkpoint Epoch Trajectories](figures/fig05_checkpoint_trajectories.png)

### Q4. Does self-distillation satisfy the pre-registered `2.0 pp` FinQA non-inferiority margin vs. `E02`?
**No — it failed the pre-registered `2.0 pp` FinQA non-inferiority test.** Across all confirmatory comparisons using the document-clustered one-sided 95% lower bound (`380` FinQA test documents, `10,000` bootstrap resamples):
- `E04_s42 - E02_s42`: `Delta = -4.80 pp`, 95% two-sided CI `[-7.97, -1.67] pp`, **one-sided 95% lower bound = `-7.48 pp`** (< `-2.00 pp`, **FAIL**).
- `E04_s43 - E02_s43`: `Delta = -2.79 pp`, 95% CI `[-6.08, +0.52] pp`, **LB = `-5.56 pp`** (**FAIL**).
- `E04_s44 - E02_s44`: `Delta = -2.88 pp`, 95% CI `[-6.03, +0.27] pp`, **LB = `-5.54 pp`** (**FAIL**).
- `E04m_s42 - E02_s42`: `Delta = -4.62 pp`, 95% CI `[-8.03, -1.17] pp`, **LB = `-7.48 pp`** (**FAIL**).

`E04` gains `+9.39 pp` over Base (`57.25%` vs `47.86%`), capturing `72.9%` of `E02`'s financial gain (`+12.88 pp`), while avoiding most of `E02`'s math drop. Because the `~3.5 pp` FinQA gap fails the `-2.00 pp` threshold, `E04` and `E02` define an empirical Pareto frontier trade-off rather than FinQA non-inferiority.

![Multi-Seed Stability & Non-Inferiority](figures/fig03_multiseed_stability.png)
![Pareto Frontier: Dev vs Confirmatory](figures/fig07_pareto_frontier.png)

### Q5. How do low-LR SFT (`E03`) and LoRA interpolation (`E05`) perform on official test?
- **Low-LR SFT (`E03`, `lr=2.5e-5`)**: Scores `57.89%` on FinQA-1147 (`-3.75 pp` vs `E02_s42`, `p = 1.01e-4`) and still drops to **`21.68%`** on GSM8K-1319 (`-1.44 pp` vs `E02_s42`, `p = 0.240`), confirming Dev observations (`fig05`) that halving LR still accompanies `100%` FinQA DSL attempts and severe math loss.
- **LoRA Interpolation (`E05`, `gamma=0.75`)**: Scores `60.42%` on FinQA-1147 (`-1.22 pp` vs `E02_s42`, `p = 0.198`) and only **`26.23%`** on GSM8K-1319 (`+3.11 pp` vs `E02_s42`, `p = 2.69e-3`, yet **`-47.31 pp`** below `E04_s42`, `p = 3.66e-146`), also retaining `100%` FinQA DSL attempts (`fig09`).

![KD Weight Ablation](figures/fig08_kd_weight_ablation.png)
![LoRA Interpolation Curve](figures/fig09_lora_interpolation.png)

### Q6. Why did Conflict-Aware Token-Level KD (`E04s`) fail relative to matched `E04m`? (Single-Seed Dev Negative Result)
In Stage 4C.1 (`72,123` D2 tokens), teacher-forcing conditional surprise `c_t = -log p_T(y_t | x, y_<t)` concentrated on **`dsl_operator` tokens (`mean c_t = 12.117`, `45.01% > 1.07576`)** and `structure_marker` tokens (`4.614`), versus `0.746` (`5.63% > 1.07576`) on `final_answer`. When `E04s` lowered KL weight (`lambda_t = 0.2`) at `c_t > 1.07576` while keeping `0.8` elsewhere (`sample-mean lambda = 0.648848`), it preferentially relaxed distribution regularization on DSL syntax operators, coinciding with `100%` DSL attempts (`94.5%` valid parse) and a **`-40.67 pp`** Dev GSM8K drop (`38.00%` vs `78.67%` matched `E04m`, `p = 3.11e-15`) without improving FinQA (`62.0%` vs `64.0%`, `p = 0.699`).
> **Scope Boundary**: This establishes an honest negative result **for the specific `{0.2, 0.8}` threshold rule on our single-seed (`seed=42`) `Qwen3-1.7B` Dev setup (`FinQA-200 / GSM8K-150`)** — not a claim that adaptive distillation universally fails across other models, seeds, or gating designs.

![Teacher Surprise Distribution](figures/fig10_teacher_surprise_distribution.png)
![E04s vs Matched E04m Comparison](figures/fig11_e04s_vs_e04m_matched.png)

### Q7. How reliable are the findings statistically, and what are the validity boundaries?
- **Paired Power & Sample Consistency**: On `FinQA-1147` (`380` doc clusters) and `GSM8K-1319`, `id_integrity_audit` confirmed zero duplicate IDs and exact canonical manifest alignment across all `11` confirmatory runs. `E04` exhibits sub-`0.5 pp` cross-seed SD (`0.39 pp` FinQA, `0.46 pp` GSM8K) and `McNemar p <= 1.16e-166` vs `E02` on GSM8K across all `3` seeds.
- **Data Isolation Nuance**: Splits have `0` shared sample IDs and `0` shared FinQA document IDs (`820 / 151 / 380`), alongside **`1`** normalized question template overlap (`train_1000` vs `test_1147`), **`1`** (`dev_200` vs `test_1147`), and **`7`** (`raw_train` vs `test_1147`; `0` in GSM8K); upstream **pretraining exposure of 2021 FinQA/GSM8K in `Qwen3-1.7B` is unknown** ([limitations.md](limitations.md)).
- **Dev Calibration Variance**: `E04m`'s shift from `64.00%` (`FinQA-200`) to `57.02%` (`FinQA-1147`) confirms that 200-item Dev slices carry `~±5–7 pp` noise, validating our choice not to tune `lambda` on Dev or unseal test before locking all configs.

### Q8. What is the real single-T4 GPU & Compute Unit cost profile?
Across the full V1.0 lifecycle ([`compute_summary.csv`](compute_summary.csv)):
- **Free Colab Tesla T4 (`Stages 0–4A`)**: `8.59 GPU-hr` completed + `2.66 GPU-hr` failed/dropped = **`11.25 GPU-hr`** (`0.00 CU`).
- **Colab Pro Tesla T4 (`Stage 4B–Stage 5 Confirmatory`)**: `13.34 GPU-hr` completed + `2.42 GPU-hr` failed/partial = **`15.76 GPU-hr`**.
  - **Exact CU Reconciliation (`19.68` vs. `19.73 CU`)**: `colab usage` balance dropped from `100.00 CU` to `80.27 CU`, giving **`19.73 CU` net consumed**. Direct ledger row deltas sum to **`19.68 CU`** (`3.71` Stage 4B+4C.2 + `1.81` Stage 5 training + `14.16` Stage 5 eval including `0.40 CU` implied on `eval_e01_s42` from `82.26 -> 81.86`), and the exact **`0.05 CU` difference** corresponds to delayed billing settlement observed immediately after failed run `eval_e00_bc43be` (`cu_after=95.64 -> next pre_run=95.59`), yielding `11.89 CU` clean Stage 5 evaluation + `2.32 CU` Stage 5 drops/partial/settled = **`19.73 CU` (`0.00 CU` residual)**.
- **Per-Run Economics on T4**: Training `1,000` `D2` examples (`2` epochs, `250` steps) takes `~15.5–16.6 min` (`0.38–0.43 CU`, `4.09 GB` VRAM) for `E02` and `~20.0–21.3 min` (`0.48–0.52 CU`, `4.81 GB` VRAM) for `E04`.

![GPU & CU Cost Breakdown](figures/fig13_gpu_cost_breakdown.png)
