# FinReason-Lab V1.0 — Statistical Analysis Report

> **Protocol Lock**: Computed strictly under frozen protocol [`v1_confirmatory_registry.json`](../../configs/v1_confirmatory_registry.json) (`sha256 = a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`). Machine-readable source: [`final_confirmatory_results.json`](final_confirmatory_results.json).
> **Strict Split Separation**: Official confirmatory test results (`FinQA test n=1,147`, `GSM8K test n=1,319`) and Dev exploratory results (`FinQA-200`, `GSM8K-150`, `FINESSE-30`, `MMLU-50`) are reported in completely separate tables and are never pooled.
> **ID Uniqueness & Set Consistency**: Automated checks in [`scripts/build_v1_final_artifacts.py`](../../scripts/build_v1_final_artifacts.py) (`id_integrity_audit.all_checks_passed = true`) verified zero duplicate sample IDs and exact 1-to-1 sample ID set equivalence across all `11` confirmatory models (`1,147` unique FinQA IDs across `380` doc clusters; `1,319` unique GSM8K IDs) and all `11` Dev runs (`200` / `150` unique IDs).

---

## 1. Statistical Methodology

1. **Primary Accuracy Estimators**: Dual `Strict Accuracy` (requires `<answer>...</answer>` tag compliance) and `Semantic Accuracy` (primary confirmatory endpoint per frozen protocol, allowing standardized fallback extraction such as `\boxed{...}` on `E00`/`E04` natural-language outputs). Both are reported side by side.
2. **Uncertainty & Resampling (`10,000` iterations, `seed=42`)**:
   - **FinQA Official Test (`n=1,147`)**: **Document-clustered paired bootstrap** resampling the **`380` distinct `doc_id` clusters** with replacement so multiple questions from the same company/page are not treated as independent observations (`paired_bootstrap_ci(..., cluster_ids=doc_ids)`).
   - **GSM8K Official Test (`n=1,319`)**: **Item-paired bootstrap** resampling all `1,319` independent problem pairs with replacement (`paired_bootstrap_ci(..., cluster_ids=None)`).
   - **Discordant-Pairs Significance**: Exact two-sided **McNemar binomial test** (`scipy.stats.binomtest(min(n10, n01), n10 + n01, 0.5)`) on item pairs where Model A and Model B disagree (`n10`, `n01`).
3. **2×2 Learning–Forgetting Contingency Metrics (`compute_learning_retention`)**:
   - For each trained model `M` compared paired against Base `E00`:
     - `A11` = Preserved (`E00=1, M=1`), `A10` = Forgotten (`E00=1, M=0`), `A01` = Gained (`E00=0, M=1`), `A00` = Both Wrong (`E00=0, M=0`).
     - **Per-Item Retention Rate**: $R = A_{11} / (A_{11} + A_{10})$ (strictly distinct from Relative Accuracy Ratio $\mathrm{Acc}(M)/\mathrm{Acc}(E00)$ and from Aggregate Accuracy-Loss Recovery Ratio $[\mathrm{Acc}(\text{KD}) - \mathrm{Acc}(\text{SFT})] / [\mathrm{Acc}(\text{Base}) - \mathrm{Acc}(\text{SFT})]$).
     - **New Capability Gain Rate**: $G = A_{01} / (A_{01} + A_{00})$.
     - **Behavioral Degradation Rate**: $F = 1 - R$.
4. **FinQA Non-Inferiority Test (`non_inferiority_bootstrap_test`)**:
   - **Null Hypothesis**: $H_0: \mathrm{Acc}(\text{KD}) - \mathrm{Acc}(\text{SFT}) < -0.02$ (`margin = 2.0 pp`).
   - **Decision Criterion**: One-sided 95% document-clustered bootstrap lower bound (`alpha = 0.05`, 5th percentile of `10,000` cluster resamples) must satisfy $\mathrm{LB}_{95\%,\text{one-sided}} \ge -0.0200$.
5. **Multi-Seed Aggregation Policy (`seeds = 42, 43, 44`)**:
   - Evaluated **separately per seed** and summarized via `mean` and sample standard deviation `SD` (`ddof=1`, `n=3` seeds).
   - Repeated evaluations of identical `FinQA-1147` / `GSM8K-1319` test items across seeds are **NEVER pooled** into a pseudo-`3N` sample.

---

## 2. Official Confirmatory Test Results (`FinQA-1147` & `GSM8K-1319`)

### 2.1 Per-Model Official Performance Summary

| Model Key | Method | Seed | FinQA-1147 Sem (n/1147) | FinQA Strict | FinQA Fmt / Trunc | FinQA `R` / `G` vs `E00` | FinQA Rel. Acc | GSM8K-1319 Sem (n/1319) | GSM8K Strict | GSM8K Fmt / Trunc | GSM8K `R` / `G` vs `E00` | GSM8K Rel. Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` | Base (`Qwen3-1.7B`) | — | **47.86%** (549) | 46.03% | 71.58% / 1.13% | — | 1.000x | **77.10%** (1017) | 43.82% | 54.74% / 1.29% | — | 1.000x |
| `E01_s42` | D1 Answer-Only SFT | 42 | 33.91% (389) | 33.91% | 100.00% / 0.00% | 45.54% / 23.24% | 0.709x | 12.05% (159) | 12.05% | 99.85% / 0.00% | 13.67% / 6.62% | 0.156x |
| `E02_s42` | D2 Reasoning SFT | 42 | **61.64%** (707) | 61.64% | 100.00% / 0.00% | 79.05% / 45.65% | 1.288x | 23.12% (305) | 23.12% | 99.62% / 0.30% | 27.73% / 7.62% | 0.300x |
| `E02_s43` | D2 Reasoning SFT | 43 | 60.07% (689) | 60.07% | 99.91% / 0.00% | 77.96% / 43.65% | 1.255x | 19.86% (262) | 19.86% | 99.77% / 0.15% | 23.80% / 6.62% | 0.258x |
| `E02_s44` | D2 Reasoning SFT | 44 | 60.51% (694) | 60.51% | 100.00% / 0.00% | 78.87% / 43.65% | 1.264x | 18.95% (250) | 18.95% | 99.85% / 0.15% | 23.01% / 5.30% | 0.246x |
| `E03_s42` | D2 Low-LR (`2.5e-5`) | 42 | 57.89% (664) | 57.89% | 99.74% / 0.17% | 76.14% / 41.14% | 1.210x | 21.68% (286) | 21.68% | 99.24% / 0.30% | 25.76% / 7.95% | 0.281x |
| `E04_s42` | Fixed KD (`lambda=0.80`) | 42 | 56.84% (652) | 54.66% | 82.21% / 0.09% | **90.71%** / 25.75% | 1.188x | **73.54%** (970) | 66.41% | 89.54% / 0.76% | 85.64% / 32.78% | 0.954x |
| `E04_s43` | Fixed KD (`lambda=0.80`) | 43 | 57.28% (657) | 55.01% | 81.26% / 0.17% | **91.26%** / 26.09% | 1.197x | **73.16%** (965) | 63.99% | 86.88% / 0.53% | **86.04%** / 29.80% | 0.949x |
| `E04_s44` | Fixed KD (`lambda=0.80`) | 44 | 57.63% (661) | 55.45% | 81.69% / 0.26% | 90.89% / 27.09% | 1.204x | **72.63%** (958) | 65.66% | 89.39% / 0.53% | 85.84% / 28.15% | 0.942x |
| `E04m_s42` | Matched KD (`0.6488`) | 42 | 57.02% (654) | 53.44% | 82.39% / 0.26% | 87.07% / 29.43% | 1.191x | 72.25% (953) | **68.39%** | 93.18% / 0.53% | 85.55% / 27.48% | 0.937x |
| `E05_g075_s42` | LoRA Interp (`g=0.75`) | 42 | 60.42% (693) | 60.42% | 99.83% / 0.00% | 79.42% / 42.98% | 1.262x | 26.23% (346) | 26.23% | 99.17% / 0.61% | 30.78% / 10.93% | 0.340x |

---

## 3. Multi-Seed Stability (`Seeds 42, 43, 44`, No Pooling)

| Group | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD (`ddof=1`) | Min – Max |
|---|---|---:|---:|---:|---:|---:|---:|
| **`E02` (D2 SFT)** | FinQA-1147 Sem | 61.64% | 60.07% | 60.51% | **60.74%** | 0.81 pp | 60.07% – 61.64% |
| `E02` (D2 SFT) | GSM8K-1319 Sem | 23.12% | 19.86% | 18.95% | **20.65%** | 2.19 pp | 18.95% – 23.12% |
| `E02` (D2 SFT) | FinQA `R` / `G` | 79.05% / 45.65% | 77.96% / 43.65% | 78.87% / 43.65% | **78.63% / 44.31%** | 0.59 / 1.16 pp | — |
| `E02` (D2 SFT) | GSM8K `R` | 27.73% | 23.80% | 23.01% | **24.84%** | 2.53 pp | 23.01% – 27.73% |
| **`E04` (KD `0.80`)** | FinQA-1147 Sem | 56.84% | 57.28% | 57.63% | **57.25%** | 0.39 pp | 56.84% – 57.63% |
| `E04` (KD `0.80`) | FinQA-1147 Strict | 54.66% | 55.01% | 55.45% | **55.04%** | 0.39 pp | 54.66% – 55.45% |
| `E04` (KD `0.80`) | GSM8K-1319 Sem | 73.54% | 73.16% | 72.63% | **73.11%** | 0.46 pp | 72.63% – 73.54% |
| `E04` (KD `0.80`) | GSM8K-1319 Strict | 66.41% | 63.99% | 65.66% | **65.35%** | 1.24 pp | 63.99% – 66.41% |
| `E04` (KD `0.80`) | FinQA `R` / `G` | 90.71% / 25.75% | 91.26% / 26.09% | 90.89% / 27.09% | **90.95% / 26.31%** | 0.28 / 0.70 pp | — |
| `E04` (KD `0.80`) | GSM8K `R` (vs `E00`) | 85.64% | 86.04% | 85.84% | **85.84%** | 0.20 pp | 85.64% – 86.04% |
| **Paired `E04 - E02`** | FinQA-1147 `Delta` | -4.80 pp | -2.79 pp | -2.88 pp | **-3.49 pp** | 1.13 pp | -4.80 – -2.79 pp |
| **Paired `E04 - E02`** | GSM8K-1319 `Delta` | +50.42 pp | +53.30 pp | +53.68 pp | **+52.46 pp** | 1.78 pp | +50.42 – +53.68 pp |

**Metric Distinction (`92.9%` vs. `85.84%`)**:
- **Aggregate accuracy-loss recovery ratio**: $52.464\,\text{pp} / 56.457\,\text{pp} = \mathbf{92.9\%}$ of `E02`'s aggregate GSM8K accuracy drop relative to `E00` (`77.10% -> 20.65%` vs `77.10% -> 73.11%`).
- **Per-item mathematical retention rate**: $R = A_{11}/(A_{11}+A_{10}) = \mathbf{85.84\% \pm 0.20\,\text{pp}}$ across the `1,017` GSM8K test problems that `E00` answered correctly (with `14.16%` of Base-correct items still missed by `E04` and compensated in aggregate accuracy by `A01 = 85–99` newly solved problems where `E04` complied with `<answer>` formatting).

---

## 4. FinQA-1147 Non-Inferiority Tests (`Margin = 2.0 pp`, Threshold `>= -2.00 pp`)

Computed independently per seed across `380` FinQA test document clusters (`10,000` bootstrap resamples, `seed=42`):

| Comparison (Target vs Reference) | Point Diff (`Delta`) | Two-Sided 95% CI | One-Sided 95% Lower Bound | Threshold | Margin Passed? | Exact McNemar `p` | Discordant (`A10 / A01`) |
|---|---:|---:|---:|---:|---|---:|---:|
| `E04_s42` vs `E02_s42` | `-4.80 pp` | `[-7.97, -1.67] pp` | **`-7.48 pp`** | `-2.00 pp` | **FAIL (`False`)** | `2.01e-03` | `181 / 126` |
| `E04_s43` vs `E02_s43` | `-2.79 pp` | `[-6.08, +0.52] pp` | **`-5.56 pp`** | `-2.00 pp` | **FAIL (`False`)** | `8.29e-02` | `176 / 144` |
| `E04_s44` vs `E02_s44` | `-2.88 pp` | `[-6.03, +0.27] pp` | **`-5.54 pp`** | `-2.00 pp` | **FAIL (`False`)** | `6.49e-02` | `167 / 134` |
| `E04m_s42` vs `E02_s42` | `-4.62 pp` | `[-8.03, -1.17] pp` | **`-7.48 pp`** | `-2.00 pp` | **FAIL (`False`)** | `4.08e-03` | `191 / 138` |

**Interpretation**: Across all three paired seeds (`42, 43, 44`) and matched-weight `E04m`, the one-sided 95% lower bound lies strictly below `-2.00 pp` (`-5.54 pp` to `-7.48 pp`). While Seeds 43 and 44 do not reach two-sided `p < 0.05` on FinQA alone (`p = 0.0829` and `p = 0.0649`), non-significance does **not** establish equivalence; self-distillation (`E04`, `E04m`) **failed the pre-registered `2.0 pp` FinQA non-inferiority test** against `E02`.

---

## 5. Complete Paired Hypothesis Tests & 2×2 Contingency Counts

### 5.1 FinQA Official Test (`n = 1,147`, `380` Document Clusters)

| Pair (`B` vs `A`) | `Delta (B - A)` | 95% Doc-Clustered CI | McNemar `p` | `A11` | `A10` | `A01` | `A00` | `R = A11/(A11+A10)` | `G = A01/(A01+A00)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01_s42` vs `E00` | `-13.95 pp` | `[-17.78, -10.11] pp` | `1.55e-14` | 250 | 299 | 139 | 459 | 45.54% | 23.24% |
| `E02_s42` vs `E00` | `+13.78 pp` | `[+10.31, +17.22] pp` | `6.25e-16` | 434 | 115 | 273 | 325 | 79.05% | 45.65% |
| `E03_s42` vs `E00` | `+10.03 pp` | `[+6.53, +13.47] pp` | `3.29e-09` | 418 | 131 | 246 | 352 | 76.14% | 41.14% |
| `E04_s42` vs `E00` | `+8.98 pp` | `[+6.37, +11.57] pp` | `3.27e-13` | 498 | 51 | 154 | 444 | **90.71%** | 25.75% |
| `E04m_s42` vs `E00` | `+9.15 pp` | `[+6.30, +11.98] pp` | `1.82e-11` | 478 | 71 | 176 | 422 | 87.07% | 29.43% |
| `E05_g075_s42` vs `E00` | `+12.55 pp` | `[+9.04, +15.92] pp` | `5.06e-14` | 436 | 113 | 257 | 341 | 79.42% | 42.98% |
| `E01_s42` vs `E02_s42` | `-27.72 pp` | `[-31.08, -24.37] pp` | `3.74e-57` | 328 | 379 | 61 | 379 | 46.39% | 13.86% |
| `E03_s42` vs `E02_s42` | `-3.75 pp` | `[-5.70, -1.80] pp` | `1.01e-04` | 626 | 81 | 38 | 402 | 88.54% | 8.64% |
| `E05_g075_s42` vs `E02_s42` | `-1.22 pp` | `[-2.94, +0.52] pp` | `1.98e-01` | 649 | 58 | 44 | 396 | 91.80% | 10.00% |
| `E04m_s42` vs `E04_s42` | `+0.17 pp` | `[-2.30, +2.61] pp` | `9.39e-01` | 569 | 83 | 85 | 410 | 87.27% | 17.17% |
| `E05_g075_s42` vs `E04_s42` | `+3.57 pp` | `[+0.43, +6.78] pp` | `2.14e-02` | 521 | 131 | 172 | 323 | 79.91% | 34.75% |

### 5.2 GSM8K Official Test (`n = 1,319`, Item-Paired)

| Pair (`B` vs `A`) | `Delta (B - A)` | 95% Item-Paired CI | McNemar `p` | `A11` | `A10` | `A01` | `A00` | `R = A11/(A11+A10)` | `G = A01/(A01+A00)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01_s42` vs `E00` | `-65.05 pp` | `[-67.78, -62.24] pp` | `3.74e-230` | 139 | 878 | 20 | 282 | 13.67% | 6.62% |
| `E02_s42` vs `E00` | `-53.98 pp` | `[-56.86, -51.10] pp` | `6.42e-185` | 282 | 735 | 23 | 279 | 27.73% | 7.62% |
| `E03_s42` vs `E00` | `-55.42 pp` | `[-58.30, -52.46] pp` | `1.83e-189` | 262 | 755 | 24 | 278 | 25.76% | 7.95% |
| `E04_s42` vs `E00` | `-3.56 pp` | `[-5.91, -1.21] pp` | `3.21e-03` | 871 | 146 | 99 | 203 | 85.64% | 32.78% |
| `E04m_s42` vs `E00` | `-4.85 pp` | `[-7.05, -2.58] pp` | `2.93e-05` | 870 | 147 | 83 | 219 | 85.55% | 27.48% |
| `E05_g075_s42` vs `E00` | `-50.87 pp` | `[-53.83, -47.84] pp` | `6.83e-165` | 313 | 704 | 33 | 269 | 30.78% | 10.93% |
| `E04_s42` vs `E02_s42` | **`+50.42 pp`** | `[+47.46, +53.37] pp` | `2.49e-166` | 276 | 29 | 694 | 320 | 90.49% | 68.44% |
| `E04_s43` vs `E02_s43` | **`+53.30 pp`** | `[+50.34, +56.18] pp` | `3.39e-184` | 241 | 21 | 724 | 333 | 91.98% | 68.50% |
| `E04_s44` vs `E02_s44` | **`+53.68 pp`** | `[+50.87, +56.48] pp` | `1.16e-190` | 234 | 16 | 724 | 345 | 93.60% | 67.73% |
| `E04m_s42` vs `E02_s42` | `+49.13 pp` | `[+46.17, +52.16] pp` | `3.93e-154` | 266 | 39 | 687 | 327 | 87.21% | 67.75% |
| `E04m_s42` vs `E04_s42` | `-1.29 pp` | `[-3.41, +0.83] pp` | `2.59e-01` | 861 | 109 | 92 | 257 | 88.76% | 26.36% |
| `E01_s42` vs `E02_s42` | `-11.07 pp` | `[-13.57, -8.57] pp` | `2.77e-17` | 79 | 226 | 80 | 934 | 25.90% | 7.89% |
| `E03_s42` vs `E02_s42` | `-1.44 pp` | `[-3.71, +0.83] pp` | `2.40e-01` | 178 | 127 | 108 | 906 | 58.36% | 10.65% |
| `E05_g075_s42` vs `E02_s42` | `+3.11 pp` | `[+1.14, +5.08] pp` | `2.69e-03` | 236 | 69 | 110 | 904 | 77.38% | 10.85% |
| `E05_g075_s42` vs `E04_s42` | `-47.31 pp` | `[-50.34, -44.28] pp` | `3.66e-146` | 305 | 665 | 41 | 308 | 31.44% | 11.75% |

---

## 6. Dev Exploratory Reference & Calibration Check (`Dev-200 / GSM8K-150`)

Comparing Dev exploratory calibration (`n=200 / 150`) against the full Official Test (`n=1,147 / 1,319`) highlights finite-sample Dev variance:
- `E04m` (`lambda = 0.6488`) scored `64.00%` on FinQA-200 Dev (`-1.00 pp` vs `E02`), outperforming `E04` (`60.00%`) by `+4.00 pp` (`95% CI [-0.50, +8.72] pp`). On the full FinQA-1147 test set, however, `E04m` (`57.02%`) and `E04_s42` (`56.84%`) are statistically indistinguishable (`+0.17 pp`, `95% CI [-2.30, +2.61] pp`, McNemar `p=0.939`), and both trail `E02_s42` (`61.64%`) by nearly `5 pp`.
- `E04s` (Conflict-Aware KD, Stage 4C.2 single-seed `seed=42` Dev negative result): Dev FinQA-200 `62.00%`, Dev GSM8K-150 `38.00%` (`-40.67 pp` vs matched `E04m` `78.67%`, `p=3.11e-15`), motivating its exclusion prior to test unsealing.
- All Dev exploratory metrics (including `FINESSE-30`, `MMLU-50`, and boundary-aware `Thinking-50/30`) are preserved cleanly under `dev_exploratory` in [`final_confirmatory_results.json`](final_confirmatory_results.json) and `split_type = dev_exploratory` in [`final_experiment_summary.csv`](final_experiment_summary.csv).
