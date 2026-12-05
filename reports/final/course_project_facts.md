# FinReason-Lab V1.0 — Course Project & Paper Fact Package (`course_project_facts.md`)

> **Purpose**: Single verified source of facts, formulas, configurations, separated Dev vs. Confirmatory tables, 3-seed statistics, non-inferiority outcomes, compute ledger totals, file paths, and verified references for course presentations and paper drafting.  
> **Frozen Protocol Hash**: `a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f` ([`v1_confirmatory_registry.json`](../../configs/v1_confirmatory_registry.json))

---

## 1. Core Research Questions & Hypotheses

- **Overarching Question**: Under a compact LLM (`Qwen/Qwen3-1.7B`, `enable_thinking=False`) and single-T4 GPU budget, how does financial supervised fine-tuning (`FinQA`, Oracle Evidence) affect both in-domain reasoning and general mathematical reasoning retention (`GSM8K`), and can frozen-initial-model self-distillation (`E04`) outperform ordinary SFT (`E02`), low-LR SFT (`E03`), and LoRA interpolation (`E05`) on the learning–retention frontier?
- **Sub-Questions**:
  - `RQ1`: How do answer-only (`D1`, `E01`) and program-derived reasoning (`D2`, `E02`) supervision compare on identical inputs?
  - `RQ2`: How does `D2` financial SFT alter general mathematical accuracy, output style, and `<think>` protocol behavior?
  - `RQ3`: Does fixed forward-KL self-distillation from the frozen initial checkpoint (`E04`, `lambda=0.80`) mitigate GSM8K degradation while retaining FinQA gains?
  - `RQ4 (Exploratory)`: Can token-level teacher-forcing surprise gating (`E04s`, `lambda_t in {0.2, 0.8}`) outperform matched fixed-weight distillation (`E04m`, `lambda=0.648848`)?
- **Pre-Registered Primary Decision Rules (`FinQA-1147` Non-Inferiority)**:
  - Domain non-inferiority criterion: one-sided 95% document-clustered bootstrap lower bound of $\mathrm{Acc}(\text{E04}) - \mathrm{Acc}(\text{E02})$ across `380` FinQA test documents $\ge -2.00\,\text{pp}$ (`margin = 0.02`).

---

## 2. Datasets, Splits, Revisions & Isolation Disclosure

| Dataset | Revision / Commit | Role & Split | N | Scope / Notes |
|---|---|---|---:|---|
| **FinQA** (`czyssrs/FinQA`, MIT) | `0f16e2867befa6840783e58be38c9efb9229d742` | Train Pool (`D1`/`D2` paired) | `1,000` | `820` docs; Oracle Evidence (`gold_inds`); `D1` `10,583` vs `D2` `72,123` sup tokens/ep |
| FinQA | same | Dev Exploratory | `200` | `151` docs; stratified calibration/screening (`FinQA-200`) |
| FinQA | same | RL Reserved (Unused in V1.0) | `300` | Isolated from SFT pool; reserved for deferred V2.0 |
| **FinQA** | same | **Official Confirmatory Test** | **`1,147`** | **`380` doc clusters**; **consumed 2026-12-04 (not blind for V2.0)** |
| **GSM8K** (`openai/gsm8k`, MIT) | `740312add88f781978c0658806c59bc2815b9866` | Dev Exploratory (from `train`) | `150` | Strictly sampled from `train` split (`GSM8K-150`); plus `500` replay pool |
| **GSM8K** | same | **Official Confirmatory Test (`test`)** | **`1,319`** | **Consumed 2026-12-04 (not blind for V2.0)** |
| **FINESSE-Bench** (`LimexAILab/FINESSE-Bench`, CC BY-NC 4.0) | `3ad5870a99a8598d2c8cae5746493adf9252da2a` | OOD Financial Dev | `30` | `5` objective MC subsets excluding `1,147` FinQA & `1,488` ConvFinQA (`FINESSE-30`) |
| **MMLU** (`cais/mmlu`, MIT) | `c30699e8356da336a370243923dbaf21066bb9fe` | Non-Finance Knowledge Dev | `50` | `5` non-finance subjects (`validation`, cond. log-likelihood + `25` `dev` few-shot) |

- **Isolation & Overlap Findings (`data_isolation_audit.json`, not blanket "zero leakage")**:
  - `0` overlapping item IDs across all FinQA (`train_1000`, `dev_200`, `test_1147`) and GSM8K (`dev_150`, `replay_500`, `test_1319`) splits.
  - `0` overlapping source document IDs (`doc_id`) across FinQA `train_1000` (`820` docs), `dev_200` (`151` docs), and `test_1147` (`380` docs).
  - Minor normalized question-text overlap across distinct companies in FinQA: `1` template (`"what percentage of the estimated purchase price is goodwill?"`) between `train_1000` and `test_1147`; `1` (`"what is the percent change in annual long-term debt maturities from 2018 to 2019?"`) between `dev_200` and `test_1147`; `7` across full raw FinQA `train` (`6,251`) vs `test_1147` (`0` in GSM8K).
  - **Pretraining Exposure Unknown**: FinQA (2021) and GSM8K (2021) predate `Qwen/Qwen3-1.7B`, so base-model pretraining contamination cannot be excluded.

---

## 3. Core Algorithmic Mathematical Formulations

Let $M = \{t : \text{shift\_label}_t \neq -100\}$ be the masked assistant target token positions (excluding system/user prompts, `<think>\n\n</think>\n\n` prefix, and padding), with causal shift `(logits[:, :-1], labels[:, 1:])`:

1. **LoRA Parameterization (`W0` Frozen)**:
   $$W = W_0 + \Delta W, \qquad \Delta W = \frac{\alpha}{r} B A \quad (r = 16,\; \alpha = 32,\; \text{dropout} = 0.0)$$
2. **Masked Cross-Entropy (`src/finreason_lab/losses.py`)**:
   $$\mathcal{L}_{\mathrm{CE}} = -\frac{1}{|M|} \sum_{t \in M} \log p_S(y_t \mid x, y_{<t})$$
3. **Frozen-Teacher Forward-KL Self-Distillation (`E04`, `E04b`, `E04m`)**:
   Using frozen initial checkpoint $W_0$ (`model.disable_adapter()`, `torch.no_grad()`) over identical valid assistant positions $M$, temperature $\tau = 1.0$, FP32 `512`-token chunks:
   $$\mathcal{L}_{\mathrm{KD}} = \frac{\tau^2}{|M|} \sum_{t \in M} \sum_{v \in \mathcal{V}} p_T(v \mid x, y_{<t}) \Big(\log p_T(v \mid x, y_{<t}) - \log p_S(v \mid x, y_{<t})\Big)$$
   $$\mathcal{L}_{\mathrm{total}} = (1 - \lambda)\,\mathcal{L}_{\mathrm{CE}} + \lambda\,\mathcal{L}_{\mathrm{KD}}$$
   (`E04`: $\lambda=0.80$; `E04b`: $\lambda=0.50$; `E04m`: $\lambda=0.648848429530859$).
4. **Conflict-Aware Token-Level Self-Distillation (`E04s`, Stage 4C.2)**:
   Detached teacher-forcing surprise $c_t = -\log p_T(y_t \mid x, y_{<t})$, frozen 75th percentile threshold $\tau_c = 1.07576$:
   $$\lambda_t = \begin{cases} 0.2 & c_t > 1.07576 \\ 0.8 & c_t \le 1.07576 \end{cases}, \qquad \mathcal{L}_{\mathrm{E04s}} = \frac{1}{|M|} \sum_{t \in M} \big[(1 - \lambda_t)\,\mathrm{CE}_t + \lambda_t\,\mathrm{KL}_t\big]$$
5. **LoRA Linear Interpolation (`E05`, `src/finreason_lab/distill.py`)**:
   $$W_\gamma = W_0 + \gamma\,\Delta W = W_0 + \frac{\alpha}{r}(\gamma B) A, \qquad \gamma \in \{0, 0.25, 0.50, 0.75, 1.0\}$$
   (scales only $B$ once so $\Delta W$ scales linearly by $\gamma$, avoiding $\gamma^2$ scaling errors).
6. **2×2 Learning–Retention & Aggregate Metrics (`src/finreason_lab/retention.py`)**:
   - Contingency counts vs. `E00`: $A_{11}$ (preserved), $A_{10}$ (forgotten), $A_{01}$ (gained), $A_{00}$ (both wrong).
   - **Per-Item Retention Rate**: $R = \frac{A_{11}}{A_{11}+A_{10}}$; **Gain Rate**: $G = \frac{A_{01}}{A_{01}+A_{00}}$; **Relative Accuracy**: $\frac{\mathrm{Acc}(M)}{\mathrm{Acc}(E00)}$; **Aggregate Loss-Recovery Ratio**: $\frac{\mathrm{Acc}(\mathrm{KD}) - \mathrm{Acc}(\mathrm{SFT})}{\mathrm{Acc}(\mathrm{Base}) - \mathrm{Acc}(\mathrm{SFT})}$.

---

## 4. Actual Frozen Training & Evaluation Configuration

- **Base Model**: `Qwen/Qwen3-1.7B` (commit `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), `enable_thinking=False`, `FP16` mixed precision on Tesla T4 (`16 GB` VRAM).
- **LoRA Target Modules**: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (`17,432,576` trainable params = `1.003%` of `1,738,007,552` total params).
- **Optimization**: AdamW (`weight_decay=0.0`, `max_grad_norm=1.0`), `lr=5e-5` (`E03`: `2.5e-5`), cosine decay with `warmup_ratio=0.05`, `max_seq_len=2048` (`0` truncated training examples), `micro_batch_size=1`, `grad_accum_steps=8`, `num_epochs=2` (`250` optimizer steps over `1,000` examples).
- **Confounders Explicitly Documented**:
  - `D1` (`E01`) vs `D2` (`E02/E03/E04*`): all `1,000/1,000` paired prompts share identical `PAIRED_USER_INSTRUCTION`; `D1` supervises **`10,583` tokens/epoch** vs **`72,123` tokens/epoch** for `D2` (`6.81×`).
  - FP16 `GradScaler` (`init_scale=65536.0`) skipped `1` optimizer step (`249/250` applied steps) in `E01 (s42)`, `E04 (s43)`, and `E04 (s44)`; remaining `8` runs applied `250/250`. All `11` runs verified `base_weights_frozen_verified=True` and `reload_max_logit_diff=0.0`.
- **Decoding Protocol**: Greedy (`do_sample=False, temperature=0.0`), `max_new_tokens=512` (Non-Thinking primary; `1024`/`2048` in Dev Thinking diagnostics), `batch_size=8`, `merge_and_unload()` verified (`1.684x–1.727x` speedup, `1.00` verdict agreement).

---

## 5. Independent Dev Exploratory vs. Official Confirmatory Results

### 5.1 Dev Exploratory Table (`FinQA-200`, `GSM8K-150`, `FINESSE-30`, `MMLU-50` — Strictly Exploratory)

| Model (`seed=42`) | FinQA-200 Sem (Strict) | GSM8K-150 Sem (Strict) | FINESSE-30 Sem | MMLU-50 (Match/50) | `\|\|\Delta W\|\|_F` |
|---|---:|---:|---:|---:|---:|
| `E00` Base | 55.5% (54.5%) | 83.33% (48.67%) | 33.33% | 66.0% (50) | 0.000 |
| `E01` D1 | 30.5% (30.5%) | 14.67% (14.67%) | 6.67% | 68.0% (47) | 2.466 |
| `E02` D2 | **65.0%** (65.0%) | 28.67% (28.67%) | 33.33% | 66.0% (46) | 3.900 |
| `E03` Low-LR (`2.5e-5`) | 60.5% (60.5%) | 30.00% (30.00%) | 33.33% | 64.0% (47) | 2.737 |
| `E05` (`g=0.25`) | 55.0% (29.0%) | 76.67% (62.00%) | — | — | 0.975 |
| `E05` (`g=0.50`) | 43.0% (43.0%) | 42.67% (38.67%) | — | — | 1.950 |
| `E05` (`g=0.75`) | 63.5% (63.5%) | 34.00% (34.00%) | — | — | 2.925 |
| `E04` Fixed KD (`lam=0.80`) | 60.0% (58.5%) | **84.00%** (74.00%) | 33.33% | 66.0% (50) | 3.077 |
| `E04b` Fixed KD (`lam=0.50`) | 61.0% (60.0%) | 76.00% (76.00%) | 36.67% | 64.0% (49) | 3.504 |
| `E04m` Matched KD (`0.6488`) | 64.0% (60.0%) | 78.67% (74.67%) | — | — | 3.347 |
| `E04s` Conflict-Aware KD | 62.0% (62.0%) | **38.00%** (38.00%) | — | — | 3.753 |

### 5.2 Official Confirmatory Test Table (`FinQA test n=1,147` & `GSM8K test n=1,319`)

| Model Key | Seed | FinQA-1147 Sem (Strict) | FinQA `R` / `G` | GSM8K-1319 Sem (Strict) | GSM8K `R` / `G` |
|---|---:|---:|---:|---:|---:|
| `E00` | — | 47.86% (46.03%) | — | **77.10%** (43.82%) | — |
| `E01_s42` | 42 | 33.91% (33.91%) | 45.54% / 23.24% | 12.05% (12.05%) | 13.67% / 6.62% |
| `E02_s42` | 42 | **61.64%** (61.64%) | 79.05% / 45.65% | 23.12% (23.12%) | 27.73% / 7.62% |
| `E02_s43` | 43 | 60.07% (60.07%) | 77.96% / 43.65% | 19.86% (19.86%) | 23.80% / 6.62% |
| `E02_s44` | 44 | 60.51% (60.51%) | 78.87% / 43.65% | 18.95% (18.95%) | 23.01% / 5.30% |
| `E03_s42` | 42 | 57.89% (57.89%) | 76.14% / 41.14% | 21.68% (21.68%) | 25.76% / 7.95% |
| `E05_g075_s42` | 42 | 60.42% (60.42%) | 79.42% / 42.98% | 26.23% (26.23%) | 30.78% / 10.93% |
| `E04m_s42` | 42 | 57.02% (53.44%) | 87.07% / 29.43% | 72.25% (68.39%) | 85.55% / 27.48% |
| `E04_s42` | 42 | 56.84% (54.66%) | 90.71% / 25.75% | **73.54%** (66.41%) | 85.64% / 32.78% |
| `E04_s43` | 43 | 57.28% (55.01%) | 91.26% / 26.09% | 73.16% (63.99%) | 86.04% / 29.80% |
| `E04_s44` | 44 | 57.63% (55.45%) | 90.89% / 27.09% | 72.63% (65.66%) | 85.84% / 28.15% |

---

## 6. Three-Seed Results (`42, 43, 44`, Unpooled Across Seeds)

- **`E02` (`D2` SFT)**: FinQA-1147 **`60.74% ± 0.81 pp`**; GSM8K-1319 **`20.65% ± 2.19 pp`** (per-item $R_{\text{GSM8K}} = 24.84\% \pm 2.53\,\text{pp}$).
- **`E04` (`lambda=0.80` Self-Distillation)**: FinQA-1147 **`57.25% ± 0.39 pp`** ($R_{\text{FinQA}} = 90.95\% \pm 0.28\,\text{pp}$); GSM8K-1319 **`73.11% ± 0.46 pp`** (**per-item $R_{\text{GSM8K}} = 85.84\% \pm 0.20\,\text{pp}$**).
- **Paired `E04 - E02` Across Seeds**:
  - FinQA-1147: **`-3.49 ± 1.13 pp`** (`-4.80`, `-2.79`, `-2.88 pp`).
  - GSM8K-1319: **`+52.46 ± 1.78 pp`** (`+50.42`, `+53.30`, `+53.68 pp`; all `McNemar p <= 2.49e-166`).
  - **Aggregate vs. Item-Level Distinction**: `E04` recovers **`92.9%`** of `E02`'s aggregate GSM8K loss vs `E00` ($52.464 / 56.457$), whereas per-item retention vs `E00` is **`85.84% ± 0.20 pp`** ($A_{11}/(A_{11}+A_{10})$).

---

## 7. Pre-Registered Non-Inferiority Test Results (`FinQA-1147`, Margin `2.00 pp`)

Document-clustered paired bootstrap (`380` docs, `10,000` resamples, one-sided 95% lower bound vs `-2.00 pp`):
- `E04_s42 vs E02_s42`: `Delta = -4.80 pp` (`CI [-7.97, -1.67] pp`), **1-sided 95% LB = `-7.48 pp`** (`p=2.01e-3`) -> **FAIL**.
- `E04_s43 vs E02_s43`: `Delta = -2.79 pp` (`CI [-6.08, +0.52] pp`), **1-sided 95% LB = `-5.56 pp`** (`p=8.29e-2`) -> **FAIL**.
- `E04_s44 vs E02_s44`: `Delta = -2.88 pp` (`CI [-6.03, +0.27] pp`), **1-sided 95% LB = `-5.54 pp`** (`p=6.49e-2`) -> **FAIL**.
- `E04m_s42 vs E02_s42`: `Delta = -4.62 pp` (`CI [-8.03, -1.17] pp`), **1-sided 95% LB = `-7.48 pp`** (`p=4.08e-3`) -> **FAIL**.

---

## 8. Core Compute & CU Ledger Data (`Tesla T4`, Single GPU)

- **Free Colab T4 (`Stages 0–4A`)**: `8.59 GPU-hr` completed + `2.66 GPU-hr` failed/dropped = **`11.25 GPU-hr`** (`0.00 CU`).
- **Colab Pro T4 (`Stage 4B–Stage 5`)**: `13.34 GPU-hr` completed + `2.42 GPU-hr` failed/partial = **`15.76 GPU-hr`**.
  - Account balance: `100.00 CU -> 80.27 CU` (**`19.73 CU` net used**, `80.27 CU` remaining).
  - Bucket breakdown: Stage 4B+4C.2 (`3.71 CU`) + Stage 5 Train (`1.81 CU`) + Stage 5 Clean Eval (`11.89 CU`, incl. `0.40 CU` implied on `eval_e01_s42`) + Stage 5 Failed/Partial (`2.32 CU` = `2.27` logged drops + `0.05` delayed settlement on `eval_e00_bc43be`) = **`19.73 CU`** (`0.00 CU` residual; direct row deltas prior to the `0.05 CU` delayed settlement = `19.68 CU`).
- **Training Cost per Run (T4)**: `E02` `~15.5–16.6 min` (`0.38–0.43 CU`, `4.09 GB` VRAM); `E04` `~20.0–21.3 min` (`0.48–0.52 CU`, `4.81 GB` VRAM).

---

## 9. Reasoning Behavior & Mechanism Diagnostics

- **6-Class Output Style Shift (`FinQA-1147`, `evaluate_reasoning_style_comparable`)**:
  - `E00`: `99.91%` NL Reasoning (`0.0%` DSL attempt, `nl_number_overlap = 77.42%`).
  - `E01`: `100.0%` Answer-Only (`10.52` mean tokens).
  - `E02 (s42/43/44)`: `100.0%` DSL attempt (`44.29%–45.16%` Valid DSL, `54.14%–54.84%` Mixed DSL, `99.04%–99.13%` parse rate, `63.20%–65.23%` execution accuracy on parsed programs, `97.27%–97.80%` DSL operand grounding; `~70` mean tokens).
  - `E04 (s42/43/44)`: `94.77%–95.90%` NL Reasoning, `0.0%` Valid DSL (`4.10%–5.23%` DSL attempt; `nl_number_overlap = 74.62%–75.06%`, `~152` mean tokens).
  -*(DSL operand grounding and NL number overlap are kept strictly separated metrics.)*
- **Task 1.1 Dev Execution Faithfulness (`E02` Dev-200)**: `32/200` (`16.0%`, or `24.6%` of semantic-correct answers) had right final answers despite arithmetic step discrepancies (e.g., `ETFC/2011/page_82.pdf-2`: `divide(1751.2, 1934.2)` claimed `0.89999` vs true `0.90539`).
- **Task 1.4 / Stage 4 Boundary-Aware Thinking Diagnostics (`GSM8K-30`)**:
  - Under `enable_thinking=True, max_new_tokens=2048`: `E00` achieves `93.33%` (`28/30`) final-region & `93.33%` protocol-complete; **`E02` achieves `90.0%` (`27/30`) `any-region` accuracy but only `20.0%` (`6/30`) normal `final-region` accuracy after `</think>`** (`20.0%` protocol-complete; `70.0%` placed `<answer>` inside unclosed `<think>`). At `1024` tokens (`GSM8K-30_Think`), `E04` preserves `86.67%` final-region (`90.0%` any-region, `86.67%` protocol-complete) vs `E02` `20.0%` final-region (`73.33%` any-region).
- **Stage 4B Conditioned FinQA-50 (`4×3`)**: Under `P1_nl_math`, `E02` still attempts DSL on `100%` of items (`0%` NL), whereas `E04` produces `88%` NL.
- **Stage 4C.1 Teacher-Forcing Surprise (`72,123` tokens)**: `dsl_operator` (`8.27%` of tokens) has `mean c_t = 12.117` (`p_T = 53.6%`), vs `final_answer` `mean c_t = 0.746` (`p_T = 93.6%`).

---

## 10. `E04s` Single-Seed Dev Negative Result

- Compared at identical expected sample-mean distillation strength (`lambda = 0.648848`) on single-seed (`seed=42`) Dev:
  - `E04s` (`lambda_t = 0.2` if `c_t > 1.07576` else `0.8`): FinQA-200 **`62.0%`** (`100%` DSL attempt, `94.5%` valid parse, `0.0%` NL), GSM8K-150 **`38.00%`**.
  - `E04m` (`lambda = 0.648848` fixed): FinQA-200 **`64.0%`** (`81.5%` NL, `0.0%` valid DSL), GSM8K-150 **`78.67%`**.
  - Difference (`E04m - E04s`): GSM8K-150 **`+40.67 pp`** (`95% CI [+32.00, +49.33] pp`, `McNemar p = 3.11e-15`), FinQA-200 `+2.00 pp` (`p = 0.699`).
- **Mechanism & Scope**: Because `45.01%` of `dsl_operator` tokens exceeded `c_t = 1.07576`, `E04s` selectively lowered regularization on DSL syntax, co-occurring with DSL format lock-in (`||DeltaW||_F = 3.753`). Scoped strictly to this single-seed `Qwen3-1.7B` Dev test.

---

## 11. Contributions & Limitations

- **Contributions**:
  1. Controlled 3-seed confirmation on full `FinQA-1147` (`380` clusters) + `GSM8K-1319` isolating off-policy `D2` SFT vs. `D1`, low-LR (`E03`), LoRA interpolation (`E05`), and frozen-teacher forward-KL self-distillation (`E04`, `E04m`).
  2. Behavioral & boundary-aware Thinking diagnostics linking Non-Thinking GSM8K drops and `<think>` protocol failure to DSL/short-answer format shift as a candidate mechanism.
  3. Transparent negative result (`E04s` vs matched `E04m` at identical average KL strength) + complete `27.01 GPU-hr` (`19.73 CU`) single-T4 engineering reproducibility package.
- **Key Limitations** (full list in [`limitations.md`](limitations.md)): Single `1.7B` model; Oracle Evidence (`gold_inds`); GSM8K arithmetic != all general capabilities; `6.81×` D1/D2 supervised token confound; causal isolation of format vs weights unverified; `E04` fails `-2.00 pp` FinQA non-inferiority; `1`–`7` normalized template overlaps in FinQA & unknown pretraining contamination; FinQA/GSM8K official test sets now consumed for V1.0.

---

## 12. Traceability Map: Claims to Raw Repository Paths

| Fact / Claim | Source Artifact Path |
|---|---|
| Frozen confirmatory protocol & revisions | [`configs/v1_confirmatory_registry.json`](../../configs/v1_confirmatory_registry.json) |
| Confirmatory stats, CIs, non-inferiority, 3-seed & ID audit | [`reports/final/final_confirmatory_results.json`](final_confirmatory_results.json) |
| Tidy confirmatory & dev experiment summary CSV | [`reports/final/final_experiment_summary.csv`](final_experiment_summary.csv) |
| Reconciled compute buckets & CU summary | [`reports/final/compute_summary.csv`](compute_summary.csv) & [`reports/stage0/compute_ledger.csv`](../stage0/compute_ledger.csv) |
| Per-item official confirmatory outputs (`11` models) | `experiments/v1_confirmatory/<model>/{finqa_test_1147.json,gsm8k_test_1319.json}` |
| Training hyperparameters, token counts, step skips, SHA-256 | `experiments/<run>/run_metadata.json` & `experiments/<run>/training_log.jsonl` |
| Data isolation & normalized-overlap audit | [`reports/final/data_isolation_audit.json`](data_isolation_audit.json) |
| FinQA DSL program faithfulness audit (Task 1.1) | [`reports/stage2_3/task1_program_faithfulness.json`](../stage2_3/task1_program_faithfulness.json) |
| Boundary-aware Thinking & Task 1.4 mechanism (`90% any` vs `20% final`) | [`reports/stage4/p0_protocol_audit.json`](../stage4/p0_protocol_audit.json) |
| Stage 4C.1 `72,123`-token teacher surprise stats | [`reports/stage4/stage4c_teacher_conflict.json`](../stage4/stage4c_teacher_conflict.json) |
| Stage 4C.2 `E04s` vs matched `E04m` negative result | [`reports/stage4c2/stage4c2_summary.json`](../stage4c2/stage4c2_summary.json) & [`reports/stage4c2/e04s_weight_distribution.json`](../stage4c2/e04s_weight_distribution.json) |
| Loss & interpolation implementations | [`src/finreason_lab/losses.py`](../../src/finreason_lab/losses.py) & [`src/finreason_lab/distill.py`](../../src/finreason_lab/distill.py) |
| V1.0 test consumption log & V2.0 directions | [`docs/future_work_v2.md`](../../docs/future_work_v2.md) |

---

## 13. Verified Academic & Technical References

All external citations below were directly verified in [`docs/research_plan_v1_final.md`](../../docs/research_plan_v1_final.md), [`reports/stage0/paper_reproduction_mapping.md`](../stage0/paper_reproduction_mapping.md), and [`reports/stage4c2/stage4c2_report.md`](../stage4c2/stage4c2_report.md):

1. **FinQA**: Chen, Z., Chen, W., Smiley, C., Shah, S., Borova, I., Langdon, D., Moussa, R., Beane, M., Huang, T.-H., Routledge, B., & Wang, W. Y. (2021). *FinQA: A Dataset of Numerical Reasoning over Financial Data*. EMNLP 2021 ([arXiv:2109.00122](https://arxiv.org/abs/2109.00122)).
2. **GSM8K**: Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). *Training Verifiers to Solve Math Word Problems* ([openai/grade-school-math](https://github.com/openai/grade-school-math)).
3. **LoRA**: Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)).
4. **WiSE-FT**: Wortsman, M., Ilharco, G., Kim, J. W., Li, M., Kornblith, S., Roelofs, R., Gontijo-Lopes, R., Hajishirzi, H., Farhadi, A., Namkoong, H., & Schmidt, L. (2022). *Robust Fine-Tuning of Zero-Shot Models*. CVPR 2022 ([arXiv:2109.01903](https://arxiv.org/abs/2109.01903)).
5. **Qwen3-1.7B**: Qwen Team (2025). *Qwen3-1.7B Model Card* ([HuggingFace Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)).
6. **ODA-Fin**: *ODA-Fin: Open-Data Arena Financial Reasoning SFT & RL* (2026.03, [arXiv:2603.07223](https://arxiv.org/abs/2603.07223)).
7. **Kaplan et al. (Distribution Regularization / Forward-KL)**: *Why Fine-Tuning Encourages Hallucinations and How to Fix It* (2026.04, [arXiv:2604.15574](https://arxiv.org/abs/2604.15574)).
8. **Data-Centric Post-Training for Financial Reasoning (Paper 3)**: Fixed-weight self-distillation ($\lambda=0.8, \tau=1.0$, FP32 `512`-token chunking), WiSE-FT merge, and FINESSE-Bench subset (2026.09, [arXiv:2609.10113](https://arxiv.org/abs/2609.10113)).
9. **EAFT**: Diao et al. (2026). *Entropy-Adaptive Fine-Tuning: Resolving Confident Conflicts to Mitigate Forgetting*.
10. **SDFT**: Shenfeld et al. (2026). *Self-Distillation Enables Continual Learning*.
