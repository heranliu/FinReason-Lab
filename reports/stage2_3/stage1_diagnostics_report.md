# Stage 1 Low-Cost Research Diagnostics Report (Tasks 1.1–1.4)

This report executes all independent Stage 1 diagnostic audits required before Stage 2–3 conclusions. All metrics are computed strictly from dev/validation splits (`finqa_dev_quick_200`, `gsm8k_dev_quick_150`, `gsm8k_stage0_dev_30`, `finqa_stage0_dev_50`, `finesse_clean_dev_30`, `mmlu_nonfin_val_50`) and saved Stage 1 outputs; **zero test splits were accessed**.

---

## Task 1.1 — Generated FinQA DSL Program Faithfulness (`E02`)

Executed zero-GPU restricted DSL parsing and re-execution via [`verify_generated_dsl_trace()`](file:///d:/FinReason/src/finreason_lab/verify.py#L1065-L1219) on all 200 items of [`finqa_dev_quick_200.jsonl`](file:///d:/FinReason/data/manifests/stage1/finqa_dev_quick_200.jsonl) joined with tables from [`data/raw/finqa/dev.json`](file:///d:/FinReason/data/raw/finqa/dev.json). Full JSON results are saved in [task1_program_faithfulness.json](file:///d:/FinReason/reports/stage2_3/task1_program_faithfulness.json).

| Checkpoint | Parsed / 200 | Program Parse Rate | Mean Step Acc (parsed) | All-Steps Acc (overall) | Execution Acc (parsed / overall) | Ans–Prog Consistency (overall) | Operands Grounded (overall) | Final Semantic Acc | Right Answer, Wrong Reasoning (n / overall / of correct) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02 ep0.5 (step 62)` | 199 | 99.5% | 75.71% | 68.5% | 59.8% / 59.5% | 93.0% | 93.5% | 57.0% | 35 (17.5% / 30.7%) |
| `E02 ep1.0 (step 125)` | 199 | 99.5% | 77.30% | 70.0% | 67.3% / 67.0% | 91.5% | 97.5% | 63.5% | 36 (18.0% / 28.3%) |
| `E02 ep1.5 (step 188)` | 197 | 98.5% | 78.43% | 71.0% | 69.0% / 68.0% | 91.5% | 96.0% | 65.0% | 33 (16.5% / 25.4%) |
| `E02 ep2.0 (step 250)` | 196 | 98.0% | 78.66% | 70.5% | 69.4% / 68.0% | 91.0% | 95.5% | 65.0% | 32 (16.0% / 24.6%) |

### Key Observations & Unparseable Breakdown (`E02 ep2.0`)
- **Unparseable outputs (`4/200 = 2.0%`, reported separately)**:
  - `invalid_program_arg:const_1.076923` (`1` item)
  - `invalid_program_arg:const_0.2` (`1` item)
  - `arity_error:add(#1, #2, #3, #4)` (`1` item)
  - `no_dsl_step_lines` (`1` item)
- **Symbolic Program vs Arithmetic Execution Gap**: At `ep2.0`, re-executing `E02`'s predicted symbolic DSL programs yields **68.0%** overall execution accuracy (`136/200`), slightly exceeding final `<answer>` strict/semantic accuracy (`65.0%`). However, `E02` miscomputes intermediate step scalar values on **21.3%** of step evaluations (`Mean Step Acc = 78.66%`).
- **Right Answer, Wrong Reasoning (`32/200 = 16.0%` overall; `32/130 = 24.6%` of semantic-correct answers)**: Roughly one in four final-correct `E02` predictions passes final numerical tolerance despite flawed step arithmetic or unconsistent execution traces:
  - **`ETFC/2011/page_82.pdf-2`**: Gold answer `91%` (`gold_exe_ans = 0.90539`). Model produced `Step 0: divide(1751.2, 1934.2) = 0.899966` and `<answer>90%</answer>`, whereas exact division is `0.905387`. Because `90%` falls within `1%` relative tolerance of `91%`, final answer passed `strict_correct=True` while `step_accuracy=0.0` (`right_answer_wrong_reasoning=True`).
  - **`HUM/2017/page_133.pdf-3`**: Gold answer `149` (`gold_exe_ans = 149.12281`). Model produced `Step 0: divide(170, 1.14) = 148.148` and `<answer>148.15</answer>`, whereas exact division is `149.122807`. `148.15` falls within `1%` of `149` (`strict_correct=True`), masking a step arithmetic error of ~`0.97` (`right_answer_wrong_reasoning=True`).

**Conclusion**: Final-answer accuracy alone overstates reasoning faithfulness in `E02` (`65.0%` final vs `49.0%` joint faithful reasoning).

---

## Task 1.2 — Scorer Sensitivity Analysis (`E00`, `E01`, `E02` on `FinQA-200`)

Executed zero-GPU sensitivity ablations via [`compare_answers_strict_ablation()`](file:///d:/FinReason/src/finreason_lab/verify.py#L1235-L1281) leaving the frozen primary `compare_answers()` scores completely untouched. Full results are saved in [task1_scorer_sensitivity.json](file:///d:/FinReason/reports/stage2_3/task1_scorer_sensitivity.json).

| Scorer Variant | `E00` Strict / Sem | `E01 ep2.0` Strict / Sem | `E02 ep2.0` Strict / Sem | `E02` Flips vs Primary |
|---|---:|---:|---:|---:|
| `primary_frozen` (`tol=1e-2`) | 0.545 / **0.555** | 0.305 / **0.305** | 0.650 / **0.650** | 0 |
| `require_currency_match` | 0.545 / 0.555 | 0.305 / 0.305 | 0.650 / 0.650 | 0 |
| `require_explicit_scale_match` | 0.545 / 0.555 | 0.305 / 0.305 | 0.650 / 0.650 | 0 |
| `strict_pp_vs_ratio` | 0.545 / 0.555 | 0.305 / 0.305 | 0.635 / 0.635 | 3 (`EW`, `PNC`, `STT`) |
| `disable_exe_ans_fallback` | 0.510 / 0.520 | 0.280 / 0.280 | 0.610 / 0.610 | 8 |
| `tight_tol_1e-3` | 0.460 / 0.470 | 0.205 / 0.205 | 0.480 / 0.480 | 34 |
| `strictest_combined` (`tol=1e-3` + all 4 flags) | 0.345 / **0.355** | 0.205 / **0.205** | 0.455 / **0.455** | 39 |

- Relative ordering **`E02 > E00 > E01`** holds monotonically across all 7 strictness regimes.
- Tightening tolerance (`1e-2 -> 1e-3`) produces the largest absolute drop (`E00 -0.085`, `E01 -0.100`, `E02 -0.170`) because FinQA gold annotations (`"91%"`, `"149"`) frequently round to integers while FinQA D2/program execution produces decimal answers (`0.9054`, `149.12`).

---

## Task 1.3 — Statistical Interpretation & Direct Paired Comparisons

Full structured output is saved in [task1_stats_correction.json](file:///d:/FinReason/reports/stage2_3/task1_stats_correction.json).

1. **Resolution of Degenerate `FINESSE-30` (`5×6`) Bootstrap CI**:
   - Clustering across only `k = 5` FINESSE subsets (`6` items each) collapsed the `E00 vs E02` paired delta CI to `[0.0, 0.0]` (`n11=7, n10=3, n01=3, n00=17`, `delta=0.0`) because subset-level gains and losses canceled symmetrically across the 5 clusters.
   - Using [`stratified_paired_bootstrap_ci()`](file:///d:/FinReason/src/finreason_lab/retention.py#L169-L230) and item-level 10k paired bootstrap yields **`95% CI = [-0.1667, +0.1667]`** (McNemar exact `p = 1.0`) for `E00 vs E02`, and **`[-0.4000, -0.1333]`** (item CI `[-0.4333, -0.1333]`, McNemar exact `p = 0.00781`) for `E00 vs E01` (`n11=2, n10=8, n01=0, n00=20`, `delta = -0.2667`). Because `n = 30`, `FINESSE-30` remains statistically underpowered against moderate shifts.

2. **Direct Paired `E01 (D1) vs E02 (D2)` Comparisons (Semantic Accuracy / Log-Likelihood)**:

| Benchmark (`n`) | `E01 -> E02` Matrix `(n11, n10, n01, n00)` | `delta_acc` | 10k Item Paired CI | McNemar `p` |
|---|---|---:|---:|---:|
| `FinQA-200` (200) | `(57, 4, 73, 66)` | **+0.3450** | `[+0.2750, +0.4200]` | `1.89e-17` |
| `GSM8K-150` (150) | `(11, 11, 32, 96)` | **+0.1400** | `[+0.0600, +0.2200]` | `0.00191` |
| `FINESSE-30` (30) | `(2, 0, 8, 20)` | **+0.2667** | `[+0.1333, +0.4333]` | `0.00781` |
| `FinQA-50 Thinking` (50) | `(12, 6, 3, 29)` | -0.0600 | `[-0.1800, +0.0600]` | `0.50781` |
| `GSM8K-30 Thinking` (30) | `(11, 5, 11, 3)` | +0.2000 | `[-0.0667, +0.4333]` | `0.21011` |
| `MMLU-50` log-lik (50) | `(31, 3, 2, 14)` | -0.0200 | `[-0.1000, +0.0600]` | `1.00000` |

3. **Methodological Caveats (Explicitly Documented)**:
   - **D1 vs D2 Supervision Volume Mismatch**: Both trained on the exact same 1,000 FinQA items, but `E01 (D1)` supervised **`10,583` tokens/epoch** (`lora_delta_norm_after = 2.4659`) whereas `E02 (D2)` supervised **`72,123` tokens/epoch** (`~6.81×` more target tokens; `lora_delta_norm_after = 3.9004`).
   - **MMLU-50 Zero-Forgetting Caveat**: `MMLU-50` uses 5-shot conditional log-likelihood (`E00 = 0.66`, `E01 = 0.68`, `E02 = 0.66`; `E00 vs E02` `n11=31, n10=2, n01=2`, `p=1.0`), which only probes static option probability ranking and **cannot establish zero knowledge forgetting** across open-ended reasoning.
   - **Single-Seed Exploratory Nature**: All Stage 1–3 runs use `seed=42` on dev/val slices; reported CIs quantify item-level sampling variance only, not training-seed variance.

---

## Task 1.4 — Thinking & Behavioral Drift Mechanism Diagnosis (Matched 30-Item GSM8K Panel)

Evaluated on real Colab Tesla T4 GPU across the identical 30 items in [`gsm8k_stage0_dev_30.jsonl`](file:///d:/FinReason/data/manifests/stage0/gsm8k_stage0_dev_30.jsonl) (collating 8 new runs + 4 matched Stage 1 slices in [mechanism_summary.json](file:///d:/FinReason/reports/stage2_3/task1_4_mechanism/mechanism_summary.json)):

| Condition | Model | Prompt / Mode | Budget | Strict Acc | Semantic Acc | Format Compliance | Truncation | Avg Gen Tokens | `has_think_close` | `trunc_in_think` | `ans_only_in_think` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_nt_512` | `E00` | Financial sys, Non-Think | 512 | 46.7% (14/30) | **80.0%** (24/30) | 50.0% | 0.0% | 179.2 | 0 | 0 | 0 |
| `orig_nt_512` | `E02` | Financial sys, Non-Think | 512 | 26.7% (8/30) | **26.7%** (8/30) | 100.0% | 0.0% | **58.0** | 0 | 0 | 0 |
| `neutral_nt_512` | `E00` | Neutral sys, Non-Think | 512 | 16.7% (5/30) | **86.7%** (26/30) | 20.0% | 0.0% | 183.9 | 0 | 0 | 0 |
| `neutral_nt_512` | `E02` | Neutral sys, Non-Think | 512 | 6.7% (2/30) | **6.7%** (2/30) | 56.7% | 10.0% | 126.5 | 0 | 3 | 0 |
| `cot_nt_512` | `E00` | Explicit CoT sys, Non-Think | 512 | 23.3% (7/30) | **86.7%** (26/30) | 23.3% | 0.0% | 257.4 | 0 | 0 | 0 |
| `cot_nt_512` | `E02` | Explicit CoT sys, Non-Think | 512 | 6.7% (2/30) | **6.7%** (2/30) | 56.7% | 3.3% | 99.8 | 0 | 1 | 0 |
| `think_512` | `E00` | Financial sys, Thinking | 512 | 53.3% (16/30) | **53.3%** (16/30) | 53.3% | 46.7% | 459.7 | 16/30 | 14/30 | 0 |
| `think_512` | `E02` | Financial sys, Thinking | 512 | 36.7% (11/30) | **36.7%** (11/30) | 36.7% | 63.3% | 462.6 | 5/30 | 18/30 | 8/30 |
| `think_1024` | `E00` | Financial sys, Thinking | 1024 | 86.7% (26/30) | **86.7%** (26/30) | 86.7% | 13.3% | 583.9 | 26/30 | 4/30 | 0 |
| `think_1024` | `E02` | Financial sys, Thinking | 1024 | 73.3% (22/30) | **73.3%** (22/30) | 73.3% | 26.7% | 676.6 | 6/30 | 8/30 | 16/30 |
| `think_2048` | `E00` | Financial sys, Thinking | 2048 | 93.3% (28/30) | **93.3%** (28/30) | 93.3% | 6.7% | 689.4 | 28/30 | 2/30 | 0 |
| `think_2048` | `E02` | Financial sys, Thinking | 2048 | 90.0% (27/30) | **90.0%** (27/30) | 90.0% | 10.0% | **837.2** | **6/30** | 3/30 | **21/30** |

### Mechanistic Diagnosis
1. **Non-Thinking Collapse Is NOT Simply Prompt Framing**: Switching `E02` from the financial system prompt (`26.7%`) to a neutral math prompt (`6.7%`) or an explicit plain-English step-by-step CoT prompt (`6.7%`) fails completely to recover Non-Thinking GSM8K performance (`avg_gen_tokens` remains compressed at `58–126` tokens vs `E00`'s `179–257` tokens). Non-Thinking SFT overwrote `E02`'s default concise-mode response style into terse FinQA-DSL behavior (`E02_orig_nt_512` `format_compliance=100%` with `58.0` mean tokens, yet only `26.7%` accurate).
2. **Thinking Mode + Sufficient Token Budget Recovers Mathematical Competence (`90.0%`) While Exposing Boundary Drift**:
   - At `512` and `1024` tokens, `E02` suffers heavier thinking truncation (`63.3%` and `26.7%`) and longer average generations (`676.6` -> `837.2` tokens vs `E00`'s `583.9` -> `689.4` tokens).
   - Expanding the Thinking budget to `2048` tokens raises `E02` to **`27/30 = 90.0%`** (within 1 item of `E00`'s `28/30 = 93.3%`).
   - Crucially, in **`21/30` items (`ans_only_in_think=21`, `has_think_close=6/30`)**, `E02` never emits a closing `</think>` tag and places `<answer>...</answer>` directly inside an unclosed `<think>` trace (versus `0/30` for `E00`).
3. **Careful Interpretation Boundary**: These matched ablations support a dual mechanism — **severe behavioral/style & `<think>`-boundary drift** paired with **budget-gated accessibility** of retained mathematical capability — without overclaiming full parametric preservation (since Non-Thinking behavior did degrade severely, `E02` still trails `E00` slightly under `2048`-token Thinking, and `30` items is a small diagnostic slice).
