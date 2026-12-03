# FinReason-Lab Stage 4 Report & Decision Gate

> **Scope**: Strict dev/validation splits only (`test.json` / confirmatory sets remain completely untouched). All `E04b`, Stage 4B, and Stage 4C.1 artifacts run on verified Tesla T4 GPUs with frozen `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`).

---

## 1. P0 Protocol & Report Corrections (`0 GPU`)

Full audit saved in [p0_protocol_correction_report.md](file:///d:/FinReason/reports/stage4/p0_protocol_correction_report.md) and [p0_protocol_audit.json](file:///d:/FinReason/reports/stage4/p0_protocol_audit.json) (`protocol_version = stage4_p0_v1`; all Stage 0–3 raw JSONs preserved unchanged):

- **Boundary-Aware Thinking Scoring (`score_thinking_boundary_aware`)**: Separates inside-`<think>` answer correctness from after-`</think>` final-region correctness (`False` if `</think>` is unclosed). On `Task14 E02 Think-2048`, `90.0%` contained the right answer somewhere, **but `70.0%` was trapped inside unclosed `<think>` and only `20.0%` completed `</think>` cleanly**, whereas **`E04 GSM8K-30 Think` achieved `90.0%` `</think>` closure and `86.7%` protocol-complete final-region accuracy**.
- **Comparable NL-vs-DSL Evaluation (`evaluate_reasoning_style_comparable`)**: Marks DSL structural metrics (`dsl_step_accuracy`, `dsl_execution_accuracy`) as `N/A` on NL-CoT and answer-only traces rather than penalizing them as reasoning failures (`E02`: `97.0%` DSL share; `E03`: `98.0%` DSL; `E04`: `0.0%` DSL / `100.0%` NL-CoT).
- **Stage 2–3 Report Wording Fixes**: Updated [stage2_3_summary.md](file:///d:/FinReason/reports/stage2_3/stage2_3_summary.md) and [README.md](file:///d:/FinReason/README.md) to distinguish `E05` aggregate non-degradation criteria vs per-item retention `R`, report `E04` `100.8%` as relative accuracy ratio alongside true `R_gsm8k = 92.8%`, describe `E04` as a non-dominated Pareto candidate, and separate observed format correlates from unproven causal mechanisms.

---

## 2. Stage 4A: Fixed-Weight KD Ablation (`E04b`, `lambda=0.5`, `0.5*CE + 0.5*KL(T||S)`)

Trained cleanly from fresh frozen `Qwen/Qwen3-1.7B` (`250/250` steps, `0` skipped, `base_weights_frozen_verified=True`, `reload_max_logit_diff=0.0`, `final_loss=0.2180`, `final_ce=0.2436`, `final_kd=0.1924`, `||DeltaW||_F=3.5040`, `wall_time=1218.5s`, `peak_vram=4810.0 MB`; [run_metadata.json](file:///d:/FinReason/experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json)).

### 2.1 Full Dev/Val Benchmark Comparison (`ep2.0`)

| Model | FinQA-200 Sem (Strict) | `R_finqa` | GSM8K-150 Sem (Fmt) | `R_gsm8k` | FinQA-50 Think Final (Any) | GSM8K-30 Think Final (`</think>`) | FINESSE-30 | MMLU-50 (Match) | FinQA DSL Share | `||DeltaW||_F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` Base | 55.5% (54.5%) | — | 83.3% (48.7% strict) | — | 26.0% (26.0%) | 86.7% (86.7%) | 33.3% | 66.0% (50/50) | 0.0% | 0.000 |
| `E02` D2 SFT (`lr=5e-5`) | 65.0% (65.0%) | 81.1% | 28.7% (100%) | 32.8% | 10.0% (30.0%) | 20.0% (20.0%) | 23.3% | 64.0% (45/50) | 97.0% | 3.900 |
| `E03` D2 Low-LR (`2.5e-5`) | 60.5% (60.5%) | 73.9% | 30.0% (100%) | 34.4% | 34.0% (36.0%) | 46.7% (50.0%) | 33.3% | 64.0% (49/50) | 98.0% | 2.737 |
| `E04` KD (`lambda=0.8`) | 60.0% (58.5%) | 91.0% | **84.0%** (88.7%) | **92.8%** | 34.0% (36.0%) | **86.7%** (**90.0%**) | 33.3% | **66.0%** (**50/50**) | 0.0% | 3.077 |
| **`E04b` KD (`lambda=0.5`)** | **61.0%** (60.0%) | 80.2% | **76.0%** (99.3%) | **85.6%** | **42.0%** (**44.0%**) | **76.7%** (**80.0%**) | **36.7%** | 64.0% (49/50) | **10.0%** (20/200) | **3.504** |

### 2.2 Paired Comparisons & Intermediate Subset Trajectory (`E04b`)

- **FinQA-200 (`E04b` vs `E00`)**: `+5.5% ([-2.0%, +12.7%], McNemar p=0.177)`, `R = 80.18%` (`n11=89, n10=22, n01=33`), `rel_ratio = 109.9%`.
- **GSM8K-150 (`E04b` vs `E00`)**: `-7.3% ([-14.0%, -0.7%], McNemar p=0.0433)`, `R = 85.60%` (`n11=107, n10=18, n01=7`), `rel_ratio = 91.2%`.
- **Direct `E04b` vs `E04` (`lambda=0.5` vs `0.8`)**: FinQA-200 `+1.0% ([-5.7%, +7.6%], McNemar p=0.883)`; **GSM8K-150 `-8.0% ([-14.0%, -2.7%], McNemar p=0.0118)`** (statistically significant `-8.0 pp` drop on general math!).
- **Direct `E04b` vs `E02`**: FinQA-200 `-4.0% ([-10.6%, +2.5%], McNemar p=0.28)`; GSM8K-150 `+47.3% ([+38.7%, +55.3%], McNemar p=1.57e-20)`.
- **`E04b` FinQA-200 Comparable Breakdown**: `10.0%` DSL (`20/200`, DSL execution accuracy `75.0%`, step accuracy `39.2%`, answer–program consistency `90.0%`) + `90.0%` NL-CoT (`180/200`, `59.4%` acc); mean tokens `142.19`.
- **Mid-Epoch Subset Trajectory** (evaluated on fixed `finqa_stage4b_cond_50` [n=50] & `gsm8k_stage0_dev_30` [n=30] — smaller screening subsets, distinct from full `200/150` dev sets):

| Checkpoint | `||DeltaW||_F` | FinQA-50 Sub Sem (Strict) | GSM8K-30 Sub Sem (Strict) |
|---|---:|---:|---:|
| `ep0.5_step62` | 2.9158 | 56.0% (56.0%) | 76.7% (76.7%) |
| `ep1.0_step125` | 3.3492 | 50.0% (50.0%) | 73.3% (73.3%) |
| `ep1.5_step188` | 3.4860 | 60.0% (54.0%) | 73.3% (73.3%) |
| `ep2.0_step250 (sliced 50/30)` | 3.5040 | 58.0% (56.0%) | 70.0% (70.0%) |

![Stage 4 Pareto Frontier](file:///d:/FinReason/reports/stage4/pareto_stage4.png)

---

## 3. Stage 4B: Task-Conditioned Reasoning Diagnosis (`4 x 3`, Fixed `50` FinQA Items)

Manifest frozen pre-GPU in [finqa_stage4b_cond_50.jsonl](file:///d:/FinReason/data/manifests/stage4/finqa_stage4b_cond_50.jsonl) (`sha256=af6826bbd687acdfcf0d98ad9758c9dde1c1dc5f89c6aea4297ef198d4619004`). Prompts contain no worked examples or gold-program leakage (`P0` sliced directly from saved `finqa_dev_200` runs; `P1`/`P2` run cleanly at `max_new_tokens=512`, `do_sample=False`).

| Model | `P0` Original Sem (DSL / NL) | `P1` NL+Math Sem (DSL / NL, Fmt) | `P2` DSL-Spec Sem (DSL / NL, Fmt) | `P1 - P0` | `P2 - P0` |
|---|---:|---:|---:|---:|---:|
| `E00` | 50% (0/50) | 28% (0/50, 22%) | 44% (0/50, 88%) | -22% | -6% |
| `E02` | 66% (49/1) | 68% (50/0, 100%) | 50% (37/13, 100%) | +2% | -16% |
| `E04` | 58% (0/50) | 46% (0/50, 54%) | 28% (0/50, 70%) | -12% | -30% |
| `E04b` | 58% (6/44) | 56% (0/50, 72%) | 32% (3/47, 88%) | -2% | -26% |

**Key Stage 4B Observations**:
- **`E02` is format-locked to DSL**: Even under explicit instruction `P1` prohibiting DSL calls and requesting natural-language formulas, `E02` still generated **`50/50` (`100%`) DSL traces** (`0` NL-CoT, `68%` acc).
- **`E04` and `E04b` remain prompt-steerable to NL-CoT, with `E04b` strongest on `P1`**: Under `P1`, `E04b` achieved **`56%`** semantic (`72%` `<answer>` compliance, `50/50` NL-CoT), beating both `E00` (`28%`, `22%` fmt) and `E04` (`46%`, `54%` fmt).
- **Zero-shot `P2` DSL spec cannot induce valid DSL execution cleanly**: Neither `E00` (`0/50` DSL, `44%`), `E04` (`0/50` DSL, `28%`), nor `E04b` (`3/50` DSL, `32%`) could execute the FinQA DSL grammar reliably from a zero-shot prompt rule alone, and even `E02` dropped from `66%` (`P0`) to `50%` (`P2`).

---

## 4. Stage 4C.1: Teacher–Supervision Conflict Audit (`1,000` D2 Examples / `72,123` Tokens)

Evaluated frozen base `Qwen/Qwen3-1.7B` teacher vs `E04` and `E04b` over all `1000` D2 training items (`72123` causally shifted supervised tokens; [stage4c_teacher_conflict.json](file:///d:/FinReason/reports/stage4/stage4c_teacher_conflict.json)): overall `mean c_t = -log p_T(y_t) = 3.708` (median `0.00008`, p75 `1.076`, p90 `17.13`, p95 `25.87`), `mean H(p_T) = 0.188`, Spearman `rho(c_t, CE_E04) = 0.908`, `rho(c_t, KL_E04) = 0.869`.

| Token Role | Count | Share | Mean `c_t = -log p_T(y_t)` | Median `c_t` | p90 `c_t` | Mean `p_T(y_t)` | Mean `H(p_T)` | Mean `CE_E04` | Mean `KL_E04` | Mean `CE_E04b` | Mean `KL_E04b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsl_operator` | 5,967 | 8.3% | **12.117** | 0.0952 | 33.79 | 0.536 | 0.143 | 1.043 | 0.127 | 0.491 | 0.379 |
| `structure_marker` | 20,209 | 28.0% | **4.614** | 0.0007 | 21.84 | 0.721 | 0.210 | 0.486 | 0.071 | 0.219 | 0.220 |
| `step_result` | 8,944 | 12.4% | **1.747** | 0.0000 | 6.15 | 0.709 | 0.379 | 0.936 | 0.096 | 0.673 | 0.240 |
| `operand_or_ref` | 12,331 | 17.1% | **1.515** | 0.0000 | 5.48 | 0.831 | 0.119 | 0.507 | 0.049 | 0.256 | 0.147 |
| `final_answer` | 3,709 | 5.1% | **0.746** | 0.0000 | 0.03 | 0.936 | 0.033 | 0.284 | 0.018 | 0.185 | 0.051 |
| `other` | 20,963 | 29.1% | **3.091** | 0.0002 | 13.53 | 0.723 | 0.165 | 0.536 | 0.063 | 0.260 | 0.199 |

**Core Stage 4C.1 Diagnostic Finding**: Severe teacher–supervision conflict concentrates overwhelmingly on **DSL syntax/formatting tokens** (`dsl_operator` `mean c_t = 12.117`, `p90 = 33.79`; `structure_marker` `4.614`, `p90 = 21.84`), whereas mathematical values and final answers align strongly with the base teacher (`final_answer` `mean c_t = 0.746`, `mean p_T = 0.936`; `operand_or_ref` `1.515`; `step_result` `1.747`).

---

## 5. Stage 4 Compute Summary & Stage 4 Decision Gate

- **Stage 4 Compute Used**: Free Colab T4 = `2.29 GPU-hr` total (`1.36 GPU-hr` completed + `0.93 GPU-hr` failed/ws-drop/arg), Colab Pro T4 = `0.37 GPU-hr` (`stage4b_cond`, completed cleanly). Total = **`2.66 GPU-hr`** (`0` active Colab sessions; details in [compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv)).
- **Recommendation at Decision Gate**:
  1. **Skip `E04c` (`lambda=0.2`)**: Decreasing uniform `lambda` from `0.8 -> 0.5` yielded only `+1.0 pp` on FinQA-200 (`60.0% -> 61.0%`) while causing a significant `-8.0 pp` drop on GSM8K-150 (`84.0% -> 76.0%`, `McNemar p = 0.0118`) and `-10.0 pp` on GSM8K-30 Thinking (`86.7% -> 76.7%`). Uniform scalar `lambda` faces a structural trade-off caused by conflicting DSL format tokens.
  2. **Recommended Next Experiment — Stage 4C.2 Token-Level Selective Distillation (`E04s`)**: Use token-level gating (down-weighting KL / allowing CE on DSL syntax & structural tokens or gating KL smoothly by teacher surprise `c_t`) so the student can learn structured FinQA reasoning **without** globally sacrificing general math token distributions.
  3. **Alternative**: Freeze `E04` (`60.0% FinQA / 84.0% GSM8K`) and `E04b` (`61.0% FinQA / 76.0% GSM8K`) directly as the Stage 4 Pareto candidates and proceed to Stage 5 confirmatory test planning.
