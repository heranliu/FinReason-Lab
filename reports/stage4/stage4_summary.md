# FinReason-Lab Stage 4 Report & Stage 4C.1 Audit

> **Scope**: Strict dev/validation splits only (`test.json` / confirmatory sets remain completely sealed). All figures below are dynamically computed from saved raw JSON outputs (`0` hardcoded metrics).

---

## 1. P0 Protocol & Report Corrections (`0 GPU`)

Full audit saved in [p0_protocol_correction_report.md](file:///d:/FinReason/reports/stage4/p0_protocol_correction_report.md) and [p0_protocol_audit.json](file:///d:/FinReason/reports/stage4/p0_protocol_audit.json) (`protocol_version = stage4_p0_v1`; all Stage 0–3 raw JSONs preserved unchanged):

- **Boundary-Aware Thinking Scoring (`score_thinking_boundary_aware`)**: Explicitly separates `Any-region Accuracy`, `Final-region Accuracy`, `Protocol Completeness`, and `Truncation Rate`. On `Task14 E02 Think-2048`, `Any-region = 90.0%`, `Final-region = 20.0%`, `Protocol Completeness = 20.0%` (`70.0%` contained answers inside unclosed `<think>`), whereas `E04 GSM8K-30 Think` achieved `86.7%` `Final-region` and `86.7%` `Protocol Completeness`.
- **6-Class Comparable Reasoning Evaluation (`evaluate_reasoning_style_comparable`)**: Distinguishes `valid_dsl`, `invalid_dsl_attempt`, `mixed_reasoning`, `natural_language_reasoning`, `answer_only`, and `other`, keeping `DSL Operands Grounded` (DSL-only) and `NL Number Overlap` (NL-only) strictly separate.

---

## 2. Stage 4A: Full Dev/Val Benchmark Comparison (`ep2.0`, Dynamically Verified)

`E04b` (`0.5*CE + 0.5*KL(T||S)`) trained cleanly from fresh frozen `Qwen/Qwen3-1.7B` (`250/250` steps, `0` skipped, `base_weights_frozen_verified=True`, `reload_max_logit_diff=0.0`, `final_ce=0.2436`, `final_kd=0.1924`, `||DeltaW||_F=3.5040`, `wall_time=1218.5s`, `peak_vram=4810.0 MB`; [run_metadata.json](file:///d:/FinReason/experiments/stage4_e04b_kd05_d2_seed42/run_metadata.json)).

| Model | FinQA-200 Sem (Strict) | `R_finqa` | GSM8K-150 Sem (Fmt) | `R_gsm8k` | FinQA-50 Think Final / Any / Comp / Trunc | GSM8K-30 Think Final / Any / Comp / Trunc | FINESSE-30 | MMLU-50 (Match) | DSL Att. / Valid | `||DeltaW||_F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` Base | 55.5% (54.5%) | — | 83.3% (54.7%) | — | 26% / 26% / 36% / 62% | 87% / 87% / 87% / 13% | 33.3% | 66.0% (50/50) | 0.0% / 0.0% | 0.000 |
| `E01` D1 SFT (`lr=5e-5`) | 30.5% (30.5%) | 42.3% | 14.7% (100.0%) | 17.6% | 36% / 36% / 100% / 0% | 53% / 53% / 90% / 10% | 6.7% | 68.0% (47/50) | 0.0% / 0.0% | 2.466 |
| `E02` D2 SFT (`lr=5e-5`) | 65.0% (65.0%) | 81.1% | 28.7% (100.0%) | 32.8% | 10% / 30% / 18% / 48% | 20% / 73% / 20% / 27% | 33.3% | 66.0% (46/50) | 100.0% / 97.0% | 3.900 |
| `E03` D2 Low-LR (`2.5e-5`) | 60.5% (60.5%) | 73.9% | 30.0% (100.0%) | 34.4% | 34% / 36% / 44% / 52% | 47% / 70% / 47% / 30% | 33.3% | 64.0% (47/50) | 100.0% / 98.0% | 2.737 |
| `E04` KD (`lambda=0.8`) | 60.0% (58.5%) | 91.0% | 84.0% (88.7%) | 92.8% | 34% / 36% / 40% / 56% | 87% / 90% / 87% / 13% | 33.3% | 66.0% (50/50) | 5.0% / 0.0% | 3.077 |
| **`E04b` KD (`lambda=0.5`)** | 61.0% (60.0%) | 80.2% | 76.0% (99.3%) | 85.6% | 42% / 44% / 54% / 44% | 77% / 80% / 77% / 23% | 36.7% | 64.0% (49/50) | 65.0% / 10.0% | 3.504 |

- **E05 Grid (Dynamic from Raw JSONs)**: `gamma=0.25`: FinQA `55.0%`, GSM8K `76.7%`; `gamma=0.50`: FinQA `43.0%`, GSM8K `42.7%`; `gamma=0.75`: FinQA `63.5%`, GSM8K `34.0%`.
- **Direct `E04b` vs `E00`**: FinQA-200 `+5.5% ([-2.0%, +12.7%], McNemar p=0.177)`; GSM8K-150 `-7.3% ([-14.0%, -0.7%], McNemar p=0.0433)`.
- **Direct `E04b` vs `E04`**: FinQA-200 `+1.0% ([-5.7%, +7.6%], McNemar p=0.883)`; GSM8K-150 `-8.0% ([-14.0%, -2.7%], McNemar p=0.0118)`.
- **Direct `E04b` vs `E02`**: FinQA-200 `-4.0% ([-10.6%, +2.5%], McNemar p=0.28)`; GSM8K-150 `+47.3% ([+38.7%, +55.3%], McNemar p=1.57e-20)`.

| Checkpoint (`E04b` Subset Trajectory) | `||DeltaW||_F` | FinQA-50 Sub Sem (Strict) | GSM8K-30 Sub Sem (Strict) |
|---|---:|---:|---:|
| `ep0.5_step62` | 2.9158 | 56.0% (56.0%) | 76.7% (76.7%) |
| `ep1.0_step125` | 3.3492 | 50.0% (50.0%) | 73.3% (73.3%) |
| `ep1.5_step188` | 3.4860 | 60.0% (54.0%) | 73.3% (73.3%) |
| `ep2.0_step250 (sliced 50/30)` | 3.5040 | 58.0% (56.0%) | 70.0% (70.0%) |

![Stage 4 Pareto Frontier](file:///d:/FinReason/reports/stage4/pareto_stage4.png)

---

## 3. Stage 4B: Task-Conditioned Reasoning Diagnosis (`4 x 3`, Fixed `50` FinQA Items)

Manifest frozen pre-GPU in [finqa_stage4b_cond_50.jsonl](file:///d:/FinReason/data/manifests/stage4/finqa_stage4b_cond_50.jsonl) (`sha256=af6826bbd687acdfcf0d98ad9758c9dde1c1dc5f89c6aea4297ef198d4619004`).

| Model | `P0` Original Sem (ValidDSL / InvAtt / Mixed / NL) | `P1` NL+Math Sem (ValidDSL / InvAtt / Mixed / NL, Fmt) | `P2` DSL-Spec Sem (ValidDSL / InvAtt / Mixed / NL, Fmt) |
|---|---:|---:|---:|
| `E00` | 50% (0/0/0/50) | 28% (0/0/0/50, 22%) | 44% (0/23/27/0, 88%) |
| `E02` | 66% (19/1/30/0) | 68% (19/0/31/0, 100%) | 50% (15/8/27/0, 100%) |
| `E04` | 58% (0/0/2/48) | 46% (0/0/6/44, 54%) | 28% (0/44/6/0, 70%) |
| `E04b` | 58% (2/12/22/14) | 56% (0/4/25/21, 72%) | 32% (3/40/7/0, 88%) |

---

## 4. Stage 4C.1: Teacher-Forcing Conditional Surprise Audit (`1,000` D2 Examples / `72,123` Tokens)

Measured frozen base `Qwen/Qwen3-1.7B` teacher-forcing conditional surprise `c_t = -log p_T(y_t | x, y_<t)` over `1000` D2 training items (`72123` supervised tokens; [stage4c_teacher_conflict.json](file:///d:/FinReason/reports/stage4/stage4c_teacher_conflict.json)): overall `mean c_t = 3.708` (median `0.00008`, p75 `1.076`, p90 `17.13`, p95 `25.87`), `mean H(p_T) = 0.188`, observed Spearman correlation `rho(c_t, CE_E04) = 0.908`, `rho(c_t, KL_E04) = 0.869`.

> **Interpretation Boundaries**: `c_t` measures **teacher-forcing next-token conditional surprise** under ground-truth prefix `(x, y_<t)`. Low target token probability reflects format/token-level mismatch under teacher forcing rather than proved conceptual "knowledge conflict", high `p_T` on `<answer>` tokens conditioned on preceding solution steps does **not** show that the base teacher can solve FinQA independently, and observed correlations across token roles do **not** establish causal mechanism without controlled Stage 4C.2 token-selective intervention (`E04s` vs `E04m`).

| Token Role | Count | Share | Mean Teacher-Forcing `c_t` | Median `c_t` | p90 `c_t` | Mean `p_T(y_t | x, y_<t)` | Mean `H(p_T)` | Mean `CE_E04` | Mean `KL_E04` | Mean `CE_E04b` | Mean `KL_E04b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsl_operator` | 5,967 | 8.3% | 12.117 | 0.0952 | 33.79 | 0.536 | 0.143 | 1.043 | 0.127 | 0.491 | 0.379 |
| `structure_marker` | 20,209 | 28.0% | 4.614 | 0.0007 | 21.84 | 0.721 | 0.210 | 0.486 | 0.071 | 0.219 | 0.220 |
| `step_result` | 8,944 | 12.4% | 1.747 | 0.0000 | 6.15 | 0.709 | 0.379 | 0.936 | 0.096 | 0.673 | 0.240 |
| `operand_or_ref` | 12,331 | 17.1% | 1.515 | 0.0000 | 5.48 | 0.831 | 0.119 | 0.507 | 0.049 | 0.256 | 0.147 |
| `final_answer` | 3,709 | 5.1% | 0.746 | 0.0000 | 0.03 | 0.936 | 0.033 | 0.284 | 0.018 | 0.185 | 0.051 |
| `other` | 20,963 | 29.1% | 3.091 | 0.0002 | 13.53 | 0.723 | 0.165 | 0.536 | 0.063 | 0.260 | 0.199 |

---

## 5. Stage 4 Compute Summary

- Free Colab T4: `2.29 GPU-hr` total (`1.36 GPU-hr` completed + `0.93 GPU-hr` failed/ws-drop/arg; confirmed `0.0` paid CU).
- Colab Pro T4: `0.37 GPU-hr` (`stage4b_cond`, completed cleanly; `cu_used = unknown_cli_unreported` because `colab.exe` does not report CU delta).
- Joint Stage 4A/4B/4C.1 conclusion: `E04b` (`61.0%` FinQA / `76.0%` GSM8K) misses the `>= 81.33%` general math criterion, uniform `lambda=0.2` (`E04c`) is skipped, and Stage 4C.2 proceeds to **Conflict-Aware Token-level Self-Distillation (`E04s`)** with matched `E04m` control.
