# FinReason-Lab Stage 2–3 Research Summary (`E03`, `E04`, `E05` & Joint Analysis)

**Protocol & Scope**: Controlled evaluation of retention-preserving post-training interventions on frozen `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), FP16 LoRA (`r=16, alpha=32`, `17,432,576` trainable params = `1.003%`), trained on the identical verified `1,000`-sample D2 FinQA dataset (`72,123` supervised tokens/epoch, `seed=42`). All runs executed strictly on **Free Colab Tesla T4** (`0.00` paid CU; **`5.06` measured free GPU-hours** across Stage 2–3, including `0.48` GPUh `E05`, `0.67` GPUh Task 1.4, `0.10` GPUh `E04` smoke, `1.88` GPUh `E03`, and `1.93` GPUh `E04`). **Zero test splits (`FinQA test.json`, `GSM8K test`, `MMLU test`) were touched.**

> For Tasks 1.1–1.4 diagnostics on Stage 1 (`E00–E02`), see [stage1_diagnostics_report.md](file:///d:/FinReason/reports/stage2_3/stage1_diagnostics_report.md).

---

## 1. Unified Stage 1–3 Results (`E00–E05`, Dev/Validation Splits)

| Method / Config | Step / Epoch | `\|\|DeltaW\|\|_F` | FinQA-200 Strict / Sem | GSM8K-150 Strict / Sem | FinQA-50 Thinking | GSM8K-30 Thinking | FINESSE-30 | MMLU-50 Log-Lik |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E00` Base (`Qwen3-1.7B`)** | 0 | `0.0000` | 0.545 / **0.555** | 0.487 / **0.833** | 0.260 | **0.867** | 0.333 | 0.660 |
| `E01` D1 Answer-only (`lr=5e-5`) | ep2.0 (250) | `2.4659` | 0.305 / 0.305 | 0.147 / 0.147 | 0.360 | 0.533 | 0.067 | 0.680 |
| `E02` D2 Reasoning (`lr=5e-5`) | ep0.5 (62) | `3.3087` | 0.570 / 0.570 | 0.193 / 0.193 | — | — | — | — |
| `E02` D2 Reasoning (`lr=5e-5`) | ep1.0 (125) | `3.7735` | 0.635 / 0.635 | 0.220 / 0.220 | — | — | — | — |
| `E02` D2 Reasoning (`lr=5e-5`) | ep1.5 (188) | `3.8876` | 0.650 / 0.650 | 0.247 / 0.247 | — | — | — | — |
| `E02` D2 Reasoning (`lr=5e-5`) | ep2.0 (250) | `3.9004` | 0.650 / **0.650** | 0.287 / 0.287 | 0.300 | 0.733 | 0.333 | 0.660 |
| `E05` Interp (`gamma=0.25` of `E02`) | ep2.0 | `0.9751` | 0.290 / 0.550 | 0.620 / 0.767 | — | — | — | — |
| `E05` Interp (`gamma=0.50` of `E02`) | ep2.0 | `1.9502` | 0.430 / 0.430 | 0.387 / 0.427 | — | — | — | — |
| `E05` Interp (`gamma=0.75` of `E02`) | ep2.0 | `2.9253` | 0.635 / 0.635 | 0.340 / 0.340 | — | — | — | — |
| `E03` D2 Low-LR (`lr=2.5e-5`) | ep0.5 (62) | `2.2020` | 0.465 / 0.465 | 0.413 / 0.420 | — | — | — | — |
| `E03` D2 Low-LR (`lr=2.5e-5`) | ep1.0 (125) | `2.6240` | 0.580 / 0.580 | 0.320 / 0.320 | — | — | — | — |
| `E03` D2 Low-LR (`lr=2.5e-5`) | ep1.5 (188) | `2.7231` | 0.605 / 0.605 | 0.293 / 0.293 | — | — | — | — |
| `E03` D2 Low-LR (`lr=2.5e-5`) | ep2.0 (250) | `2.7372` | 0.605 / 0.605 | 0.300 / 0.300 | **0.360** | 0.700 | 0.333 | 0.640 |
| `E04` D2 Self-Distill (`0.2 CE + 0.8 KL`) | ep0.5 (62) | `2.5151` | 0.455 / 0.595 | 0.680 / 0.773 | — | — | — | — |
| `E04` D2 Self-Distill (`0.2 CE + 0.8 KL`) | ep1.0 (125) | `2.9327` | 0.555 / **0.605** | 0.720 / 0.800 | — | — | — | — |
| `E04` D2 Self-Distill (`0.2 CE + 0.8 KL`) | ep1.5 (188) | `3.0609` | 0.590 / 0.600 | 0.727 / 0.820 | — | — | — | — |
| **`E04` D2 Self-Distill (`0.2 CE + 0.8 KL`)** | ep2.0 (250) | `3.0767` | 0.585 / **0.600** | 0.740 / **0.840** | 0.340 | **0.867** | **0.333** | **0.660** |

*All 4 checkpoints (`0.5, 1.0, 1.5, 2.0` epochs) for `E01`, `E02`, `E03`, and `E04`, plus all 5 `E05` interpolation weights and all 12 matched Task 1.4 diagnostic conditions, are 100% evaluated on real Tesla T4 hardware.*

---

## 2. Task 2 (`E05`) — LoRA Weight Interpolation (`W0 + gamma * DeltaW`)

Each candidate `gamma in {0.25, 0.50, 0.75}` was independently constructed on GPU from the unscaled `E02` [`checkpoint_step_250`](file:///d:/FinReason/experiments/stage1_e02_d2_seed42/checkpoint_step_250) (`gamma=0.0` reused `E00`, `gamma=1.0` reused `E02 ep2.0`). Full grid & matrices are saved in [e05_grid_summary.json](file:///d:/FinReason/experiments/stage2_e05_interp_e02_ep2/e05_grid_summary.json):

- **Exact Norm Linearity Verified**: `||DeltaW(gamma)||_F` scaled linearly (`0.0000 -> 0.9751 -> 1.9502 -> 2.9253 -> 3.9004`).
- **Non-Monotonic Midpoint Interference (`gamma=0.50`)**: Interpolating half-way between base `W0` and SFT solution `E02` caused destructive interference, collapsing **both** FinQA-200 (`0.555 -> 0.430`) and GSM8K-150 (`0.833 -> 0.427`).
- **Selection Rule Verdict**: **`0` out of `5` `gamma` candidates satisfied both joint criteria** (pre-registered [`select_best_gamma()`](file:///d:/FinReason/src/finreason_lab/distill.py#L120-L157) enforces aggregate non-degradation `finqa >= max_finqa - 0.02 = 0.630` and `gsm8k >= base_gsm8k - 0.02 = 0.8133`, distinct from per-item retention rate `R_gsm8k`). `select_best_gamma()` chose `gamma = 0.75` (`FinQA=0.635`, `GSM8K=0.340`, `R_gsm8k=0.384`) **solely under `fallback_finqa_non_inferiority_only`** — this fallback **does not satisfy capability preservation**.

---

## 3. Task 3 (`E03`) — Low Learning Rate SFT (`lr = 2.5e-5`)

Trained cleanly from fresh frozen `Qwen/Qwen3-1.7B` with [`stage2_e03_lowlr.yaml`](file:///d:/FinReason/configs/stage2_e03_lowlr.yaml) (`250/250` optimizer steps completed, `0` skipped, `final_ce_loss = 0.0929`, `base_weights_frozen_verified = True`, `reload_max_logit_diff = 0.0`, `peak_vram = 4086.7 MB`, `wall_time = 991.8s`; see [`run_metadata.json`](file:///d:/FinReason/experiments/stage2_e03_d2_lowlr_seed42/run_metadata.json)).

- Halving LR from `5e-5` (`E02`) to `2.5e-5` (`E03`) reduced `||DeltaW||_F` (`3.9004 -> 2.7372`), slowed early forgetting at `ep0.5` (`GSM8K 0.420` vs `E02 0.193`), and lowered `FinQA-200` by `-4.5 pp` (`0.605` vs `0.650`, `p=0.093`), yet **still collapsed Non-Thinking GSM8K at `ep2.0` to `0.300` (`R_gsm8k = 0.344`, McNemar `p < 1e-12` vs `E00`)**.
- **Conclusion**: Simply lowering SFT learning rate does not break the FinQA–GSM8K forgetting bottleneck; even at `||DeltaW||_F = 2.7372` (`< E04`'s `3.0767`), pure CE SFT overwrites Non-Thinking response formatting (`196/200` DSL traces).

---

## 4. Task 4 (`E04`) — Fixed-Weight Self-Distillation (`0.2 * CE + 0.8 * KL(T||S)`)

### 4.1 GPU Smoke Verification ([e04_smoke_report.json](file:///d:/FinReason/reports/stage2_3/e04_smoke_report.json))
All invariants passed on Tesla T4 before launching formal training (`all_invariants_passed = True`):
- Standalone base vs `teacher_forward_logits()` (`disable_adapter()`) max logit diff: **`0.0`** before training and **`0.0`** after training.
- Frozen base `requires_grad`: `False`; non-LoRA parameter gradients after KD backward: **`0`** (`lora_grads = 392`).
- Forward KL (`KL(Teacher || Student)`, `tau = 1.0`, `chunk_size = 128`, `-100` prompt mask preserved) finite: `ce = 3.4339`, `kd = 0.06595`, `peak_vram = 4122.7 MB`.

### 4.2 Formal 2-Epoch `E04` Run ([`run_metadata.json`](file:///d:/FinReason/experiments/stage3_e04_kd_d2_seed42/run_metadata.json))
Trained cleanly from fresh frozen `Qwen/Qwen3-1.7B` with [`stage3_e04_kd.yaml`](file:///d:/FinReason/configs/stage3_e04_kd.yaml) (`250/250` steps, `0` skipped, `final_loss = 0.1555`, `final_ce_loss = 0.5229`, `final_kd_loss = 0.0636`, `lora_delta_norm_after = 3.0767`, `base_weights_frozen_verified = True`, `reload_max_logit_diff = 0.0`, `wall_time = 1211.1s`, `peak_vram = 4810.0 MB`):

- **Learning–Retention Matrix (`E04 ep2.0` vs `E00`)** ([stage2_3_metrics.json](file:///d:/FinReason/reports/stage2_3/stage2_3_metrics.json)):
  - **FinQA-200 Semantic**: `(n11=101, n10=10, n01=19, n00=70)` → `delta = +0.0450` (`0.555 -> 0.600`), `G = 0.2135`, **`R = 0.9099`** (95% CI `[-0.005, +0.095]`, `p = 0.136`). Notice `E04` matches `E03` (`0.605`) on final FinQA while breaking roughly **3× fewer** `E00`-correct FinQA items (`n10 = 10` vs `E03`'s `29` and `E02`'s `21`)!
  - **GSM8K-150 Semantic**: `(n11=116, n10=9, n01=10, n00=15)` → `delta = +0.0067` (`0.8333 -> 0.8400`), **`R = 0.9280`** (95% CI `[-0.047, +0.060]`, McNemar `p = 1.0`). Compared directly against `E02 ep2.0`, `E04` gains **`+55.33 pp`** (`(43, 0, 83, 24)`, `R = 1.000`, `p < 1e-15`).
  - **GSM8K-30 Thinking**: `(n11=25, n10=1, n01=1, n00=3)` → **`0.8667`** (exact match to `E00`, `R = 0.9615`, `p = 1.0`).
  - **FinQA-50 Thinking**: `(n11=10, n10=3, n01=7, n00=30)` → **`0.3400`** (`+0.080` over `E00`, `R = 0.7692`).
  - **FINESSE-30**: `(n11=7, n10=3, n01=3, n00=17)` → **`0.3333`** (`delta = 0.0`, stratified CI `[-0.167, +0.167]`, `p = 1.0`).
  - **MMLU-50 Log-Lik**: `(n11=33, n10=0, n01=0, n00=17)` → **`0.6600`** (**0 flips out of 50 items** vs `E00`).

### 4.3 Observed Format & Retention Correlates (`E04` vs `E02`/`E03`)
Running [`verify_generated_dsl_trace()`](file:///d:/FinReason/src/finreason_lab/verify.py#L1065-L1219) and [`evaluate_reasoning_style_comparable()`](file:///d:/FinReason/src/finreason_lab/verify.py) (see [p0_protocol_correction_report.md](file:///d:/FinReason/reports/stage4/p0_protocol_correction_report.md)) reveals clear format correlates accompanying `E04`'s higher norm (`3.077`) vs `E03` (`2.737`):
- **`E02 ep2.0` (`196/200` DSL traces)** and **`E03 ep2.0` (`196/200` DSL traces)** shifted Non-Thinking FinQA outputs almost entirely into rigid `Step k: op(a, b) = c` DSL syntax, coinciding with severe Non-Thinking GSM8K drops (`28.7%` and `30.0%`).
- **`E04 ep2.0` (`0/200` DSL traces across all 4 checkpoints)**: Anchored by `0.8 * KL(Teacher || Student)`, `E04` **retained natural-language chain-of-thought outputs** (`100%` NL-CoT prose on FinQA-200 under comparable style classification, `format_compliance = 0.895` on FinQA and `0.887` on GSM8K) and maintained higher Non-Thinking GSM8K accuracy across epochs (`0.773 -> 0.800 -> 0.820 -> 0.840`).
- **Observed Correlate vs Unproven Causal Mechanism**: Note that these are **observed performance and format correlates** on single-seed dev splits rather than proven causal proof that DSL format drift alone explains GSM8K drops, and non-DSL NL traces are marked `N/A` (not failed) on DSL-specific structural checks. Controlled task-conditioned prompting (Stage 4B) is required to separate output-format habit from underlying mathematical capacity.
- **Trade-off**: `E04` sits `5.0 pp` below `E02` (`0.600` vs `0.650`, `p = 0.203`) on FinQA-200 dev, representing an empirical trade-off point between peak FinQA accuracy (`E02`) and GSM8K retention (`E04`).

---

## 5. Joint Pareto Frontier & Gate G2/G3 Readiness

![FinQA-200 vs GSM8K-150 Semantic Pareto Frontier](file:///d:/FinReason/reports/stage2_3/pareto_finqa_vs_gsm8k.png)

### Key Scientific Takeaways
1. **Unconstrained SFT (`E01`, `E02`, `E03`) & Naive Weight Averaging (`E05`) Fail the Pareto Trade-Off**: All SFT variants collapse Non-Thinking GSM8K by `53–69 pp` (`0.833 -> 0.147–0.300`), and linear weight interpolation (`E05`) exhibits a deep midpoint collapse at `gamma=0.50` (`FinQA=0.430, GSM8K=0.427`) rather than clean interpolation.
2. **Self-Distillation (`E04`) Is a Non-Dominated Candidate on the Empirical Pareto Frontier**: At `0.2 CE + 0.8 KL(T||S)`, `E04` achieves **`FinQA = 0.600`** (`+4.5 pp` vs `E00`, **`R_finqa = 91.0%`**) alongside **`100.8%` relative GSM8K accuracy ratio** (`0.840` vs `0.833`; true per-item retention **`R_gsm8k = 92.8%`**), **`86.7%` Thinking GSM8K parity** (`R = 96.2%`), and **`50/50` MMLU parity** (`0.660`). Rather than strictly dominating every method across all axes (`E02` achieves higher FinQA at `0.650`), `E04` occupies the high-retention non-dominated corner of the FinQA-vs-GSM8K Pareto frontier, strictly outperforming `E03` and every `E05` point on GSM8K retention.
3. **Gate G2 / G3 Decision Readiness**: Core Stage 2–3 hypotheses (`E03`, `E04`, `E05`) and all Task 1.1–1.4 diagnostics are now tested cleanly on dev/validation splits within the zero-paid-CU budget (`0.00` CU spent). Ready for independent review to select the Stage 4+ direction (e.g., ARSD `E07` vs `E04` KL-weight ablation / D2+natural-CoT hybrid) before any formal confirmatory `test` split evaluation.
