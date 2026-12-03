# FinReason-Lab Stage 5 Frozen Multi-Seed & Confirmatory Test Protocol

> **Status**: **FROZEN PRE-OPENING SPEC** — Formal FinQA and GSM8K test splits remain **strictly sealed** (`allow_confirmatory_test=False`). Do NOT unseal test sets until the 6th Independent Review approves this protocol.

## 1. Locked Models, Commits & Seeds

- **Base Model & Revision (`E00`)**: `Qwen/Qwen3-1.7B` pinned at commit `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- **Primary Confirmatory Interventions**:
  - `E02`: D2 Program-Derived Reasoning SFT (`configs/stage1_e02_d2.yaml`, `lr=5e-5`, `epochs=2`, FP16 LoRA `r=16, alpha=32`, `grad_accum=8`, `250` steps).
  - `E04`: Fixed Frozen-Teacher Self-Distillation (`configs/stage3_e04_kd.yaml`, `0.2 * CE + 0.8 * KL(Teacher || Student)`, `tau=1.0`, `lr=5e-5`, `epochs=2`, `250` steps).
- **Excluded Candidate**: `E04s` (Conflict-Aware Token-Level KD) is **excluded** after failing dev screening vs `E04m` (`62.0%/38.0%` vs `64.0%/78.67%`); `E04r` skipped.
- **Optional Secondary Ablation (Only if Authorized in 6th Review)**: `E04m` (`configs/stage4c2_e04m.yaml`, `lambda=0.648848429530859`, `seed=42` checkpoint already trained & hashed).
- **Paired Multi-Seed Plan**: `seeds = [42, 43, 44]` for `E02` and `E04`.
  - `seed = 42`: Reuses frozen verified checkpoints (`E02` hash `6094534f2a5c887150d6bf82a1ef326f94bdb399c4320b1f0d942268e01f7b78`; `E04` hash `927f58be4f6bef0fc706c6fabea4d9d0709ffc7cfba4f11026d4e2e372795bd9`).
  - `seed = 43` and `seed = 44`: Fresh training runs with identical frozen configs except `--seed {43, 44}`.

## 2. Locked Datasets, Prompts & Decoding

- **Sealed Test Sets** (guarded by `allow_confirmatory_test=True` + frozen config hash in `src/finreason_lab/evaluate.py`):
  - Formal FinQA test split (Non-thinking default prompt + optional Thinking/P1/P2 slices if Tier permits).
  - Formal GSM8K test split (`Non-thinking`, matching Stage 1–4 prompt).
- **Decoding Config**: Greedy (`do_sample=False`, `temperature=0.0`, `max_new_tokens=512`, `merge_adapter=True`).

## 3. Frozen Scoring Protocol (`stage4_p0_v1`) & Primary Statistical Tests

- **Scoring Protocol**: Dual `strict_accuracy` + `semantic_accuracy`, `format_compliance_rate`, `truncation_rate`; `evaluate_reasoning_style_comparable()` 6-class taxonomy with strictly separated `dsl_operands_grounded_rate` vs `nl_number_overlap_rate`; `score_thinking_boundary_aware()` where applicable.
- **Primary Comparisons (`E04` vs `E02` and `E04`/`E02` vs `E00`)**:
  1. Per-item 2x2 Learning–Forgetting Matrix (`A11, A10, A01, A00`, per-item retention `R`, gain `G`).
  2. Exact paired **McNemar test** (`mcnemar_test`).
  3. **Document-clustered paired bootstrap 95% CI** (`10,000` resamples) on FinQA (`doc_id` clusters) and **item-paired bootstrap 95% CI** (`10,000` resamples) on GSM8K.
  4. Multi-seed summary (`mean +/- sd` across `seeds = [42, 43, 44]`, plus seed-level paired differences `E04 - E02`).

## 4. Resource Degradation Plan (T4 Budget Tiers)

- **Tier 1 (Minimum Valid Confirmatory Closure, ~1.8 GPU-hr on T4)**: Run `E00`, `E02 (seed=42)`, and `E04 (seed=42)` across the complete sealed FinQA & GSM8K formal test sets (zero additional training required).
- **Tier 2 (2-Seed Paired Confirmatory, +~2.2 GPU-hr on T4)**: Train `E02 (seed=43)` and `E04 (seed=43)` and evaluate both on sealed FinQA & GSM8K formal test sets.
- **Tier 3 (Full 3-Seed Confirmatory, +~2.2 GPU-hr on T4)**: Train `E02 (seed=44)` and `E04 (seed=44)` and evaluate both on sealed FinQA & GSM8K formal test sets.
- **Optional Tier 3b (Only if 6th Review Requests `E04m`)**: Evaluate existing `E04m (seed=42)` on sealed FinQA & GSM8K formal test sets (~0.9 GPU-hr, 0 training).
- **Failure / Drop Rule**: All test evaluations use `evaluate.py`'s `.partial.jsonl` atomic resume and split-batch Colab execution; zero hyperparameter, prompt, or parser edits are permitted after opening any confirmatory test split.
