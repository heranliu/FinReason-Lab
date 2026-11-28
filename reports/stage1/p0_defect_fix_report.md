# P0 Critical Defect Fix & Protocol Verification Report

**Baseline Review Commit**: `1c0a10520b9b5f848d71b523b5c651cee63135e5`

## Task 1: Dual Answer Evaluation Protocol (`verify.py`, `evaluate.py`)
- Preserved `strict_correct` (`<answer>...</answer>` strictly required; backward-compatible `verdict.correct`) as an independent metric alongside `semantic_correct`, `format_compliance_rate`, `ambiguous_rate`, and `truncation_rate`.
- Implemented `extract_semantic_answer()` accepting `<answer>...</answer>`, balanced `\boxed{...}`, explicit `Final Answer:`/`The answer is` phrases, and concluding declarative sentences containing a single quantity with no derivation operators (`=`, `\times`, `\div`, `\frac`, `Step `).
- Arbitrary last-number fallback is prohibited; conflicting multi-candidate outputs (e.g., `<answer>3.01% and 15.81%</answer>`) are tagged `semantic_status="ambiguous"` and never marked correct.

## Task 2: Percentage, Unit Normalization & FinQA Verification (`verify.py`, `data.py`)

### 2.1 Normalization Rules & Equivalence Fixes
1. `parse_quantity()` normalizes currencies (`$`, `€`, `£`, `¥`, `USD`, `EUR`, `GBP`), accounting parentheses `(...)`, Unicode minus `\u2212`, scale words (`thousand(s)`, `million(s)`/`mn`, `billion(s)`/`bn`, `trillion(s)`), percentages (`%`, `percent`, `percentage`, `pct`), percentage points (`pp`, `percentage points`), and basis points (`bps`, `basis points`), while still rejecting stray words (e.g., `"25 apples"`).
2. Replaced `_scalar_equiv()` with `quantities_equivalent()`, removing the `max(1.0, abs(gv))` inflation near zero and 100x cross-matching when both sides carry explicit units:
   - `25%` vs `0.25%` -> **False**
   - `1%` vs `0%` -> **False**
   - `0.1%` vs `1%` -> **False**
   - `25` vs `0.25` -> **False**
   - `25` vs `25%` -> **False** (`0.25` ratio == `25%`, bare `25` rejected)
3. Fixed `classify_program_answer_relation()` and `program_to_d2_trace()` to distinguish `ratio_to_percent` vs `already_percent` (e.g. programs containing `const_100`).

### 2.2 Verified Sample Corrections
- `DVN/2012/page_100.pdf-2`:
  - **Before**: `Step 2: multiply(#1, const_100) = 46.6749` -> doubly multiplied to `4667%`.
  - **After**: `Percentage result (already scaled in percentage points): 46.6749% (reference: 46.67%)` -> `<answer>46.67%</answer>`.
- `UPS/2016/page_34.pdf-3`:
  - **Before**: `Step 4: subtract(#0, #1) = -3.08` -> doubly multiplied to `-308%`.
  - **After**: `Percentage result (already scaled in percentage points): -3.08% (reference: -3.08%)` -> `<answer>-3.08%</answer>`.
- `IPG/2013/page_35.pdf-3`:
  - **Before**: `parse_number_string("$ 47.9 million")` failed `invalid_unit_or_text`, bypassing answer agreement.
  - **After**: Parses cleanly as `Quantity(value=47.9, unit_kind="currency", currency="$", scale_word="million", scale_multiplier=1e6)` and verifies `47.9 == $ 47.9 million` cleanly.

### 2.3 Official FinQA (`official_evaluate.py`) vs. Custom Protocol
- Official `data/raw/finqa/official_evaluate.py` evaluates symbolic program AST match (`equal_program`) and 5-decimal numeric execution match (`exe_res == gold_res` after converting `%` strings via `/ 100.0`). It does **not** extract free-text `<answer>` / `\boxed{}` model completions, does not distinguish strict vs semantic format compliance, and does not handle written scale words (`$ 47.9 million`).
- FinReason-Lab's custom protocol requires consistency between `exe_ans` and written `gold_answer` units/magnitudes for training data curation (`ratio_to_percent` vs `already_percent` vs `currency+scale`), while evaluating free-text model outputs identically across both strict `<answer>` and semantic protocols.

### 2.4 Full Train Audit (6,251 records) & Reclassification of the 427 Legacy Mismatches
Audit breakdown of the **427** legacy `program_vs_answer_mismatch` records:
- `missing_percent_in_gold_answer`: **29** (official annotation omitted `%`, e.g., `27.9` vs `exe=0.27867`)
- `sign_mismatch`: **56**
- `scale_power_of_10_mismatch`: **18**
- `const_100_factor_mismatch`: **2**
- Remaining `program_vs_answer_mismatch`: **322**

Full repaired **FinQA train (N=6,251)** / **dev (N=883)** filter results ([manifest_meta.json](file:///d:/FinReason/data/manifests/stage0/manifest_meta.json)):
- **Train verified valid**: `5,671 / 6,251` (`90.72%`); **Excluded**: `580` (`program_vs_answer_mismatch: 351`, `invalid_gold_answer: 75`, `sign_mismatch: 60`, `execution_failed: 31`, `missing_percent_in_gold_answer: 29`, `scale_power_of_10_mismatch: 18`, `exe_ans_mismatch: 6`, `bool_vs_nonbool: 4`, `bool_mismatch: 4`, `const_100_factor_mismatch: 2`). Note `29` previously noisy/unparsed Stage 1 items (e.g., prose paragraphs where old `parse_number_string` skipped string checks) were cleanly purged.
- **Dev verified valid**: `803 / 883` (`90.94%`); **Excluded**: `80`.
- **Rebuilt Stage 1 Paired Pool**:
  - `finqa_stage1_train_1000_d1.jsonl` (1,000 items, SHA256 `7c953afa849073881e5ef185d8f23244a454d443a4b6f677daa117113ecae8db`, mean `228.14` tok)
  - `finqa_stage1_train_1000_d2.jsonl` (1,000 items, SHA256 `b740e3b1d3487c5b59f3f73b03201a5c84d8a8c8b92518845815a38ac5fa51fb`, mean `289.68` tok, exact 1:1 paired ID order verified)
  - `finqa_dev_quick_200.jsonl` (200 items, SHA256 `6d61219fcfd69073afe0d72bc8ca636a214cfce53835f99f289441046bcd66e8`)
  - `gsm8k_dev_quick_150.jsonl` (150 items, SHA256 `9137d04b8a725ae4c7a15e9a815047d01aacd21cd342ac0b568bc6386ada3d39`)

## Task 3: Gradient Accumulation Window & FP16 GradScaler Accounting (`sft.py`)
- Fixed incomplete final accumulation windows via `compute_grad_accum_window_divisor(batch_idx, total_batches, grad_accum_steps)` so all batches in the tail window divide by `min(grad_accum_steps, total_batches - window_start)`.
- Standardized reduction policy as `per_sample_mean_over_window` uniformly across E01, E02, and E04 (`use_kd`).
- Separated `attempted_steps`, `completed_optimizer_steps`, and `skipped_optimizer_steps` for FP16 `GradScaler`; `scheduler.step()` is only invoked when `scaler.get_scale()` did not drop (update not skipped).

## Task 4: Minimal Resume & Provenance (`sft.py`, `evaluate.py`)
- Training checkpoints (`checkpoint_step_*`) save `adapter_model.safetensors`, `adapter_config.json`, and `trainer_state.pt` (optimizer, scheduler, GradScaler, Python/Torch/CUDA RNG, epoch & `next_batch_idx`) with deterministic per-epoch batch permutation (`random.Random(seed + epoch)`). Verified by unit test: resuming from epoch 1.0 matches an uninterrupted 2-epoch run to `<1e-5` loss & LoRA delta norm.
- Evaluation (`_run_generative_eval_hf`) streams `.partial.jsonl` per batch keyed by `cache_key` and resumes automatically after interruption without re-generating completed batches.
- Added `compute_source_tree_sha256()` alongside `git_sha` in `run_metadata.json` and evaluation JSONs.

## Verification Status
- Local unit tests: **22 / 22 passed** (`pytest -v`, including new percentage/unit boundaries, strict vs semantic extraction, incomplete grad-accum window, full save/resume equivalence, partial eval cache, and GPU-hour cost model tests).
