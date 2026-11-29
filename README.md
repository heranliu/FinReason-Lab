# FinReason-Lab

**Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning** (`V1.0-final`)

A controlled, reproducible research codebase studying supervised fine-tuning (answer-only `D1` vs. program-derived reasoning `D2`), frozen-initial-model KL self-distillation, and LoRA weight interpolation (`W0 + gamma * DeltaW`) on `Qwen/Qwen3-1.7B` under strict compute budgets.

> **Current Stage Status (Ready for Stage 1 Independent Review):**
> - **Gate G0 & Stage 0 Rescore COMPLETED:** Dual strict/semantic scoring ([stage0_rescore_report.md](reports/stage0/stage0_rescore_report.md)), percentage/unit normalization, grad-accum/GradScaler tracking, resume checkpoints, GPU-hour cost model, P1 `merge_and_unload()` validation (`1.727x` speedup, `1.00` verdict agreement), and 22/22 unit tests passing ([p0_defect_fix_report.md](reports/stage1/p0_defect_fix_report.md)).
> - **Stage 1 GPU Experiments COMPLETED (Free Colab Tesla T4, `0.00` Paid CU):** Full `E00` baselines (FinQA-200 0-shot/3-shot, GSM8K-150, Thinking 50/30), `E01` (D1 Answer-only, `30.5%` FinQA-200 / `14.7%` GSM8K-150 at `ep2.0`), and `E02` (D2 Reasoning, **`65.0%`** FinQA-200 / `28.7%` GSM8K-150 / `33.3%` FINESSE-30 / `66.0%` MMLU-50 / `73.3%` GSM8K Thinking at `ep2.0`) across all 4 checkpoints (`0.5, 1.0, 1.5, 2.0` epochs). See [stage1_summary.md](reports/stage1/stage1_summary.md).

## Repository Structure

```text
FinReason-Lab/
  configs/
    stage0.yaml                       # Pinned revisions, LoRA, SFT, and Stage 0 smoke config
    stage1_e01_d1.yaml                # Frozen Stage 1 E01 (D1 Answer-only) 2-epoch config
    stage1_e02_d2.yaml                # Frozen Stage 1 E02 (D2 Program-derived Reasoning) 2-epoch config
    stage{2,3}_*.yaml                 # Draft configs for later stages
  docs/
    research_plan_v1_final.md         # Frozen V1.0-final research protocol
    colab_quickstart.md               # Colab GPU runbook for Stage 0 G0 validation
    technical_walkthrough.md          # Section 16 technical walkthrough (math, shapes, code links)
  src/finreason_lab/
    verify.py                         # FinQA executor, unit-strict Quantity comparator, strict/semantic parser, D2 builder
    data.py                           # FinQA/GSM8K/MMLU/FINESSE loaders, masking, near-dup/bias audits
    losses.py                         # Explicit masked CE, FP32 chunked forward KL, self-distillation loss
    distill.py                        # Safe teacher forward, LoRA gamma interpolation, E05 gamma selector
    sft.py                            # LoRA SFT / KD trainer with window accum fix, GradScaler skips & resume
    evaluate.py                       # Dev/test guard, merge_and_unload(), .partial.jsonl resume, zero-GPU rescorer
    retention.py                      # n11/n10/n01/n00 learning-retention metrics, bootstrap CI, McNemar
    cost_model.py                     # GPU-hour primary compute budget projector & degradation tiers
    cli.py                            # Unified CLI entrypoints
  scripts/
    run_stage0_colab.py               # Stage 0 Colab T4 runner
    run_stage1_colab.py               # Stage 1 subprocess-isolated Colab T4 runner
    colab_orchestrate.py              # Local Colab CLI session orchestrator (chunked upload + download fallback)
    analyze_stage1.py                 # Stage 1 metrics aggregator (strict/semantic, stratified, retention)
  reports/
    stage0/                           # Stage 0 audit, rescore report, compute ledger, profile, budget
    stage1/                           # P0 defect fix report, P1 merge benchmark, E00 baselines, Stage 1 summary
  tests/                              # Hand-calculated tensor tests & tiny-Qwen3 integration tests
```

## Quickstart (Local CPU Verification)

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m finreason_lab.cli rescore-stage0
.venv\Scripts\python.exe scripts/analyze_stage1.py
```
