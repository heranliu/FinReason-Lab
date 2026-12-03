# FinReason-Lab

**Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning** (`V1.0-final`)

A controlled, reproducible research codebase studying supervised fine-tuning (answer-only `D1` vs. program-derived reasoning `D2`), frozen-initial-model KL self-distillation (`E04`), low-LR SFT (`E03`), and LoRA weight interpolation (`W0 + gamma * DeltaW`, `E05`) on `Qwen/Qwen3-1.7B` under strict free-tier GPU budgets and strict dev/test isolation.

> **Current Project Status (Stage 0–4C.2 Dev/Validation Complete; Sealed Test Sets Untouched):**
> - **Gate G0 & Stage 0 Rescore:** Dual strict/semantic scoring ([stage0_rescore_report.md](reports/stage0/stage0_rescore_report.md)), percentage/unit normalization, window-normalized gradient accumulation & GradScaler skip tracking, resume checkpoints, GPU-hour cost model, and P1 `merge_and_unload()` validation (`1.727x` speedup, `1.00` verdict agreement). See [p0_defect_fix_report.md](reports/stage1/p0_defect_fix_report.md).
> - **Stage 1 Baselines & SFT (`E00–E02`) + Diagnostics (Tasks 1.1–1.4):** Detailed in [stage1_summary.md](reports/stage1/stage1_summary.md) and [stage1_diagnostics_report.md](reports/stage2_3/stage1_diagnostics_report.md).
> - **Stage 2–3 Interventions (`E03`, `E04`, `E05`) & Joint Analysis (Tasks 2–5):** Detailed in [stage2_3_summary.md](reports/stage2_3/stage2_3_summary.md) and [pareto_finqa_vs_gsm8k.png](reports/stage2_3/pareto_finqa_vs_gsm8k.png):
>   - `E00` Base: FinQA-200 Semantic `55.5%` | GSM8K-150 Semantic `83.3%` | GSM8K-30 Thinking `86.7%`
>   - `E01` D1 SFT (`lr=5e-5`, ep2.0): FinQA `30.5%` | GSM8K `14.7%`
>   - `E02` D2 SFT (`lr=5e-5`, ep2.0): FinQA **`65.0%`** | GSM8K `28.7%` (`27/30 = 90.0%` at Thinking 2048 tok; `32/200` right-answer-wrong-reasoning traces)
>   - `E05` LoRA Interp (`gamma={0.25, 0.50, 0.75}`): Non-monotonic midpoint collapse at `gamma=0.50` (`43.0%` FinQA / `42.7%` GSM8K); `0/5` satisfy aggregate non-degradation criteria (`gamma=0.75` fallback only; `R_gsm8k = 38.4%`)
>   - `E03` D2 Low-LR SFT (`lr=2.5e-5`, ep2.0): FinQA `60.5%` | GSM8K `30.0%` (`R_gsm8k = 34.4%` — halving LR still collapses Non-Thinking math)
>   - **`E04` D2 Self-Distillation (`0.2 CE + 0.8 KL(T||S)`, `tau=1.0`, ep2.0, primary Pareto candidate):** FinQA **`60.0%`** (`R_finqa = 91.0%`) | GSM8K **`84.0%`** (`R_gsm8k = 92.8%`, `100.8%` relative accuracy ratio vs `E00`) | GSM8K-30 Thinking **`86.7%`** | MMLU-50 **`66.0%`** (`50/50` match to base)
>   - **Stage 4A/4B/4C.1 & P0 Protocol Audit:** Detailed in [stage4_summary.md](reports/stage4/stage4_summary.md), [p0_protocol_correction_report.md](reports/stage4/p0_protocol_correction_report.md), and [pareto_stage4.png](reports/stage4/pareto_stage4.png):
>     - `E04b` (`0.5 CE + 0.5 KL(T||S)`): FinQA-200 `61.0%` (`4.5%` valid DSL / `35.0%` NL / `41.5%` mixed / `19.0%` invalid DSL attempt, `R_finqa = 80.2%`) | GSM8K-150 `76.0%` (`-8.0 pp` vs `E04`, `R_gsm8k = 85.6%`)
>     - Stage 4B (`4x3` Conditioned Reasoning, n=50): `E02` remains format-locked to DSL (`50/50` attempted) under `P1` NL prompt (`68%`), while `E04b` (`56%`) and `E04` (`46%`) steer toward NL
>     - Stage 4C.1 (1,000 D2 / 72,123 tokens): Teacher-forcing conditional surprise `c_t = -log p_T(y_t | x, y_<t)` concentrates on `dsl_operator` (`12.117`) and `structure_marker` (`4.614`), vs `final_answer` (`0.746`)
> - **Stage 4C.2 (`E04s` vs Matched `E04m`, Conditional `E04r` Skipped) & Stage 5 Handoff:** Detailed in [stage4c2_report.md](reports/stage4c2/stage4c2_report.md), [stage4c2_pareto_frontier.png](reports/stage4c2/stage4c2_pareto_frontier.png), and [stage5_frozen_protocol.md](reports/stage4c2/stage5_frozen_protocol.md):
>   - `E04s` Conflict-Aware KD (`lambda_t=0.2` if `c_t > 1.07576` else `0.8`, sample-mean `lambda=0.648848`): FinQA-200 **`62.0%`** (`100%` DSL attempt, `94.5%` valid parse, `R_finqa = 76.6%`) | GSM8K-150 **`38.0%`** (`R_gsm8k = 42.4%`) — negative result (relaxing KL on high-surprise DSL tokens triggers DSL format lock-in and `-40.67 pp` GSM8K loss vs matched `E04m`, McNemar `p=3.11e-15`).
>   - **`E04m` Matched Fixed KD (`lambda=0.648848`):** FinQA-200 **`64.0%`** (`81.5%` NL, `0.0%` valid DSL, `R_finqa = 90.1%`) | GSM8K-150 **`78.67%`** (`R_gsm8k = 87.2%`) — empirical dev Pareto point between `E04` (`60.0%/84.0%`) and `E02` (`65.0%/28.67%`).
>   - **Conditional `E04r` & Stage 5 Readiness:** Conditional `E04r` skipped, exploratory algorithm search closed; primary Stage 5 confirmatory & paired multi-seed protocol (`E00`, `E02`, `E04`) frozen in [stage5_frozen_protocol.md](reports/stage4c2/stage5_frozen_protocol.md) awaiting 6th Independent Review.

## Repository Structure

```text
FinReason-Lab/
  configs/
    stage0.yaml                       # Pinned revisions, LoRA, SFT, and Stage 0 smoke config
    stage1_e01_d1.yaml                # Frozen Stage 1 E01 (D1 Answer-only) 2-epoch config
    stage1_e02_d2.yaml                # Frozen Stage 1 E02 (D2 Program-derived Reasoning) 2-epoch config
    stage2_e03_lowlr.yaml             # Frozen Stage 2 E03 (D2 Low-LR 2.5e-5) 2-epoch config
    stage3_e04_kd.yaml                # Frozen Stage 3 E04 (D2 Self-Distillation 0.2 CE + 0.8 KL) 2-epoch config
    stage4_e04b_kd05.yaml             # Frozen Stage 4A E04b (0.5 CE + 0.5 KL) 2-epoch config
    stage4c2_e04s.yaml                # Frozen Stage 4C.2 E04s (c_t > 1.07576 -> 0.2 else 0.8) config
    stage4c2_e04m.yaml                # Frozen Stage 4C.2 E04m (matched lambda=0.648848) config
  docs/
    research_plan_v1_final.md         # Frozen V1.0-final research protocol
    colab_quickstart.md               # Colab GPU runbook for Stage 0 G0 validation
    technical_walkthrough.md          # Section 16 technical walkthrough (math, shapes, code links)
  src/finreason_lab/
    verify.py                         # FinQA executor, DSL trace auditor, scorer ablations, strict/semantic parser
    data.py                           # FinQA/GSM8K/MMLU/FINESSE loaders, masking, near-dup/bias audits
    losses.py                         # Explicit masked CE, FP32 chunked forward KL, self-distillation loss
    distill.py                        # Safe teacher forward, LoRA gamma interpolation, E05 gamma selector
    sft.py                            # LoRA SFT / KD trainer with window accum fix, GradScaler skips & resume
    evaluate.py                       # Dev/test guard, merge_and_unload(), .partial.jsonl resume, boundary auditor
    retention.py                      # 2x2 learning-retention matrix, stratified/cluster bootstrap CI, McNemar
    cost_model.py                     # GPU-hour primary compute budget projector & degradation tiers
    cli.py                            # Unified CLI entrypoints
  scripts/
    run_stage0_colab.py               # Stage 0 Colab T4 runner
    run_stage1_colab.py               # Stage 1 subprocess-isolated Colab T4 runner
    colab_orchestrate.py              # Stage 1 Colab CLI orchestrator
    run_task1_diagnostics.py          # Zero-GPU Stage 1 diagnostics (Tasks 1.1-1.3)
    run_stage2_3_colab.py             # Stage 2-3 Colab T4 runner (diag_thinking, e04_smoke, E03, E04, E05)
    colab_orchestrate_s23.py          # Stage 2-3 Colab CLI orchestrator
    analyze_stage1.py                 # Stage 1 metrics aggregator
    analyze_stage2_3.py               # Stage 2-3 unified metrics, DSL audit, and Pareto frontier plotter
  reports/
    stage0/                           # Stage 0 audit, rescore report, compute ledger, profile, budget
    stage1/                           # P0 defect fix report, P1 merge benchmark, E00 baselines, Stage 1 summary
    stage2_3/                         # Stage 1 diagnostics report, Stage 2-3 summary, metrics JSON, Pareto PNG
    stage4/                           # P0 boundary/NL-vs-DSL audit, Stage 4A/4B/4C.1 reports, Pareto PNG
    stage4c2/                         # Stage 4C.2 E04s vs E04m report, Pareto PNG, Stage 5 frozen protocol
  tests/                              # 29 unit & tiny-Qwen3 integration tests
```

## Quickstart (Local CPU Verification)

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe scripts/run_task1_diagnostics.py
.venv\Scripts\python.exe scripts/analyze_stage2_3.py
```
