# FinReason-Lab

**Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning** (`V1.0-final`)

A controlled, reproducible research codebase studying supervised fine-tuning (answer-only `D1` vs. program-derived reasoning `D2`), frozen-initial-model KL self-distillation, and LoRA weight interpolation (`W0 + gamma * DeltaW`) on `Qwen/Qwen3-1.7B` under strict compute budgets.

> **Current Stage 0 Status:** Local engineering, data/tokenizer auditing, FINESSE exclusion audit, unit tests, and tiny-Qwen3 end-to-end training verification are complete or in progress locally (CPU-only). Real `Qwen/Qwen3-1.7B` GPU training, reload verification, and CU cost profiling require Colab GPU execution (`GPU validation pending`).

## Repository Structure

```text
FinReason-Lab/
  configs/
    stage0.yaml                       # Pinned revisions, LoRA, SFT, and Stage 0 smoke config
    stage{1..3}_*.yaml                # Draft configs for E01-E04 (pending G0 freeze)
  docs/
    research_plan_v1_final.md         # Frozen V1.0-final research protocol
    colab_quickstart.md               # Colab GPU runbook for Stage 0 G0 validation
    technical_walkthrough.md          # Section 16 technical walkthrough (math, shapes, code links)
  src/finreason_lab/
    verify.py                         # FinQA executor, <answer> parser, GSM8K/MC verifiers, D2 builder
    data.py                           # FinQA/GSM8K/MMLU/FINESSE loaders, masking, near-dup/bias audits
    losses.py                         # Explicit masked CE, FP32 chunked forward KL, self-distillation loss
    distill.py                        # Safe teacher forward, LoRA gamma interpolation, E05 gamma selector
    sft.py                            # LoRA SFT / KD trainer with checkpoints, freeze & reload checks
    evaluate.py                       # Dev/test guard, HF & vLLM backends, MMLU log-likelihood scorer
    retention.py                      # n11/n10/n01/n00 learning-retention metrics, bootstrap CI, McNemar
    cost_model.py                     # Stage 0->Stages 1-5 CU budget projector & degradation tiers
    cli.py                            # Unified CLI entrypoints
  notebooks/
    01_sft_smoke_test.ipynb           # Stage 0 Colab GPU smoke test & compute profiler
    02_stage1_3_core_experiments.ipynb # Stage 1-3 E00-E05 notebook (gated behind G0 pass)
  reports/stage0/                     # Stage 0 audit, mapping, ledger, profile, and summary
  tests/                              # Hand-calculated tensor tests & tiny-Qwen3 integration tests
```

## Quickstart (Local CPU Verification)

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m finreason_lab.cli prepare --config configs/stage0.yaml
.venv\Scripts\python.exe -m finreason_lab.cli audit-finesse --output data/manifests/stage0/finesse_exclusion_plan.json
```

For real `Qwen/Qwen3-1.7B` GPU smoke training and G0 sign-off, see [docs/colab_quickstart.md](docs/colab_quickstart.md) and [notebooks/01_sft_smoke_test.ipynb](notebooks/01_sft_smoke_test.ipynb).
