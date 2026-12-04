# FinReason-Lab (`V1.0-final`)

**Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning**

A controlled, reproducible research codebase studying supervised fine-tuning (answer-only `D1` vs. program-derived reasoning `D2`), frozen-initial-model forward-KL self-distillation (`E04`, `E04b`, `E04m`, `E04s`), low-LR SFT (`E03`), and LoRA weight interpolation (`W0 + gamma * DeltaW`, `E05`) on `Qwen/Qwen3-1.7B` under single-T4 GPU budgets and strict Dev/Test isolation.

> **V1.0 Formal Closure Complete** — Frozen protocol [`configs/v1_confirmatory_registry.json`](configs/v1_confirmatory_registry.json) (`sha256 = a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`).  
> Full analysis, 30 paired/clustered tests, and 13 publication figures (`300 DPI`): **[Final Research Report](reports/final/final_research_report.md)** | **[Statistical Analysis](reports/final/statistical_analysis.md)** | **[Limitations](reports/final/limitations.md)** | **[Reproducibility Report](reports/final/reproducibility_report.md)** | **[V2.0 Future Work Archive](docs/future_work_v2.md)**

---

## Headline Official Confirmatory Test Results (`FinQA-1147` & `GSM8K-1319`)

Evaluated strictly post-freeze (`Non-Thinking`, greedy decoding, merged LoRA) across `1,147` official FinQA test questions (`380` document clusters, Oracle Evidence) and `1,319` official GSM8K test problems:

| Model | Seed(s) | FinQA-1147 Sem (Strict) | FinQA `R` / `G` vs `E00` | GSM8K-1319 Sem (Strict) | GSM8K `R` / `G` vs `E00` | Summary |
|---|---|---:|---:|---:|---:|---|
| `E00` Base (`Qwen3-1.7B`) | — | 47.86% (46.03%) | — | **77.10%** (43.82%) | — | Frozen base reference (`99.91%` NL on FinQA) |
| `E01` D1 Answer-Only SFT | 42 | 33.91% (33.91%) | 45.54% / 23.24% | 12.05% (12.05%) | 13.67% / 6.62% | Severe collapse on both tasks (`100%` answer-only) |
| **`E02` D2 Reasoning SFT** | 42–44 (3 seeds) | **60.74% ± 0.81 pp** (`61.64 / 60.07 / 60.51`) | 78.63% / 44.31% | 20.65% ± 2.19 pp (`23.12 / 19.86 / 18.95`) | 24.84% / 6.51% | Strong FinQA gain (`+12.88 pp`), severe math degradation (`-56.46 pp`) |
| `E03` D2 Low-LR (`2.5e-5`) | 42 | 57.89% (57.89%) | 76.14% / 41.14% | 21.68% (21.68%) | 25.76% / 7.95% | Halving LR still triggers DSL lock-in & math drop |
| `E05` LoRA Interp (`g=0.75`) | 42 | 60.42% (60.42%) | 79.42% / 42.98% | 26.23% (26.23%) | 30.78% / 10.93% | Marginally softer drop (`+3.11 pp` vs `E02` GSM8K) |
| `E04m` Matched KD (`0.6488`) | 42 | 57.02% (53.44%) | 87.07% / 29.43% | 72.25% (68.39%) | 85.55% / 27.48% | Tracks `E04` closely on full official test (`p = 0.939`) |
| **`E04` Fixed KD (`lam=0.80`)** | 42–44 (3 seeds) | **57.25% ± 0.39 pp** (`56.84 / 57.28 / 57.63`) | **90.95%** / 26.31% | **73.11% ± 0.46 pp** (`73.54 / 73.16 / 72.63`) | **85.84%** / 30.24% | **`+52.46 pp` GSM8K recovery vs `E02`**; fails `-2.0 pp` FinQA NI margin (`LB <= -5.54 pp`) |

- **Multi-Seed Conclusion (`42, 43, 44`)**: `E04` consistently preserves general math (`73.11% ± 0.46 pp` vs `20.65% ± 2.19 pp` for `E02`) while retaining `72.9%` of `E02`'s financial reasoning gain (`+9.39 pp` vs `+12.88 pp` over Base), forming an empirical non-dominated Pareto trade-off rather than meeting the strict `-2.00 pp` FinQA non-inferiority margin.
- **Dev Exploratory Highlights (`FinQA-200` / `GSM8K-150`, strictly separated)**: `E04b` (`lambda=0.50`: `61.0% / 76.0%`), `E04s` conflict-aware KD (`62.0% / 38.0%`, honest negative result vs matched `E04m` `64.0% / 78.67%`, `p=3.11e-15`), Stage 4B conditioned reasoning (`4×3`), boundary-aware `<think>` audit, and `1,000`-item teacher-forcing surprise (`72,123` tokens).
- **Compute Budget Summary**: Executed entirely on single `16 GB` Tesla T4 GPUs (`11.25 GPU-hr` Free Colab T4 + `15.76 GPU-hr` / `19.73 CU` out of `100.00 CU` Colab Pro T4; [`compute_summary.csv`](reports/final/compute_summary.csv)).

---

## Repository Structure

```text
FinReason-Lab/
  configs/                           # Pinned stage YAML configs + frozen v1_confirmatory_registry.json
  src/finreason_lab/
    verify.py                        # FinQA executor, DSL trace auditor, 6-class style & Thinking boundary scorers
    data.py                          # FinQA/GSM8K/MMLU/FINESSE loaders, masking, isolation checks
    losses.py                        # Explicit masked CE, FP32 chunked forward KL, conflict-aware token weighting
    distill.py                       # Safe teacher forward (disable_adapter), LoRA gamma interpolation
    sft.py                           # LoRA SFT / KD trainer with window accum, GradScaler tracking & resume
    evaluate.py                      # Split/hash guard (enforce_split_guard), merge_and_unload(), .partial.jsonl resume
    retention.py                     # 2x2 learning-retention matrix, cluster/non-inferiority bootstrap, McNemar
    cost_model.py                    # GPU-hour & CU budget tracker
    cli.py                           # Unified CLI (`finreason-lab`)
  scripts/
    freeze_v1_protocol.py            # Pre-test protocol & registry freezer
    prepare_v1_confirmatory_tests.py # Official FinQA-1147 & GSM8K-1319 manifests + 0-overlap audit
    build_v1_final_artifacts.py      # 0-GPU aggregator generating final JSON, CSVs, and 13 300-DPI figures
    run_v1_final_colab.py            # Colab T4 confirmatory training & evaluation driver
    colab_orchestrate_v1_final.py    # Heartbeat + HTTP-polled Colab orchestrator with .partial.jsonl rescue
  experiments/
    v1_confirmatory/                 # Complete per-item confirmatory test JSONs (11 models x FinQA-1147 & GSM8K-1319)
    stage*/                          # Run metadata, training_log.jsonl, dev checkpoint evals (weights gitignored)
  reports/
    final/                           # Final V1.0 reports, JSON/CSV summaries, isolation audit, and figures/ (fig01-fig13)
    stage0/ .. stage4c2/             # Stage-by-stage intermediate audits and compute_ledger.csv
  docs/
    research_plan_v1_final.md        # Frozen V1.0 protocol specification
    future_work_v2.md                # Deferred V2.0 directions + V1.0 test-set consumption log
  tests/                             # 31 CPU unit & tiny-Qwen3 integration tests
```

---

## Weights, Reproducibility & Quickstart

- **Adapter Weights & Verification**: Binary `*.safetensors` weights are excluded by `.gitignore` to keep the Git repository lightweight; full training metadata, configs, and verified SHA-256 hashes for all `12` adapters (`11` locally verified `MATCH`, plus `E05_g075` hash verified on-VM) are documented in [`reproducibility_report.md`](reports/final/reproducibility_report.md) and [`final_confirmatory_results.json`](reports/final/final_confirmatory_results.json).
- **Local CPU Verification & Artifact Regeneration**:

```powershell
# Run full CPU unit test suite offline (31 tests covering CE/KL/masking/LoRA/NI stats)
$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest -v

# Regenerate all final V1.0 JSON/CSV tables and 13 publication figures (0 GPU)
.\.venv\Scripts\python.exe scripts/build_v1_final_artifacts.py
```
