# FinReason-Lab (`V1.0-final`)

**Compute-Efficient and Retention-Aware Post-Training for Financial Reasoning**

A controlled, reproducible research codebase studying supervised fine-tuning (answer-only `D1` vs. program-derived reasoning `D2`), frozen-initial-model forward-KL self-distillation (`E04`, `E04b`, `E04m`, `E04s`), low-LR SFT (`E03`), and LoRA weight interpolation (`W0 + gamma * DeltaW`, `E05`) on `Qwen/Qwen3-1.7B` under single-T4 GPU budgets and strict Dev/Test isolation.

> **V1.0 Final Closure Complete** — Frozen protocol [`configs/v1_confirmatory_registry.json`](configs/v1_confirmatory_registry.json) (`sha256 = a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f`).  
> **[Final Research Report](reports/final/final_research_report.md)** | **[Statistical Analysis](reports/final/statistical_analysis.md)** | **[Course Project Facts](reports/final/course_project_facts.md)** | **[Limitations](reports/final/limitations.md)** | **[Reproducibility Guide](reports/final/reproducibility_report.md)** | **[V2.0 Archive](docs/future_work_v2.md)**

---

## Headline Official Confirmatory Test Results (`FinQA-1147` & `GSM8K-1319`)

Evaluated strictly post-freeze (`Non-Thinking`, greedy decoding, merged LoRA) across `1,147` official FinQA test questions (`380` document clusters, Oracle Evidence) and `1,319` official GSM8K test problems:

| Model | Seed(s) | FinQA-1147 Sem (Strict) | FinQA `R` / `G` vs `E00` | GSM8K-1319 Sem (Strict) | GSM8K `R` / `G` vs `E00` | Summary |
|---|---|---:|---:|---:|---:|---|
| `E00` Base (`Qwen3-1.7B`) | — | 47.86% (46.03%) | — | **77.10%** (43.82%) | — | Frozen base reference (`99.91%` NL on FinQA) |
| `E01` D1 Answer-Only SFT | 42 | 33.91% (33.91%) | 45.54% / 23.24% | 12.05% (12.05%) | 13.67% / 6.62% | Collapse on both tasks (`10,583` sup tokens/ep) |
| **`E02` D2 Reasoning SFT** | 42–44 (3 seeds) | **60.74% ± 0.81 pp** (`61.64 / 60.07 / 60.51`) | 78.63% / 44.31% | 20.65% ± 2.19 pp (`23.12 / 19.86 / 18.95`) | 24.84% / 6.51% | Strong FinQA gain (`+12.88 pp`), severe math drop (`-56.46 pp`) |
| `E03` D2 Low-LR (`2.5e-5`) | 42 | 57.89% (57.89%) | 76.14% / 41.14% | 21.68% (21.68%) | 25.76% / 7.95% | Halving LR still accompanies DSL shift & math drop |
| `E05` LoRA Interp (`g=0.75`) | 42 | 60.42% (60.42%) | 79.42% / 42.98% | 26.23% (26.23%) | 30.78% / 10.93% | `+3.11 pp` over `E02` GSM8K (`-47.31 pp` vs `E04`) |
| `E04m` Matched KD (`0.6488`) | 42 | 57.02% (53.44%) | 87.07% / 29.43% | 72.25% (68.39%) | 85.55% / 27.48% | Tracks `E04` on test (`p = 0.939`); fails `-2.0 pp` NI (`LB=-7.48 pp`) |
| **`E04` Fixed KD (`lam=0.80`)** | 42–44 (3 seeds) | **57.25% ± 0.39 pp** (`56.84 / 57.28 / 57.63`) | **90.95%** / 26.31% | **73.11% ± 0.46 pp** (`73.54 / 73.16 / 72.63`) | **85.84%** / 30.24% | Recovers `92.9%` aggregate drop (`R=85.84%`); fails `-2.0 pp` NI (`LB<=-5.54 pp`) |

- **Key Statistical Takeaways**:
  - `E04` vs `E02` across seeds `42, 43, 44`: GSM8K recovers **`+52.46 ± 1.78 pp`** (`92.9%` aggregate accuracy-loss recovery ratio; per-item retention **`R = 85.84% ± 0.20 pp`** vs `E00`). However, on FinQA-1147 (`380` doc clusters), `E04` **failed the pre-registered `-2.00 pp` non-inferiority margin** on all 3 seeds (`LB = -7.48, -5.56, -5.54 pp`), forming an empirical Pareto trade-off.
  - Mechanism & Thinking diagnostics (`GSM8K-30`, Thinking-2048): `E02` attains `90.0%` **any-region** accuracy vs only `20.0%` **final-region** accuracy after `</think>` (`70.0%` premature `<answer>` inside unclosed `<think>`), supporting format/protocol lock-in as a plausible candidate mechanism rather than proven causal proof.
  - `E04s` (`lambda_t in {0.2, 0.8}`): Honest single-seed (`seed=42`) Dev negative result (`FinQA-200: 62.0%`, `GSM8K-150: 38.00%` vs matched `E04m: 78.67%`, `p=3.11e-15`).
- **Compute Summary**: Free Colab T4 `11.25 GPU-hr` (`$0`) + Colab Pro T4 `15.76 GPU-hr` (`19.73 / 100.00 CU` net balance drop = `19.68 CU` direct ledger rows + `0.05 CU` delayed billing settlement on `eval_e00_bc43be`; [`compute_summary.csv`](reports/final/compute_summary.csv)).

---

## Supplementary development results

[Replay and GRPO development study](reports/replay_grpo_seed42/README.md) compares six models on FinQA-200 and GSM8K-150 (seed 42). It includes paired item scores and an offline check. The V1.0 confirmatory results above remain unchanged.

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
    prepare_v1_confirmatory_tests.py # Official FinQA-1147 & GSM8K-1319 manifests + isolation audit
    build_v1_final_artifacts.py      # 0-GPU aggregator, ID uniqueness auditor, CU reconciler & 13 300-DPI figures
    run_v1_final_colab.py            # Colab T4 confirmatory training & evaluation driver
    colab_orchestrate_v1_final.py    # Heartbeat + HTTP-polled Colab orchestrator with .partial.jsonl rescue
  experiments/
    v1_confirmatory/                 # Complete per-item confirmatory test JSONs (11 models x FinQA-1147 & GSM8K-1319)
    stage*/                          # Run metadata, training_log.jsonl, dev evals (local weights gitignored)
  reports/
    final/                           # Final V1.0 reports, course_project_facts.md, JSON/CSV summaries & figures/
    stage0/ .. stage4c2/             # Stage-by-stage intermediate audits and compute_ledger.csv
  docs/
    research_plan_v1_final.md        # Frozen V1.0 protocol specification
    future_work_v2.md                # Deferred V2.0 directions + V1.0 test-set consumption log
  tests/                             # 31 CPU unit & tiny-Qwen3 integration tests
```

---

## Fresh-Environment Quickstart & Reproduction

See [`reproducibility_report.md`](reports/final/reproducibility_report.md) for the complete installation guide, `enforce_split_guard()` scope boundaries, weight loading snippet, and SHA-256 inventory of all `11` archived local `adapter_model.safetensors` files (`69,782,384` bytes each; `*.safetensors` excluded from Git via `.gitignore`, planned as Release assets upon human confirmation; fresh retraining does not guarantee identical binary hashes across environments):

```powershell
# 1. Install in clean venv & run CPU unit tests (31 tests)
pip install -e ".[dev]"
$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest -v

# 2. Prepare manifests & frozen registry (0 GPU)
finreason-lab prepare --config configs/stage0.yaml
finreason-lab prepare-retention --config configs/stage0.yaml
.\.venv\Scripts\python.exe scripts/freeze_v1_protocol.py
.\.venv\Scripts\python.exe scripts/prepare_v1_confirmatory_tests.py

# 3. Train on GPU (requires --config, --manifest, --output-dir)
finreason-lab train-kd --config configs/stage5_e04_kd_seed43.yaml `
  --manifest data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl `
  --output-dir experiments/stage5_e04_kd_d2_seed43

# 4. Regenerate all V1.0 final JSON, CSVs, ID audit, CU summary & 13 figures (0 GPU)
.\.venv\Scripts\python.exe scripts/build_v1_final_artifacts.py
```
