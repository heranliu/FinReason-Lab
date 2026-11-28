# AGENTS.md — FinReason-Lab Engineering & Research Guardrails

1. **Follow the Frozen Protocol**: Always align with [docs/research_plan_v1_final.md](docs/research_plan_v1_final.md). Do not build RAG systems, financial databases, web frontends, or large synthetic datasets.
2. **Stage Discipline**: During Stage 0, do NOT implement ARSD (`E07`), GRPO (`E09`), or large evaluation platforms. Only build verified core components (`verify`, `data`, `losses`, `distill`, `sft`, `evaluate`, `retention`, `cli`).
3. **Strict Dev/Test Isolation**:
   - Exploratory scripts and hyperparameter/prompt calibration may ONLY read `train` and `dev` splits.
   - `evaluate.py` must block any `test` / `confirmatory` split unless `allow_confirmatory_test=True` and a frozen config hash are explicitly supplied.
   - Never tune `lr`, `epochs`, `lambda`, `gamma`, prompts, or parsing rules on formal test sets.
4. **Honest Reporting & GPU Status**:
   - Never fabricate metrics, CU usage, GPU timing, or training logs.
   - When running on CPU-only hardware, mark real `Qwen3-1.7B` GPU validation as `GPU validation pending` and deliver runnable Colab artifacts.
5. **Reproducibility & Tests**:
   - Pin upstream model/dataset commits in `configs/`.
   - Every core mathematical operation (causal shift, `-100` mask, forward KL direction/temperature, `disable_adapter()` teacher isolation, LoRA `gamma` scaling on `DeltaW` only, learning-retention matrix) must remain covered by hand-calculated small-tensor unit tests.
6. **Compute Ledger**:
   - Update `reports/stage0/compute_ledger.csv` before and after every GPU run; distinguish `estimated` vs `measured` CU.
