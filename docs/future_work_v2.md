# FinReason-Lab V2.0 Future Work Archive (Deferred Beyond V1.0)

> **Status**: **ARCHIVED DESIGN NOTES ONLY (NO V2.0 TRAINING OR CODE IN V1.0)**.  
> Per the FinReason-Lab V1.0 Formal Closure Plan, exploratory algorithm development for V1.0 closed at Stage 4C.2 (`E04s` negative result, `E04r` skipped). All candidate RL/on-policy directions below are deferred until after course closure and independent V2.0 approval.

---

## 1. Critical Governance Rule: V1.0 Official Test-Set Consumption Log

Before designing or running any V2.0 experiment, future researchers **MUST** obey the following test-set hygiene record:

| Benchmark | Split | Count | SHA-256 of Sealed V1.0 Manifest | First Unsealed / Consumed Date (UTC+8) | Frozen Registry Hash | V2.0 Policy |
|---|---|---:|---|---|---|---|
| **FinQA** | `test` | `1,147` | `37134cbe3a9acd284d36d9b078eeb433be898c23b20cf3f0660e704e71e4689e` | `2026-12-04` | `a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f` | **CONSUMED — DO NOT USE AS BLIND CONFIRMATORY TEST IN V2.0** |
| **GSM8K** | `main / test` | `1,319` | `793a14758e4aa956f795ed7170ca37fbb84f62be2caaad5407c93ee6b8fe731e` | `2026-12-04` | `a3fc1151b656599fac6e181734445f23b09af256d1beab38b79cf8112064b36f` | **CONSUMED — DO NOT USE AS BLIND CONFIRMATORY TEST IN V2.0** |

**Consequence for V2.0**: Because V1.0 confirmatory metrics on `FinQA test (1,147)` and `GSM8K test (1,319)` are now known and analyzed in `reports/final/`, those two splits **can only serve as historical reference or non-blind diagnostics** in V2.0. Any V2.0 confirmatory claim on new algorithms (GRPO, on-policy self-distillation, retention-constrained RL) **must unseal fresh, previously untouched financial and general reasoning benchmarks** (e.g., held-out TAT-QA / DocFinQA splits, MATH / OlympiadBench / Big-Bench Hard subsets, or newly curated post-cutoff evaluation sets) under a newly frozen V2.0 registry.

---

## 2. Empirical Lessons from V1.0 Motivating V2.0

V1.0 established three clean empirical facts on `Qwen/Qwen3-1.7B` under FinQA Oracle Evidence:
1. **Off-policy D2 SFT (`E02`) improves FinQA accuracy (`+12.88 pp` mean over 3 seeds on FinQA-1147) at the expense of severe format/style lock-in and general math degradation (`-56.46 pp` mean on GSM8K-1319)**.
2. **Off-policy teacher-forced forward-KL self-distillation (`E04`, `lambda=0.80`) restores most GSM8K accuracy (`73.11%` vs `77.10%` base, `+52.47 pp` over `E02`) while retaining `+9.39 pp` on FinQA (`57.25%`)**, but fails the pre-registered `2.0 pp` FinQA non-inferiority margin relative to `E02` (`delta ≈ -3.49 pp`).
3. **Token-level surprise gating (`E04s`) underperforms matched fixed-weight distillation (`E04m`)**, showing that heuristically relaxing KL on high teacher-surprise tokens in off-policy D2 traces mostly relaxes constraint on FinQA DSL syntax operators (`45.01%` of `dsl_operator` tokens hit `lambda_t=0.2`), triggering DSL style lock-in without solving the underlying representation trade-off.

---

## 3. Candidate V2.0 Research Directions (Design Archive Only)

### 3.1 Financial GRPO & RLVR (`E09` Deferred)
- **Motivation**: Replace off-policy imitation of gold `FinQA` DSL strings (`D2`) with verifiable outcome-driven exploration starting from either base `E00` or distillation-regularized `E04` (`FinQA` train contains a `300`-item RL-reserved pool already isolated in Stage 0: `finqa_rl_reserved_300` in [research_plan_v1_final.md](docs/research_plan_v1_final.md)).
- **Core Idea**: Sample $G$ rollouts per prompt, compute verifiable binary reward $r_i \in \{0, 1\}$ via the deterministic answer/program verifier (`src/finreason_lab/verify.py`) plus strictly bounded format regularization, optimize clipped group-relative policy gradient with KL penalty $\beta\,\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$ toward the frozen base/reference policy.
- **Key Controls Required**: Match rollout/compute budget against continued SFT / self-distillation from the identical starting checkpoint; track group reward variance (zero-variance prompt fraction) and format reward hacking.
- **References**:
  - Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO).
  - DeepSeek-AI (2025), *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (RLVR).

### 3.2 On-Policy Self-Distillation (SDFT-Style)
- **Motivation**: V1.0 `E04` distilled on fixed *off-policy* `D2` DSL prefixes (`Teacher` vs `Student` on ground-truth sequences), which limits student expressivity when the base model (`E00`) solves FinQA naturally in English prose (`100%` NL in `E00`, `47.86%` test acc).
- **Core Idea**: Generate on-policy student rollouts on FinQA training prompts (or demonstration-conditioned teacher completions following SDFT), verify correctness, and apply forward/reverse KL regularization on the student's own high-reward trajectories so domain adaptation respects natural-language reasoning trajectories without DSL lock-in.
- **References**:
  - Shenfeld et al. (2026), *Self-Distillation Enables Continual Learning* (SDFT).
  - Agarwal et al. (2024), *On-Policy Distillation of Language Models* (GKD).

### 3.3 Verifier-Feedback Policy Learning (Beyond Outcome-Only Exact Match)
- **Motivation**: V1.0 Task 1 diagnostics showed cases where final numeric answers matched reference `exe_ans` despite unfaithful intermediate execution (`ETFC/2011/page_82.pdf-2`, `HUM/2017/page_133.pdf-3`), and showed strict separation between DSL grounding and NL number overlap.
- **Core Idea**: Combine final answer correctness with deterministic restricted-program execution verification (`Program Parse + Execution + Operand Grounding` checks) as verifiable step-level constraints when training structured financial reasoners.

### 3.4 Retention-Constrained Optimization (Lagrangian / Primal–Dual KL & Replay)
- **Motivation**: `E04` uses a fixed scalar `lambda=0.80` throughout training. Even `E04m` (`lambda=0.6488`) showed substantial variance between Dev-200 (`64.0%`) and Confirmatory Test (`57.02%`), and neither `E04` nor `E04m` satisfies the `2.0 pp` FinQA non-inferiority margin.
- **Core Idea**: Formulate financial learning as constrained optimization: maximize domain verifiable reward / likelihood subject to a general-reasoning behavioral KL trust-region $\mathbb{E}_{x \sim \mathcal{D}_{\text{gen}}}[\mathrm{KL}(\pi_0(\cdot|x) \,\|\, \pi_\theta(\cdot|x))] \le \delta$ updated via dual ascent, plus controlled Replay baselines (`E06`).
- **References**:
  - Schulman et al. (2017), *Proximal Policy Optimization Algorithms*.
  - Diao et al. (2026), *Entropy-Adaptive Fine-Tuning* (EAFT); EKSFT selective KL/entropy filtering.

### 3.5 Thinking vs. Non-Thinking Mode Constraints
- **Motivation**: Stage 4 boundary-aware audit (`score_thinking_boundary_aware`) revealed that Non-thinking SFT (`E02`) severely disrupted Qwen3's `<think>...</think>` protocol completeness (`18%` on FinQA-50, `20%` on GSM8K-30) and triggered within-`<think>` answer leakage (`think_region_acc = 53.3%` vs `final_region_acc = 20.0%` on GSM8K-30), whereas `E04` largely preserved protocol completeness (`86.7%` on GSM8K-30).
- **Core Idea**: Explicitly supervise or RL-regularize dual-mode policies (`enable_thinking=True` and `False`) with explicit closing-tag / token-budget rewards and mode-preserving KL anchors so financial specialization does not corrupt deliberative inference modes.

### 3.6 Multi-Document / Context Evidence Reasoning (MRC-GRPO)
- **Motivation**: V1.0 focused strictly on **Oracle Evidence** (`gold_inds`) to isolate arithmetic/DSL reasoning from retrieval/distractor robustness, which limits generalization to noisy full financial reports.
- **Core Idea**: Move from Oracle Evidence to full-context (`pre_text + table + post_text`) and multi-page SEC filings (`Context Evidence` / `DocFinQA`), rewarding explicit evidence citation grounding before final numeric synthesis (MRC-GRPO).
