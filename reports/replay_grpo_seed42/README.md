# Replay and GRPO on the FinReason development sets

This follow-up examines two ideas from the [V2 research notes](../../docs/future_work_v2.md) with seed 42. It covers 200 FinQA questions with oracle evidence and 150 held-out GSM8K training questions. The [V1.0 confirmatory results](../final/final_research_report.md) remain unchanged. No official test examples were used for this study.

**Replay** kept the same FinQA total as reasoning SFT while adding 55 correct GSM8K answers. **GRPO** added four correct FinQA answers and lost four GSM8K answers relative to its starting checkpoint. Both are exploratory findings from a single training seed.

## Same-item baseline check

The archived and retrained baselines used the same seed, base model revision, D2 training manifest and development items. The archived counts come from the final training checkpoints for [E02](../../experiments/stage1_e02_d2_seed42/evals/ep2p0_step250/) and [E04](../../experiments/stage3_e04_kd_d2_seed42/evals/ep2p0_step250/).

| Baseline | FinQA correct, archived to retrained | GSM8K correct, archived to retrained | Changed semantic decisions |
| --- | ---: | ---: | ---: |
| E02 reasoning SFT | 130 to 130 | 43 to 41 | 6 of 350 |
| E04 fixed-weight distillation | 120 to 121 | 126 to 127 | 2 of 350 |

The largest accuracy difference was 1.33 percentage points. The runs used different hardware and software versions. The retrained E04 skipped one optimizer step after FP16 overflow.

## Development results

The first value is semantic accuracy. Parentheses give strict answer-tag accuracy. GSM8K retention is the share of the 126 questions answered correctly by E00 in this run that each model still answered correctly.

| Model | FinQA-200 | GSM8K-150 | GSM8K retained | Updates | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| E00 base | 55.50% (54.50%) | 84.00% (48.67%) | 126/126 | 0 | — |
| E02 reasoning SFT | 65.00% (65.00%) | 27.33% (27.33%) | 39/126 | 250 | 16.83 |
| E04 fixed distillation | 60.50% (59.00%) | 84.67% (74.67%) | 116/126 | 249 | 20.66 |
| E06 Replay | 65.00% (65.00%) | 64.00% (64.00%) | 87/126 | 250 | 16.58 |
| E04_CONT continued distillation | 59.50% (58.00%) | 84.00% (73.33%) | 116/126 | 20 | 1.66 |
| E09 GRPO | 62.50% (61.00%) | 82.00% (73.33%) | 113/126 | 112 | 46.31 |

Times cover each training loop only. Both continuation rows exclude their shared E04 training cost. Evaluation used Qwen3-1.7B in FP16, merged adapters, greedy decoding, thinking disabled and at most 512 new tokens.

## Paired comparisons

All differences are left minus right in percentage points (pp). Wins and losses count wrong-to-right and right-to-wrong changes on the same questions.

| Comparison | Task | Wins / losses | Semantic change (pp) | 95% interval (pp) |
| --- | --- | ---: | ---: | ---: |
| E06 vs E02 | FinQA | 8 / 8 | 0.00 | [-4.17, +4.19] |
| E06 vs E02 | GSM8K | 56 / 1 | +36.67 | [+28.67, +44.67] |
| E09 vs E04 | FinQA | 5 / 1 | +2.00 | [0.00, +4.46] |
| E09 vs E04 | GSM8K | 0 / 4 | -2.67 | [-5.33, -0.67] |
| E09 vs E04_CONT | FinQA | 7 / 1 | +3.00 | [+0.49, +5.85] |
| E09 vs E04_CONT | GSM8K | 1 / 4 | -2.00 | [-4.67, +0.67] |

The paired percentile bootstrap uses sorted item IDs, 5,000 resamples and seed 42. It resamples 151 financial report pages by `doc_id` for FinQA and individual questions for GSM8K. Intervals reflect item sampling only. Training-seed variability and multiple comparisons remain unaccounted for.

### What changed with Replay?

E06 replaced 100 of the 1,000 D2 examples per epoch with independent GSM8K training examples. It used the same two epochs and 250 updates as E02. Supervised tokens per epoch increased from 72,123 to 77,254. The comparison therefore combines a change in task mix, fewer financial examples and a longer supervision target on average.

Replay recovered 49 of the 87 base-correct math items lost by E02. Another seven wins came on items missed by the base model. One E02 success became a loss. On FinQA, the unchanged total conceals 16 changed decisions. The interval still allows a drop exceeding two points, so the tie does not establish non-inferiority.

### What changed with GRPO?

E09 and E04_CONT started from the same E04 adapter and used the same 160 reserved FinQA training prompts at a learning rate of `1e-6`. E04_CONT ran one additional distillation epoch. E09 kept E04 as its frozen reference and sampled four answers per prompt, with a binary reward for semantic correctness.

Of 160 groups, 76 contained both successes and failures. Across 80 rounds, 56 had at least one such group and each of those rounds produced two updates. Only six FinQA and four GSM8K decisions changed relative to E04. E09 also used 112 updates versus 20 for E04_CONT and took about 28 times as long. The comparison leaves the contribution of extra compute unresolved.

The training audit found no shared item IDs or full prompts between the new training mixtures and development sets, and no overlapping FinQA pages. Two E06 finance question templates recur on different pages. The 160 E09 prompts also exclude D2 pages and matching question templates.

## Verify the aggregates offline

From the repository root with NumPy and SciPy installed, run the following command.

```bash
python scripts/verify_replay_grpo_dev.py
```

The script checks development manifest hashes and item IDs, recomputes accuracy, retention, win/loss counts and paired intervals, and prints comparisons with the archived baselines. It requires no GPU, network access or model downloads.

- [scores.jsonl](scores.jsonl) contains 350 records. Each item has a task, an ID, and binary semantic and strict decisions for all six models.
- [summary.json](summary.json) preserves the evaluation aggregates, comparison intervals and adapter fingerprints.
- [run.json](run.json) records the training configuration, environment, manifest hashes, overlap audit, optimizer counts and stage timings. The training source fingerprint identifies the training code used for this follow-up.

This results archive supports recomputing statistics from saved decisions. Regrading generated text or rerunning training requires additional artifacts. The archive omits weights, prompts, raw generations and the training pipeline.
