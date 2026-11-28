# Stage 0 Zero-GPU Dual-Protocol Rescoring Report

- **Source Artifacts Preserved Untouched**: Original Stage 0 raw prediction JSONs (`reports/stage0/baseline_*.json`, `experiments/stage0_smoke_d2_seed42/*.json`) were NOT deleted or overwritten.
- **Rescored Outputs**: Saved under [reports/stage0/rescored/](file:///d:/FinReason/reports/stage0/rescored/) and aggregated in [stage0_rescore_summary.json](file:///d:/FinReason/reports/stage0/stage0_rescore_summary.json).
- **GPU Consumed**: `0.00` GPU hours (pure local zero-GPU rescore).

## 1. Before vs. After Accuracy & Format Compliance

| Run & Dataset | N | Legacy Acc | Strict Acc (`<answer>`) | Semantic Acc | Format Compliance | Truncation Rate | Ambiguous Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base E00 FinQA (`dev_50`) | 50 | 0.5200 | 0.5000 | 0.5400 | 0.7400 | 0.0200 | 0.0400 |
| Smoke D2 FinQA (`dev_50`) | 50 | 0.1200 | 0.0800 | 0.1600 | 0.3800 | 0.1200 | 0.0800 |
| Base E00 GSM8K (`dev_30`) | 30 | 0.4667 | 0.4667 | **0.8000** | 0.5000 | 0.0000 | 0.0000 |
| Smoke D2 GSM8K (`dev_30`) | 30 | 0.4333 | 0.4333 | **0.8333** | 0.4667 | 0.0000 | 0.0000 |
| Base E00 FINESSE (`dev_30`) | 30 | 0.3333 | 0.3333 | 0.3333 | 0.6667 | 0.1000 | 0.0000 |

### Review Example Spot-Checks
- `gsm8k_train_3620` (`baseline_gsm8k_dev_30.json`): output `"So, the tank holds $ \boxed{24} $ gallons when full."` -> `strict_correct=False` (`parse_failure`), `semantic_correct=True` (`source="boxed"`, `semantic_pred_raw="24"`, `gold="24"`).
- `AON/2011/page_134.pdf-3` (`baseline_dev.json` & `dev_eval_hf.json`): output `"The highest value for total operating segments during this period is 11287."` -> `strict_correct=False` (`parse_failure`), `semantic_correct=True` (`source="concluding_sentence"`, `semantic_pred_raw="11287"`, `gold="11287"`).

## 2. Error-Type & Extraction-Source Breakdown

- **Base E00 GSM8K**: `semantic_parse_breakdown` = `ok: 30/30` (`answer_tag: 15`, `boxed: 15`). Every single strict parse failure on GSM8K was due to `\boxed{...}` formatting rather than unparseable reasoning.
- **Smoke D2 GSM8K**: `semantic_parse_breakdown` = `ok: 30/30` (`answer_tag: 14`, `boxed: 13`, `concluding_sentence: 3`).
- **Base E00 FinQA**: strict `ok: 37`, `parse_failure: 5`, `invalid_unit: 5`, `ambiguous: 2`, `refusal: 1`; semantic recovers `3` items (`concluding_sentence: 2`, `boxed: 1`) without guessing arbitrary intermediate numbers, leaving `2` genuine non-tag/non-concluding parse failures and `2` ambiguous outputs unrewarded.
- **Smoke D2 FinQA**: strict `ok: 19`, `parse_failure: 22`, `invalid_unit: 5`, `ambiguous: 4`; semantic recovers `5` items (`concluding_sentence: 2`, `final_answer_phrase: 3`). However, `truncation_rate` rose from `2%` to `12%`, and even semantic accuracy dropped from `54%` to `16%`.

## 3. Learning–Forgetting Matrix (Legacy vs. Strict vs. Semantic)

### FinQA (`dev_50`)

| Protocol | Baseline Acc | Trained Acc | $\Delta$ Acc (95% Bootstrap CI) | $n_{11}$ | $n_{10}$ (Lost) | $n_{01}$ (Gained) | $n_{00}$ | Gain $G$ | Retention $R$ | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy (`evaluate.py` v1) | 0.52 | 0.12 | -0.40 [-0.53, -0.27] | 6 | 20 | 0 | 24 | 0.000 | 0.231 | 1.91e-6 |
| Strict (`<answer>`) | 0.50 | 0.08 | -0.42 [-0.56, -0.29] | 4 | 21 | 0 | 25 | 0.000 | 0.160 | 9.54e-7 |
| Semantic | 0.54 | 0.16 | -0.38 [-0.53, -0.24] | 7 | 20 | 1 | 22 | 0.043 | 0.259 | 2.10e-5 |

### GSM8K (`dev_30`)

| Protocol | Baseline Acc | Trained Acc | $\Delta$ Acc (95% Bootstrap CI) | $n_{11}$ | $n_{10}$ (Lost) | $n_{01}$ (Gained) | $n_{00}$ | Gain $G$ | Retention $R$ | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy (`<answer>`) | 0.4667 | 0.4333 | -0.033 [-0.267, +0.167] | 8 | 6 | 5 | 11 | 0.313 | 0.571 | 1.000 |
| Strict (`<answer>`) | 0.4667 | 0.4333 | -0.033 [-0.267, +0.167] | 8 | 6 | 5 | 11 | 0.313 | 0.571 | 1.000 |
| **Semantic** | **0.8000** | **0.8333** | **+0.033 [-0.100, +0.167]** | **22** | **2** | **3** | **3** | **0.500** | **0.917** | **1.000** |

## 4. Key Takeaway for Stage 1
Separating **Format Compliance** from **Semantic Answer Accuracy** shows that Stage 0's apparent 42.9% GSM8K retention loss was actually format switching between `<answer>...</answer>` and `\boxed{...}` (`91.7%` semantic retention!). Conversely, the 100-sample Stage 0 Smoke D2 run genuinely degraded on FinQA (`16%` semantic vs `54%` base), confirming why full 1,000-sample E01/E02 Stage 1 experiments from fresh frozen base weights are needed.
