# Stage 4 P0 Protocol & Report Audit (`protocol_version = stage4_p0_v1`)

All Stage 0–3 raw evaluation JSON files and prior scoring fields remain intact. Zero GPU compute consumed.

## 1. Thinking Boundary-Aware Rescoring (`score_thinking_boundary_aware`)

| Run | N | Open `<think>` | Close `</think>` | Truncated | Protocol Complete | Think-Region Acc | Final-Region Strict | Final-Region Semantic | Any-Region Semantic | Legacy Semantic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00_FinQA50_Think | 50 | 100.0% | 46.0% | 62.0% | 36.0% | 2.0% | 26.0% | 26.0% | 26.0% | 26.0% |
| E01_FinQA50_Think | 50 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% | 36.0% | 36.0% | 36.0% | 36.0% |
| E02_FinQA50_Think | 50 | 100.0% | 18.0% | 48.0% | 18.0% | 20.0% | 10.0% | 10.0% | 30.0% | 30.0% |
| E03_FinQA50_Think | 50 | 100.0% | 44.0% | 52.0% | 44.0% | 12.0% | 34.0% | 34.0% | 36.0% | 36.0% |
| E04_FinQA50_Think | 50 | 100.0% | 58.0% | 56.0% | 40.0% | 4.0% | 34.0% | 34.0% | 36.0% | 34.0% |
| E00_GSM8K30_Think | 30 | 100.0% | 86.7% | 13.3% | 86.7% | 10.0% | 86.7% | 86.7% | 86.7% | 86.7% |
| E01_GSM8K30_Think | 30 | 100.0% | 90.0% | 10.0% | 90.0% | 6.7% | 53.3% | 53.3% | 53.3% | 53.3% |
| E02_GSM8K30_Think | 30 | 100.0% | 20.0% | 26.7% | 20.0% | 53.3% | 20.0% | 20.0% | 73.3% | 73.3% |
| E03_GSM8K30_Think | 30 | 100.0% | 50.0% | 30.0% | 46.7% | 30.0% | 46.7% | 46.7% | 70.0% | 70.0% |
| E04_GSM8K30_Think | 30 | 100.0% | 90.0% | 13.3% | 86.7% | 13.3% | 86.7% | 86.7% | 90.0% | 86.7% |
| Task14_E00_Think_512 | 30 | 100.0% | 53.3% | 46.7% | 53.3% | 0.0% | 53.3% | 53.3% | 53.3% | 53.3% |
| Task14_E00_Think_2048 | 30 | 100.0% | 93.3% | 6.7% | 93.3% | 10.0% | 93.3% | 93.3% | 93.3% | 93.3% |
| Task14_E02_Think_512 | 30 | 100.0% | 16.7% | 63.3% | 13.3% | 23.3% | 13.3% | 13.3% | 36.7% | 36.7% |
| Task14_E02_Think_2048 | 30 | 100.0% | 20.0% | 10.0% | 20.0% | 70.0% | 20.0% | 20.0% | 90.0% | 90.0% |
| Task14_E00_CoT_NT_512 | 30 | 0.0% | 0.0% | 0.0% | 23.3% | 0.0% | 23.3% | 86.7% | 86.7% | 86.7% |
| Task14_E02_CoT_NT_512 | 30 | 0.0% | 0.0% | 3.3% | 56.7% | 0.0% | 6.7% | 6.7% | 6.7% | 6.7% |

## 2. Comparable 6-Style Reasoning Audit on FinQA-200 (`evaluate_reasoning_style_comparable`)

> Note: DSL-only metrics (`DSL Exec Parsed`, `DSL Operands Grounded`) and NL number overlap (`NL Num Overlap`) are kept strictly separate and reported as `N/A` where inapplicable; non-DSL attempts are never treated as reasoning failures.

| Model | N | Strict | Semantic | Valid DSL | Invalid DSL Att. | Mixed | NL Reas. | Ans-Only | Other | DSL Att. Rate | DSL Exec (All / Parsed) | DSL Grounded | NL Num Overlap | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00_FinQA200 | 200 | 54.5% | 55.5% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% / N/A (n=0) | N/A | 76.8% | 149.6 |
| E01_FinQA200_ep2 | 200 | 30.5% | 30.5% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% / N/A (n=0) | N/A | N/A | 10.5 |
| E02_FinQA200_ep2 | 200 | 65.0% | 65.0% | 40.5% | 3.0% | 56.5% | 0.0% | 0.0% | 0.0% | 100.0% | 67.0% / 69.1% (n=194) | 97.4% | 6.4% | 70.6 |
| E03_FinQA200_ep2 | 200 | 60.5% | 60.5% | 44.0% | 2.0% | 54.0% | 0.0% | 0.0% | 0.0% | 100.0% | 64.0% / 65.3% (n=196) | 95.9% | 6.5% | 70.9 |
| E04_FinQA200_ep2 | 200 | 58.5% | 60.0% | 0.0% | 0.0% | 5.0% | 95.0% | 0.0% | 0.0% | 5.0% | 0.0% / N/A (n=0) | N/A | 73.4% | 151.8 |

## 3. Exact Per-Item Retention vs Relative Accuracy Ratio

| Comparison | Common N | A11 | A10 (Forgot) | A01 (Gained) | Base Acc | Model Acc | Per-Item Retention R | Relative Acc Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E04_ep2_vs_E00_GSM8K150 | 150 | 116 | 9 | 10 | 0.8333 | 0.8400 | 92.8% | 100.8% |
| E04_ep2_vs_E00_FinQA200 | 200 | 101 | 10 | 19 | 0.5550 | 0.6000 | 91.0% | 108.1% |
| E02_ep2_vs_E00_GSM8K150 | 150 | 41 | 84 | 2 | 0.8333 | 0.2867 | 32.8% | 34.4% |
