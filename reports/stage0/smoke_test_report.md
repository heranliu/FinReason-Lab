# Stage 0 Smoke Test Report (`smoke_test_report.md`)

> **当前真实状态：`Gate G0 实测完成`（已在 Google Colab Tesla T4 上完成真实 GPU 训练、底座冻结校验、权重重载一致性校验与端到端推理；按协议第 15 节暂停等待独立评审与 Stage 1 批准）**

## 1. 本地 CPU 单元测试（17/17 通过）

执行命令：`.venv\Scripts\python.exe -m pytest -v` -> **`17 passed in 18.08s`**（零跳过、零放宽断言）。

| 测试模块 | 验证内容 |
|---|---|
| [test_verify_and_data.py](file:///d:/FinReason/tests/test_verify_and_data.py) | FinQA 受限执行器、`<answer>` 严格解析、Gold 证据隔离、真实 `Qwen/Qwen3-1.7B` non-thinking 模板与 `-100` 掩码、`enforce_split_guard()` 测试集拦截。 |
| [test_losses_and_distill.py](file:///d:/FinReason/tests/test_losses_and_distill.py) | 手算小张量 `masked_cross_entropy`、手算前向 `KL(p_T \|\| p_S)` 与温度缩放/分块一致性、微型 `Qwen3ForCausalLM` + PEFT 端到端 SFT/KD/重载与线性 `gamma` 插值。 |
| [test_retention.py](file:///d:/FinReason/tests/test_retention.py) | 手算 `n11/n10/n01/n00`、`G/R/F/ΔAcc`、零分母 `NA`、paired/cluster bootstrap CI、McNemar 精确检验。 |
| [test_retention_eval_and_cost.py](file:///d:/FinReason/tests/test_retention_eval_and_cost.py) | GSM8K 与 FINESSE-clean MC 解析比对、`supplement_holdout` 权限拦截、微型 Qwen3 MMLU 条件似然打分、SFT 中间检查点保存、`select_best_gamma()` 与 `project_budget()` 降级分级测试。 |

## 2. 真实 Colab Tesla T4 GPU 实测结果（`Qwen/Qwen3-1.7B`）

运行脚本：[run_stage0_colab.py](file:///d:/FinReason/scripts/run_stage0_colab.py)，实验目录：[experiments/stage0_smoke_d2_seed42/](file:///d:/FinReason/experiments/stage0_smoke_d2_seed42/)。

### 2.1 LoRA SFT 训练与完整性校验（100 条 D2，1 epoch，FP16 + GradScaler + Gradient Checkpointing）
- **Run ID**：`stage0_smoke_d2_seed42_4a0d7e38`
- **监督与计算量**：`100` 条样本（`0` 条截断），总非 padding token `27,681`，有效监督 token `7,142`，effective batch size = `8`（`micro_batch_size=1, grad_accum_steps=8`），共 **`13` 个更新步数**。
- **可训练参数**：`17,432,576 / 1,738,007,552`（`1.003%`）。
- **Loss 收敛**：从 Step 1 `4.2268` 单调下降至 Step 13 **`1.3811`**；中间检查点（Step 6，`lora_delta_norm = 0.7121`）与最终适配器（`lora_delta_norm = 0.8838`，SHA256 `b10077bbeb22...`）均已保存。
- **底座冻结与重载校验**：
  - `base_weights_frozen_verified = True`（底座参数 L1 校验和训练前后均为 `46735345.8137`）。
  - 从磁盘重新加载至新实例化 `Qwen/Qwen3-1.7B` 底座：`reload_max_logit_diff = 0.0`。
- **训练效率与显存**：总耗时 **`52.41 s`**，吞吐 **`528.15 tokens/s`**，峰值显存 **`4,180.45 MB`**（在 15.3 GB T4 上余量充足）。

### 2.2 E00 原始模型与 Stage 0 Smoke Adapter 开发集评测

| 模型 | FinQA `dev_50` | GSM8K `dev_30` | FINESSE-clean `dev_30` | MMLU `val_50` (5-shot loglik) |
|---|---:|---:|---:|---:|
| **E00 (`Qwen3-1.7B` 原模型)** | **52.0%** (26/50, parse_fail 28%, 68.41 tok/s) | **46.7%** (14/30, parse_fail 50%, 85.81 tok/s) | **33.3%** (10/30, parse_fail 33.3%) | **66.0%** (33/50) |
| **Stage 0 Smoke D2 (仅 13 步)** | **12.0%** (6/50, parse_fail 62%, 26.26 tok/s) | **43.3%** (13/30, parse_fail 53.3%) | — | — |

- **Smoke 阶段能力变化诊断（[smoke_retention.json](file:///d:/FinReason/experiments/stage0_smoke_d2_seed42/smoke_retention.json)）**：
  - 仅训练 **13 步**（100 样本 × 1 epoch，末步 loss 仍处于 `1.38` 未收敛区）的 Smoke 模型在 FinQA `dev_50` 上出现 `n11=6, n10=20, n01=0, n00=24`（`R=0.231`），主要错误模式为格式尚未学稳导致输出 `<answer>` 缺失或直接复述 `Supporting Text:`（parse failure 从 `28%` 升至 `62%`），以及少量直接跳过推理步骤输出错误数字（如 `<answer>12</answer>`）。
  - 这验证了 Stage 0 Smoke 仅用于工程链路验收，Stage 1 必须采用 1,000 样本（125 步/epoch，建议 1–2 epochs 并在 dev 检查点观测收敛曲线）。
- **HF vs vLLM 后端检查**：T4 免费环境未安装 `vllm`（`No module named 'vllm'`），全流程由 HF batched generation 稳定执行；同时测得未合并 LoRA 适配器在 HF `generate()` 下推理速度从 `68.41 tok/s` 降至 `26.26 tok/s`，建议 Stage 1+ 对纯推理 HF 评测增加 `merge_and_unload()` 优化选项（或配置 vLLM 环境）。
