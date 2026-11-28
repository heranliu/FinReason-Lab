# Stage 0 Smoke Test Report (`smoke_test_report.md`)

> **当前真实状态：`GPU validation pending`（G0 尚未通过）**
> 本本地环境无 CUDA GPU（`torch.cuda.is_available() == False`）。以下先如实汇报已在本地 CPU 完成的代码、数学逻辑与微型 `Qwen3ForCausalLM` 端到端闭环验证；真实 `Qwen/Qwen3-1.7B`（1.7B 参数）GPU 训练、重载、E00/SFT dev 评测与 HF/vLLM 吞吐实测须在发起者授权 Colab GPU 上运行 [notebooks/01_sft_smoke_test.ipynb](file:///d:/FinReason/notebooks/01_sft_smoke_test.ipynb) 后回传产物。

## 1. 已完成的本地 CPU 验证（单元测试通过）

执行命令：`.venv\Scripts\python.exe -m pytest -v`（覆盖全部核心算法、保留任务评测器与成本投影，零跳过、零放宽断言）。

| 测试模块 | 验证内容与实测结论 |
|---|---|
| [test_verify_and_data.py](file:///d:/FinReason/tests/test_verify_and_data.py) | FinQA 受限执行器、`<answer>` 严格解析、Gold 证据隔离、真实 `Qwen/Qwen3-1.7B` non-thinking 模板与 `-100` 掩码、`enforce_split_guard()` 测试集拦截。 |
| [test_losses_and_distill.py](file:///d:/FinReason/tests/test_losses_and_distill.py) | 手算小张量 `masked_cross_entropy`、手算前向 `KL(p_T \|\| p_S)` 与温度缩放/分块一致性、微型 `Qwen3ForCausalLM` + PEFT 端到端 SFT/KD/重载与线性 `gamma` 插值。 |
| [test_retention.py](file:///d:/FinReason/tests/test_retention.py) | 手算 `n11/n10/n01/n00`、`G/R/F/ΔAcc`、零分母 `NA`、paired/cluster bootstrap CI、McNemar 精确检验。 |
| [test_retention_eval_and_cost.py](file:///d:/FinReason/tests/test_retention_eval_and_cost.py) | GSM8K 与 FINESSE-clean MC 解析比对、`supplement_holdout` 权限拦截、微型 Qwen3 MMLU 条件似然打分、SFT 中间检查点保存、`select_best_gamma()` 与 `project_budget()` 降级分级测试。 |

## 2. 尚未完成的 GPU 验证项（等待 Colab 执行）

- [ ] `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) 在 L4/T4 GPU 上的 E00 `dev_50` 基准评测（`reports/stage0/baseline_dev.json`）。
- [ ] Stage 0 预登记 **100 条 D2** LoRA SFT（`r=16, alpha=32, lr=5e-5, 1 epoch, seed=42`）真实 GPU 训练、梯度范数、`Loss` 变化、Adapter 保存与重载校验。
- [ ] 50 条 FinQA dev 上的 HF batched vs vLLM 离线 LoRA 推理一致性与吞吐/显存实测（若 vLLM 不兼容则记录失败原因并回退 HF）。
- [ ] 真实 Colab CU 消耗记录与下一阶段预算精算。
