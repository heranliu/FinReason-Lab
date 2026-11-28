# Stage 0 执行总结汇报 (`stage0_summary.md`)

> **里程碑 G0 判定：`GPU validation pending`（未通过 G0，严禁擅自推进 Stage 1）**
> 本机为纯 CPU 环境（无 NVIDIA GPU）。已完成全部可复现工程骨架、文献核查、数据审计与冻结清单、严格隔离护栏、手算小张量与微型 Qwen3 单元测试，以及可直接运行的 Colab Notebook。真实 `Qwen/Qwen3-1.7B` GPU 训练与推理评测需由发起者在 Colab 执行 [notebooks/01_sft_smoke_test.ipynb](file:///d:/FinReason/notebooks/01_sft_smoke_test.ipynb) 并回传产物后方可评审 G0。

## 1. Stage 0 必答七问

1. **是否真正完成一次 GPU 训练？哪个模型、多少监督 Token、多少更新步数？**
   - **否（`GPU validation pending`）**。目标模型已锁定为 `Qwen/Qwen3-1.7B`（`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`），预登记 Stage 0 Smoke 训练数据 `finqa_stage0_train_100_d2.jsonl`（100 条 D2，平均总长度 276.81 token，effective batch size = 8，1 epoch 预计 13 个更新步数）；本地仅在微型 `Qwen3ForCausalLM` 上验证了完整训练与 KD 循环。
2. **Adapter 参数是否改变，底座是否冻结，重载是否可复现？**
   - **微型 Qwen3 集成测试已验证代码路径正确；真实 1.7B 模型 `GPU validation pending`**。在 `tests/test_losses_and_distill.py` 中，底座校验和前后完全不变（`base_weights_frozen_verified=True`），LoRA `DeltaW` 范数非零更新，保存并从磁盘重载后的前向 logit 最大绝对误差 `< 1e-5`。
3. **FinQA 程序与参考答案一致性如何，输入是否截断必要证据？**
   - **已实测**：`train.json`（6,251 条）中 **5,783 条（92.51%）** 同时通过受限执行器 `exe_ans` 与书面 `answer` 双重校验，468 条因 `program_vs_answer_mismatch` (427)、`table_target_not_found` (31) 等原因被同时排除出 D1/D2 配对池；`dev.json`（883 条）通过 **811 条（91.85%）**。
   - **长度覆盖（真实 `Qwen3-1.7B` 分词器，n=100）**：Oracle D1 最大 556 token，Oracle D2 最大 623 token，在 `max_seq_len=1024/2048` 下 **0% 截断、100% 证据保留**；Context Evidence 仅输入在 `1024` 下仅 54% 覆盖（证据存活率 64%），在 `2048` 下当前 100 条子集覆盖 100%，但全量长文本仍需维持 `2048` 基线并在 Context 扩展保留 `4096`。
4. **HF/vLLM 是否兼容，真实批量评测速度与显存是多少？**
   - **`GPU validation pending`**。已在 [evaluate.py](file:///d:/FinReason/src/finreason_lab/evaluate.py) 实现统一的 HF 批处理后端、vLLM LoRA 离线批处理后端及一致性对比函数 `compare_backends()`，并在 Colab Notebook Cell 5 中内置自动兼容性检查与 HF 安全回退。真实吞吐与峰值显存待 Colab 实测。
5. **实际 CU 消耗是多少（或无法获取的原因）？E01/E02、KD 和全量评测预计成本是多少？**
   - **当前实际消耗为 `0.0 CU`**（本地 CPU 运行）。因尚未执行 Colab GPU 实测，尚无真实 `tokens/s` 与 `CU/h` 数据；禁止虚构或凭单请求推算。下一阶段 E01/E02、KD 及全量评测的预算精算将在 Notebook Cell 6 回传 `compute_profile.json` 后按实测吞吐公式更新。
6. **下一阶段能否在剩余预算完成，建议锁定什么配置？**
   - **待 Colab Stage 0 实测成本模型后确认**。初步建议在 Stage 0 通过后锁定的配置见 [configs/stage0.yaml](file:///d:/FinReason/configs/stage0.yaml)：`Qwen/Qwen3-1.7B` (`enable_thinking=False`)、LoRA `r=16, alpha=32, dropout=0.0`（q/k/v/o/gate/up/down_proj）、`lr=5e-5`、`max_seq_len=2048`、生成上限 `max_new_tokens=512`（greedy）。
7. **当前哪些结果尚未验证，哪些决定需要发起者批准？**
   - **未验证项**：真实 `Qwen3-1.7B` GPU 训练/重载、E00 基准 dev 分数、HF/vLLM 一致性与吞吐、真实 CU 消耗率、GSM8K/MMLU dev 子集准备（按协议留待 Stage 1+）。
   - **需要发起者批准的决定**：
     1. 授权执行 Stage 0 Colab GPU Smoke 测试（预算上限 **10 CU**，从首月 200 CU 规划中扣减）；
     2. 确认优先选用的 Colab GPU 运行时（建议 **L4 BF16**，备选 T4 FP16）；
     3. 确认以 **D2** 作为 Stage 0 首轮 100 条 Smoke 训练格式（已在 `configs/stage0.yaml` 预登记）。

## 2. 已预先完成的非审批依赖线下工程与数据准备

- **保留任务 dev 与 Stage 1 冻结清单**（严格零测试集接触）：已生成 `finqa_stage1_train_1000_d1/d2.jsonl`、`finqa_dev_quick_200.jsonl`、`finqa_e00_fewshot_3.json`、`gsm8k_stage0_dev_30.jsonl` / `gsm8k_dev_quick_150.jsonl` / `gsm8k_replay_pool_500.jsonl`（全来自 `gsm8k train`）、`finesse_clean_dev_30.jsonl` / `finesse_clean_supplement_200.jsonl`（3-gram Jaccard 最大 `0.0548`、零近重复）、以及 5 个非金融 MMLU 学科 `dev`+`validation` 清单（50 题验证集 + 25 题 5-shot 示例）。
- **全量 1,000 条 Stage 1 长度审计**：Oracle D2 最大 948 token（100% 适配 1024/2048）；Context Evidence 在 2048 下覆盖 98.7%（证据存活 99.3%），并记录了 468 条过滤引发的题型/步数占比偏移（`3plus` 步数比例 `8.33% -> 7.37%`）。
- **P0 核心实验全链路就绪**：新增中间检查点保存、`E00` 3-shot、GSM8K/FINESSE/MMLU 客观评测器、预登记 `E05` `select_best_gamma()` 规则、基于实测吞吐的预算投影器 [cost_model.py](file:///d:/FinReason/src/finreason_lab/cost_model.py)、Stage 1–3 草案配置（`configs/stage1_e01_d1.yaml` 等，标注 `draft_pending_g0_freeze`）、[02_stage1_3_core_experiments.ipynb](file:///d:/FinReason/notebooks/02_stage1_3_core_experiments.ipynb)（含 G0 门禁锁）及个人掌握原理导读 [technical_walkthrough.md](file:///d:/FinReason/docs/technical_walkthrough.md)。

## 3. 本阶段交付物清单

- 冻结协议、原理导读与运行指南：[docs/research_plan_v1_final.md](file:///d:/FinReason/docs/research_plan_v1_final.md)、[docs/technical_walkthrough.md](file:///d:/FinReason/docs/technical_walkthrough.md)、[docs/colab_quickstart.md](file:///d:/FinReason/docs/colab_quickstart.md)、[AGENTS.md](file:///d:/FinReason/AGENTS.md)、[configs/](file:///d:/FinReason/configs/)
- 核心代码包：[src/finreason_lab/](file:///d:/FinReason/src/finreason_lab/)（`verify.py`, `data.py`, `losses.py`, `distill.py`, `sft.py`, `evaluate.py`, `retention.py`, `cost_model.py`, `cli.py`）
- Colab 执行脚本：[notebooks/01_sft_smoke_test.ipynb](file:///d:/FinReason/notebooks/01_sft_smoke_test.ipynb)、[notebooks/02_stage1_3_core_experiments.ipynb](file:///d:/FinReason/notebooks/02_stage1_3_core_experiments.ipynb)
- 单元测试：[tests/](file:///d:/FinReason/tests/)
- 冻结数据清单与审计：[data/manifests/stage0/manifest_meta.json](file:///d:/FinReason/data/manifests/stage0/manifest_meta.json)、[data/manifests/stage1/stage1_manifest_meta.json](file:///d:/FinReason/data/manifests/stage1/stage1_manifest_meta.json)、[data/manifests/stage0/finesse_exclusion_plan.json](file:///d:/FinReason/data/manifests/stage0/finesse_exclusion_plan.json)
- Stage 0 报告群：[paper_reproduction_mapping.md](file:///d:/FinReason/reports/stage0/paper_reproduction_mapping.md)、[data_audit.md](file:///d:/FinReason/reports/stage0/data_audit.md)、[baseline_dev.json](file:///d:/FinReason/reports/stage0/baseline_dev.json)、[smoke_test_report.md](file:///d:/FinReason/reports/stage0/smoke_test_report.md)、[compute_profile.json](file:///d:/FinReason/reports/stage0/compute_profile.json)、[compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv)
