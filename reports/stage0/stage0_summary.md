# Stage 0 执行总结汇报 (`stage0_summary.md`)

> **里程碑 G0 判定：`G0 PASSED（已通过真实 Colab Tesla T4 GPU 验证）`**
> 本机本地已完成全部可复现工程骨架、17/17 单元测试及数据/分词/近重复审计，并通过 `google-colab-cli` 在 **Colab Tesla T4** 上真实完成了 `Qwen/Qwen3-1.7B` E00 多基准开发集评测、100 条 D2 LoRA SFT 训练、底座冻结与磁盘重载一致性校验及预算建模。按研究协议第 15 节要求，**现暂停新增任务，提交以下汇报等待您的独立评审与 Stage 1 启动授权**。

## 1. Stage 0 必答七问

1. **是否真正完成一次 GPU 训练？哪个模型、多少监督 Token、多少更新步数？**
   - **是**。在 Google Colab **Tesla T4**（`FP16 + GradScaler + Gradient Checkpointing`）上真实训练了 `Qwen/Qwen3-1.7B`（`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`）。
   - 使用预登记 Stage 0 Smoke 集 `finqa_stage0_train_100_d2.jsonl`（100 条 D2，0 条截断）：总非 padding token **`27,681`**，有效监督 token **`7,142`**，有效批大小 `8`（`micro_batch=1, grad_accum=8`），实际完成 **`13` 个更新步数**，训练耗时 **`52.41 s`**（`528.15 tokens/s`，峰值显存 **`4,180.45 MB`**），Loss 从 `4.2268` 降至 **`1.3811`**。
2. **Adapter 参数是否改变，底座是否冻结，重载是否可复现？**
   - **全部验证通过**：
     - 可训练 LoRA 参数 `17,432,576 / 1,738,007,552`（`1.003%`），`lora_delta_norm` 从 `0.0` 增至 **`0.8838`**（Step 6 检查点为 `0.7121`），适配器 SHA256：`b10077bbeb2225abeddc1483c17d021e9919e4709d64d39a8ea52164f4e66123`。
     - 底座参数冻结校验 `base_weights_frozen_verified = True`（训练前后校验和均为 `46735345.8137207`）。
     - 保存适配器后在独立新加载的底座上重载验证：**`reload_max_logit_diff = 0.0`**。
3. **FinQA 程序与参考答案一致性如何，输入是否截断必要证据？**
   - **程序双重校验**：`train.json`（6,251 条）通过 **5,783 条（92.51%）**，排除 468 条（含 427 条标注自身的 `program_vs_answer_mismatch`）；`dev.json`（883 条）通过 **811 条（91.85%）**。已统计过滤引发的题型偏差（`train` 中 3 步及以上题占比 `8.33% -> 7.37%`）。
   - **分词长度与证据保留（真实 `Qwen3-1.7B` 分词器）**：Stage 1 全量 1,000 条 Oracle D1 最大 `799` token、Oracle D2 最大 `948` token，在 `max_seq_len=2048` 下 **0% 截断、100% 证据保留**；Context Evidence 仅输入在 `1024` 仅 47.2% 覆盖（证据存活 58.8%），在 `2048` 覆盖 98.7%（证据存活 99.3%），在 `4096` 覆盖 100%。
4. **HF/vLLM 是否兼容，真实批量评测速度与显存是多少？**
   - **HF 后端已实测打通**；免费 T4 环境未预装 `vllm`（`No module named 'vllm'`），已按协议第 8.2 节自动回退 HF batched generation。
   - **实测 HF 吞吐与显存**：
     - E00 原模型（`FinQA dev_50`, `batch_size=8`）：冷启动 `44.89 s`，生成 `119.46 s`（`8,172` 生成 token），**`68.41 tokens/s`**（`1,506.8 题/小时`），峰值显存 **`4,116.78 MB`**。
     - E00 MMLU `val_50` 条件似然评分：`34.96 s`，峰值显存 `6,489.72 MB`，准确率 **`66.0%`**。
     - 微调后 LoRA 未合并前向（`FinQA dev_50`）：`304.83 s`，`26.26 tokens/s`（PEFT 动态旁路带来 ~2.6× 推理减速；后续可在纯评测路径启用 `merge_and_unload()` 或 vLLM）。
5. **实际 CU 消耗是多少（或无法获取的原因）？E01/E02、KD 和全量评测预计成本是多少？**
   - **实测 CU**：发起者账户余额在运行前后均为 **`0.00 CU`**（使用了 Colab 免费层 Tesla T4 配额），`colab usage` 观测到的名义计费率为 **`1.24 CU/hr`**（详见 [compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv)）。
   - **按实测 T4 耗时与 `1.24 CU/hr` 名义费率推算的 Stages 1–5 预算（[budget_projection.json](file:///d:/FinReason/reports/stage0/budget_projection.json)，含 `1.25×` 安全缓冲）**：
     - Stage 1（`E01 + E02` 1,000 条 + dev）：**`1.54 CU`**
     - Stage 2（`E03` + 检查点 + dev）：**`1.74 CU`**
     - Stage 3（`E04 KD` seed 42 + `E05` 插值网格）：**`2.69 CU`**；追加 2 个配对种子：**`1.29 CU`**
     - 完整 3 种子 Confirmatory Core（7 模型 × 2,466 题）：**`17.89 CU`**；Confirmatory Controls（3 模型 × 2,466 题）：**`7.67 CU`**；Supplement：**`1.45 CU`**
     - **全量 3 种子完整计划总计：`34.27 CU`**（在 T4 `1.24 CU/hr` 与 HF 后端下约需 **27.6 GPU 小时**，处于 200 CU 规划上限内，对应 **Tier 0**；注：如未来切换 L4/A100 付费实例，须重新实测新硬件 `CU/hr` 与吞吐）。
6. **下一阶段能否在剩余预算完成，建议锁定什么配置？**
   - **CU 额度方面可行，但需注意 T4 墙钟时间与免费时长限制**：全量 3 种子 HF 评测在 T4 上累计推理耗时较长（可先在 dev 上用 `merge_and_unload()` 测速或启用 L4 + vLLM 提速 ~3–5×）。
   - **重要 Stage 0 诊断发现（供 Stage 1 冻结参考）**：
     - E00 原模型在 `dev_50` 上已达 **52.0%**（`GSM8K dev_30` 46.7%、`FINESSE dev_30` 33.3%、`MMLU val_50` 66.0%），而仅 13 步的 Smoke D2 训练使 FinQA `dev_50` 降至 **12.0%**（parse failure 由 `28%` 升至 `62%`，模型尚未学会稳定收尾 `<answer>` 格式即被截断/跑偏）。
     - **建议 Stage 1 锁定的训练配置**：在 1,000 条完整数据上训练 **`2 epochs`**（250 步，保存 `0.5 / 1.0 / 1.5 / 2.0` 检查点以对比学习曲线），维持 LoRA `r=16, alpha=32`、`max_seq_len=2048`、`micro_batch=1, grad_accum=8`、`lr=5e-5`，并在纯评测加载适配器时支持 `merge_and_unload()` 以消除推理减速。
7. **当前哪些结果尚未验证，哪些决定需要发起者批准？**
   - **尚未验证项**：vLLM 离线 LoRA 推理（T4 环境未安装 `vllm`）、`E04` KD 双前向在 T4 上的真实显存/耗时、1,000 条样本 × 2 epochs 的收敛精度、`E00` 3-shot 与 thinking 模式 dev 基线。
   - **需要您审批的决策（G0 后暂停等待确认）**：
     1. 验收通过 **Gate G0** 并批准启动 **Stage 1（`E00` 全量 dev + `E01` D1 + `E02` D2，1,000 条样本）**；
     2. 确认 Stage 1 训练轮数为 **`2 epochs`**（250 步，保存在 0.5/1.0/1.5/2.0 检查点）还是保持 `1 epoch`（125 步）；
     3. 确认继续使用免费层 **Tesla T4**（分阶段跑完，预算压力极低）还是启用付费 **L4 / A100** 加速 Stage 1–3。

## 2. 本阶段交付物清单

- 冻结协议、原理导读与指南：[research_plan_v1_final.md](file:///d:/FinReason/docs/research_plan_v1_final.md)、[technical_walkthrough.md](file:///d:/FinReason/docs/technical_walkthrough.md)、[colab_quickstart.md](file:///d:/FinReason/docs/colab_quickstart.md)、[AGENTS.md](file:///d:/FinReason/AGENTS.md)、[configs/](file:///d:/FinReason/configs/)
- 核心代码包与远程脚本：[src/finreason_lab/](file:///d:/FinReason/src/finreason_lab/)、[run_stage0_colab.py](file:///d:/FinReason/scripts/run_stage0_colab.py)
- Colab Notebooks：[01_sft_smoke_test.ipynb](file:///d:/FinReason/notebooks/01_sft_smoke_test.ipynb)、[02_stage1_3_core_experiments.ipynb](file:///d:/FinReason/notebooks/02_stage1_3_core_experiments.ipynb)
- 单元测试（17/17 通过）：[tests/](file:///d:/FinReason/tests/)
- 真实 Stage 0 GPU 产物：[experiments/stage0_smoke_d2_seed42/](file:///d:/FinReason/experiments/stage0_smoke_d2_seed42/)（含真实 `adapter_model.safetensors`、`run_metadata.json`、`training_log.jsonl`、`dev_eval_hf.json`、`gsm8k_dev_30_hf.json`、`smoke_retention.json`）
- Stage 0 报告群：[paper_reproduction_mapping.md](file:///d:/FinReason/reports/stage0/paper_reproduction_mapping.md)、[data_audit.md](file:///d:/FinReason/reports/stage0/data_audit.md)、[baseline_dev.json](file:///d:/FinReason/reports/stage0/baseline_dev.json)、[smoke_test_report.md](file:///d:/FinReason/reports/stage0/smoke_test_report.md)、[compute_profile.json](file:///d:/FinReason/reports/stage0/compute_profile.json)、[budget_projection.json](file:///d:/FinReason/reports/stage0/budget_projection.json)、[compute_ledger.csv](file:///d:/FinReason/reports/stage0/compute_ledger.csv)
