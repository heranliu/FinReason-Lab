# FinReason-Lab 核心原理与代码导读（对应研究协议第 16 节）

本文档按协议第 16 节个人掌握要求，逐项梳理本仓库核心算法的数据流、数学公式、Tensor Shape 与代码落点。

---

## 1. Transformer 前向传播与 Causal Mask

- **输入与输出**：给定 token ID 序列 `input_ids` 形状 $(B, T)$ 与 `attention_mask` 形状 $(B, T)$（有效 token 为 `1`，padding 为 `0`），`Qwen3ForCausalLM` 输出 `logits` 形状为 $(B, T, V)$，其中 `Qwen3-1.7B` 的隐藏维 $d = 2048$、层数 $L = 28$、词表大小 $V = 151936$。
- **Causal Mask**：自注意力只允许位置 $t$ 关注 $\le t$ 的上下文位置，屏蔽未来 token，从而使 `logits[:, t, :]` 仅依赖 $x_{\le t}$，用于预测下一 token $x_{t+1}$。

## 2. Next-Token Cross-Entropy 与 `-100` Label Mask

- **代码落点**：[build_non_thinking_example](file:///d:/FinReason/src/finreason_lab/data.py#L204-L240)、[masked_cross_entropy](file:///d:/FinReason/src/finreason_lab/losses.py#L20-L44)
- **模板与掩码机制**：
  - `Qwen/Qwen3-1.7B` 在 `enable_thinking=False` 时，chat template 会在末尾插入 `<|im_start|>assistant\n<think>\n\n</think>\n\n`。
  - 我们将整个 prompt（含上述空 `<think>` 块）的标签全部设为 `-100`，仅对助手正式回答与终止符 `<|im_end|>` 保留真实 token ID。
- **Causal Shift（错位对齐）**：
  - `shift_logits = logits[:, :-1, :]` 形状 $(B, T-1, V)$
  - `shift_labels = labels[:, 1:]` 形状 $(B, T-1)$
  - 有效位置集合 $M = \{(b, t) : \text{shift\_labels}[b, t] \neq -100\}$：
    $$\mathcal{L}_{\text{SFT}} = -\frac{1}{|M|} \sum_{(b,t)\in M} \log p_{\text{student}}(y_{t+1} \mid y_{\le t})$$
- **单元测试**：[test_masked_cross_entropy_hand_calculated_and_padding_invariance](file:///d:/FinReason/tests/test_losses_and_distill.py#L36-L65) 与 [test_qwen3_non_thinking_mask_and_truncation_detection](file:///d:/FinReason/tests/test_verify_and_data.py#L100-L129)。

## 3. LoRA 矩阵分解与参数冻结

- **代码落点**：[run_sft](file:///d:/FinReason/src/finreason_lab/sft.py#L180-L245)
- **数学原理**：冻结底座权重 $W_0 \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$，旁路分解为低秩矩阵 $A \in \mathbb{R}^{r\times d_{\text{in}}}$、$B \in \mathbb{R}^{d_{\text{out}}\times r}$（$r=16, \alpha=32$）：
  $$W = W_0 + \frac{\alpha}{r} B A$$
  作用模块覆盖注意力 `q/k/v/o_proj` 与 FFN `gate/up/down_proj`。训练前后通过 `_base_param_checksum` 验证 $W_0$ 严格不变，且适配器权重在保存与磁盘重载后 logit 最大偏差在测试中 $< 10^{-5}$。

## 4. 优化器更新、梯度累积与裁剪

- **代码落点**：[run_sft](file:///d:/FinReason/src/finreason_lab/sft.py#L247-L335)
- 仅将 `requires_grad=True` 的 LoRA 参数传给 `AdamW`（`lr=5e-5`，cosine learning rate schedule，`warmup_ratio=0.05`）。
- 当 `micro_batch_size=2`、`grad_accum_steps=4` 时，每积累 4 个 micro-batch（有效 batch=8）进行一次梯度裁剪（`max_grad_norm=1.0`）与参数更新；最后一个不足整批的尾步按实际 `micro_in_step` 归一化。

## 5. 固定权重自蒸馏：前向 KL、温度缩放与 FP32 分块

- **代码落点**：[masked_kl_divergence](file:///d:/FinReason/src/finreason_lab/losses.py#L47-L94)、[self_distillation_loss](file:///d:/FinReason/src/finreason_lab/losses.py#L97-L127)
- **公式（对齐 Kaplan et al. Eq. 2 与 Paper 3 Sec 4.2）**：
  $$p_T = \mathrm{softmax}(z_T / \tau), \quad p_S = \mathrm{softmax}(z_S / \tau)$$
  $$\mathcal{L}_{\text{KD}} = \frac{\tau^2}{|M|} \sum_{t\in M} \sum_{v=1}^V p_T(v)\big(\log p_T(v) - \log p_S(v)\big)$$
  $$\mathcal{L}_{\text{total}} = (1 - \lambda)\mathcal{L}_{\text{SFT}} + \lambda\mathcal{L}_{\text{KD}}, \quad \lambda=0.8,\ \tau=1.0$$
- **实现细节**：
  - 使用**前向 KL** $\mathrm{KL}(p_T \,\|\, p_S)$（mode-covering），强迫学生分布覆盖教师概率质量高的区域；已在 [test_masked_kl_forward_direction_temperature_and_chunking](file:///d:/FinReason/tests/test_losses_and_distill.py#L68-L108) 中手工验证其与反向 KL 在非对称分布上数值不等。
  - 在有效监督位置张量 $(|M|, V)$ 上以 `chunk_size=512` 切片转 `float32` 计算 `log_softmax`，防止半精度下溢与大词表瞬时显存尖峰（注意：分块降低的是损失计算峰值显存，并不能消除前向已产出的全量 logits 张量）。

## 6. 冻结教师前向与 `disable_adapter()` 隔离

- **代码落点**：[disabled_lora_eval](file:///d:/FinReason/src/finreason_lab/distill.py#L13-L32)、[teacher_forward_logits](file:///d:/FinReason/src/finreason_lab/distill.py#L35-L45)
- 无需在显存中复制第二份 1.7B 底座权重：教师前向在 `torch.no_grad()` 与 `model.eval()`（关闭 dropout）下调用 `model.disable_adapter()`，仅使用冻结底座 $W_0$ 计算 `z_T.detach()`；结束后在 `try/finally` 块中恢复 `model.train()` 与 LoRA 激活状态，随后学生开启适配器执行前向与反向传播。

## 7. LoRA 权重线性插值（`W_gamma = W0 + gamma * DeltaW`）

- **代码落点**：[interpolate_lora_state_dict](file:///d:/FinReason/src/finreason_lab/distill.py#L48-L63)、[select_best_gamma](file:///d:/FinReason/src/finreason_lab/distill.py#L96-L152)
- **常见错误规避**：若同时把 $A$ 和 $B$ 都乘 $\gamma$，有效增量会变成 $\frac{\alpha}{r}(\gamma B)(\gamma A) = \gamma^2 \Delta W$！正确做法是**仅将 `lora_B` 乘以 $\gamma$**（保持 `lora_A` 不变），从而严格实现：
  $$W_\gamma = W_0 + \gamma \left(\frac{\alpha}{r} B A\right)$$
  $\gamma=0$ 严格还原初始模型，$\gamma=1$ 严格还原完整 SFT 适配器。

## 8. 能力学习—保留四格指标与配对统计

- **代码落点**：[compute_learning_retention](file:///d:/FinReason/src/finreason_lab/retention.py#L31-L72)、[paired_bootstrap_ci](file:///d:/FinReason/src/finreason_lab/retention.py#L84-L157)、[mcnemar_test](file:///d:/FinReason/src/finreason_lab/retention.py#L75-L81)
- 在同一批测试题上对比基线正确性 $C_0$ 与训练后正确性 $C_1$，构造 $(n_{11}, n_{10}, n_{01}, n_{00})$：
  - 新能力获得率 $G = n_{01}/(n_{01}+n_{00})$
  - 原能力保留率 $R = n_{11}/(n_{11}+n_{10})$，行为退化率 $F = 1 - R$
  - 净准确率变化 $\Delta\text{Acc} = (n_{01} - n_{10})/N$
- FinQA 按文档前缀 `doc_id` 做配对 cluster bootstrap（考虑同份财报内多题相关性），GSM8K 按题做配对 bootstrap 与 McNemar 精确检验。

## 9. 实验控制与 Dev/Test 权限隔离

- **代码落点**：[enforce_split_guard](file:///d:/FinReason/src/finreason_lab/evaluate.py#L19-L31)、[build_cache_key](file:///d:/FinReason/src/finreason_lab/evaluate.py#L34-L55)
- `enforce_split_guard` 对任何含 `test`/`confirmatory`/`holdout` 的数据切分强制要求 `allow_confirmatory_test=True` 且显式传入 `frozen_config_hash`。
- `E02` 与 `E04` 共享完全相同的 D2 样本、Oracle 输入模板、LoRA 规格与配对随机种子，以隔离 KL 正则化的净增量。

## 10. GPU 成本模型与预算降级决策

- **代码落点**：[project_budget](file:///d:/FinReason/src/finreason_lab/cost_model.py#L8-L115)
- 根据 Stage 0 实测每 100 条 SFT 耗时、评测冷启动时间、HF/vLLM 生成吞吐与实际 `CU/h`，乘以安全缓冲系数（默认 `1.25`）推算 Stage 1–5 所需 CU，并自动匹配研究协议第 10.3 节的 Tier 0–3 降级方案。
