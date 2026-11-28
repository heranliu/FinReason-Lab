# Stage 0 文献核查与复现映射表 (`paper_reproduction_mapping.md`)

> 定位声明：本项目是对核心后训练方法的**缩小规模复现与迁移研究**（`Qwen/Qwen3-1.7B` + LoRA + FinQA 公开数据集 + 客观规则评分），而非对原论文模型规模、训练数据规模、完整基准或 LLM-as-a-Judge 协议的等比例复现。

## 1. 核心文献复现映射表

| 文献 | 原文关键设定（核验来源：arXiv HTML 正文） | 本项目吸收与迁移设定 | 本项目不复现部分与差异说明 |
|---|---|---|---|
| **ODA-Fin** ([arXiv:2603.07223v1](https://arxiv.org/abs/2603.07223)) | `ODA-Fin-SFT-318k`（`qwen3-235b-thinking` 蒸馏 + 验证过滤）；`ODA-Fin-RL-12k` 难度感知 RL；`Qwen3-8B` 全量训练；9 项金融基准评测。 | 吸收"先验证推理过程正确性再用于 SFT"及"强 SFT 起步、可选小规模可验证 RL（P2）"的实验思路。 | 不复现 318k 合成蒸馏数据、235B 教师生成、8B 全参数多卡训练及 12k RL 规模；首轮用 FinQA gold program 确定性派生 D2。 |
| **Kaplan et al.** ([arXiv:2604.15574v1](https://arxiv.org/abs/2604.15574)) | Eq.(1)–(2): `L_distill = E[ (tau^2 / |M(y)|) * sum_{j in M(y)} KL(softmax(z_teacher,j / tau) || softmax(z_student,j / tau)) ]`；`M(y)` 为非 padding 位置；Appendix D 消融快照轮次 `i`（`i=0` 未适应格式较慢，`i=1` 最佳）、权重 `lambda`、温度 `tau`。 | 吸收**前向 KL** `KL(p_T || p_S)` 形式、`tau^2` 温度缩放及分布漂移抑制目标；用于理解为何 SFT 导致旧知识退化及为何非思考训练也会产生格式/行为迁移。 | 不复现原论文 SLiCK / 合成实体记忆任务及全参数模块冻结消融矩阵；主实验先固定 `i=0` 通用指令模型作为冻结教师（因 `Qwen3-1.7B` 已具备对话与指令格式能力）。 |
| **Data-Centric Post-Training** ([arXiv:2609.10113v1](https://arxiv.org/abs/2609.10113), **Paper 3**) | Sec 4.2: 学生与冻结教师均从同一起始 checkpoint 初始化；`L = 0.2 * L_CE + 0.8 * L_KD`；`tau = 1.0`；FP32 512-token 分块计算。<br>Sec 4.3: 线性权重插值（WiSE-FT 风格），`w = 0.5`。<br>Sec 5.1: 778 题 FINESSE-Bench 子集（含 114 FinQA），由 GPT-5.2 裁判评分。 | 直接迁移核心三件套：普通 SFT (E02)、固定权重自蒸馏 `lambda=0.8, tau=1.0, chunk=512` (E04)、与起始模型线性插值 (E05，在 dev 上扫描 `gamma in {0, 0.25, 0.5, 0.75, 1}`)。 | 1. 底座改为 `Qwen3-1.7B` + LoRA（非 Qwen3.5-4B/35B-A3B 或 Gemma-4-12B-IT 全参）；<br>2. 数据改为 FinQA D2 配对数据；<br>3. 评分改用受限规则与数值/似然客观评分，不用 GPT-5.2 裁判；<br>4. 域外保留测试排除 FINESSE 中的 114 道 FinQA；<br>5. 增加配对 3 种子统计检验。 |
| **FinQA** ([arXiv:2109.00122](https://arxiv.org/abs/2109.00122)) | 真实 S&P 500 财报文本 + 表格；含 `gold_inds`、`program`、`exe_ans`；MIT 协议。 | 使用官方 `train`/`dev`/`public test`；以 `gold_inds` 构造 Oracle 主条件，以受限执行器核对 `program` 与 `exe_ans` 一致性后派生 D2。 | 不复现原作 retriever + program generator 双阶段架构。 |
| **LoRA / WiSE-FT** ([2106.09685](https://arxiv.org/abs/2106.09685) / [2109.01903](https://arxiv.org/abs/2109.01903)) | `W = W0 + (alpha/r) B @ A`；权重空间线性插值 `(1-alpha)W0 + alpha W_ft`。 | 在 LoRA 空间等价实现 `W_gamma = W0 + gamma * (alpha/r) B @ A`（仅缩放 `B` 或合并后增量，避免 `gamma^2` 错误）。 | 不展开大范围超参或跨多种 MergeKit 非线性合并方法竞赛。 |

## 2. Paper 3 关键公式核对与未明示细节处理

从 [arXiv:2609.10113v1](https://arxiv.org/html/2609.10113v1) 第 4.2、4.3、5.1 节正文直接核实到以下事实，并据此明确本项目的实现约定：

1. **已核实细节**：
   - 教师：起始模型（`i=0`）的冻结副本。
   - 混合权重：`0.8 * L_KD + 0.2 * L_CE`（即 `lambda = 0.8`）。
   - 温度：`tau = 1.0`。
   - 数值精度与分块：FP32、512-token chunking。
   - 模型合并：WiSE-FT 线性插值，`w = 0.5`。
   - FINESSE-Bench 778 题构成：CFA L1 (117) + CFA L2 (110) + CMT L2 (117) + VLigaBench-ru (109) + Trading_TA (96) + Trading_derivatives (115) + **FinQA (114)** = 778。
2. **Paper 3 正文未明示的细节与本项目约定**：
   - **KL 方向**：Paper 3 第 4.2 节引用 Kaplan et al. [8] 但未单独写出公式；Kaplan et al. Eq.(2) 明确采用**前向 KL** $\mathrm{KL}(p_T \,\|\, p_S) = \sum_v p_T(v)(\log p_T(v) - \log p_S(v))$。本项目在 `src/finreason_lab/losses.py` 中明确实现前向 KL，并在单元测试中验证其与反向 KL 在非对称分布上的差异。
   - **Token 掩码范围**：Paper 3 未明确说明 KL 是否仅作用于 assistant 回复 token 或包含 prompt token。本项目默认令 `L_KD` 与 `L_SFT` 使用**完全一致的有效 assistant 监督位置集合 $M$**（对 user prompt、空 `<think>\n\n</think>\n\n` 前缀与 padding 均设 `label = -100`），并按批内有效监督 token 数 `|M|` 取平均。
   - **LoRA 等价性**：原文多为全参数 SFT/合并；本项目使用 LoRA (`r=16, alpha=32`)，教师通过 `model.disable_adapter()` 复用同一冻结底座计算无梯度前向，插值直接在 `DeltaW = (alpha/r) B @ A` 上乘以 `gamma`。
   - **多种子证据边界**：Paper 3 第 5.3 节未报告多种子均值与方差（不因此断定其实际仅运行一次，仅将其列为原文统计证据局限）；本项目在主研究计划中预注册了 `seed = 42, 123, 2026` 的配对复跑设计。
