# Stage 0 数据审计报告 (`data_audit.md`)

## 1. 上游版本与权限隔离

- **FinQA**：[`czyssrs/FinQA`](https://github.com/czyssrs/FinQA) 固定提交 `0f16e2867befa6840783e58be38c9efb9229d742`，协议 **MIT**。
  - **测试集隔离**：Stage 0 仅下载并读取 `dataset/train.json` 与 `dataset/dev.json`；**未下载或读取 `dataset/test.json`**。`evaluate.py` 通过 `enforce_split_guard()` 在代码层拦截未授权的 `test`/`confirmatory` 评测。
- **FINESSE-Bench**：[`LimexAILab/FINESSE-Bench`](https://github.com/LimexAILab/FINESSE-Bench) 固定提交 `3ad5870a99a8598d2c8cae5746493adf9252da2a`，代码协议 **Apache-2.0**，数据协议为仓库 `DATASET_LICENSE`（CC BY-NC 4.0，仅作非商业学术研究参考）。
- **主模型与分词器**：`Qwen/Qwen3-1.7B` 固定提交 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`（Apache-2.0）。

## 2. FinQA 训练集与开发集全量审计

| 统计项 | `train.json` | `dev.json` | 说明 |
|---|---:|---:|---|
| 原始样本数 | 6,251 | 883 | 与官方公开规模一致 |
| 唯一文档数（`doc_id` 前缀） | 2,110 | 299 | 训练集与开发集 **0 篇共享 `doc_id`** |
| 组内 `(doc_id, 归一化问题)` 重复 | 57 | 7 | 跨集合归一化问题文本重合 17 条（均为不同公司通用问法） |
| 单位分布：`percent` / `scalar_other` / `currency` / `boolean` | 3,508 / 2,548 / 75 / 120 | 492 / 371 / 10 / 10 | 百分比题占比约 56% |
| 受限执行器 + 参考答案双重校验通过数 | **5,783 (92.51%)** | **811 (91.85%)** | 同时核对 `exe_ans` 与 `answer` 字符串一致性 |
| 排除样本总数 | 468 | 72 | 同时从 D1 与 D2 配对训练池排除 |

### 排除原因分布与过滤偏差说明
- `train.json` 排除 468 条：`program_vs_answer_mismatch` (427)、`table_target_not_found` (31)、`exe_ans_mismatch` (6)、`bool_discrepancy` (4)。
- `dev.json` 排除 72 条：`program_vs_answer_mismatch` (61)、`table_target_not_found` (8)、`exe_ans_mismatch` (3)。
- **过滤引起的题型与步数分布偏差（过滤前 vs 过滤后，详见 [stage1_manifest_meta.json](file:///d:/FinReason/data/manifests/stage1/stage1_manifest_meta.json)）**：
  - `train.json`（`6,251 -> 5,783`，保留率 92.51%）：单位占比 `percent` `56.12% -> 57.24%`、`scalar_other` `40.76% -> 39.48%`、`boolean` `1.92% -> 2.01%`、`currency` `1.20% -> 1.28%`；步数占比 `1step` `59.46% -> 60.23%`、`2step` `32.20% -> 32.41%`、`3plus` `8.33% -> 7.37%`（3 步及以上长程序题略易被过滤 -0.96pp）。
  - `dev.json`（`883 -> 811`，保留率 91.85%）：`percent` `55.72% -> 57.46%`、`scalar_other` `42.02% -> 40.07%`；`3plus` `8.27% -> 6.66%`。
- **40 条抽样复核（`data/manifests/stage0/finqa_spot_check_40.json`）关键发现**：
  1. FinQA 原始标注中约 6.8% 的样本存在 `program`/`exe_ans` 与 `answer` 字符串不一致（例如正负号相反、或百分比与比率相差 100 倍、或如 `PNC/2011/page_183.pdf-4` 中 `add(52,39)/39=2.333` 对应 `answer="33.3%"`），另有 `48` 条样本 `answer` 为空字符串但 `exe_ans` 非空。
  2. 为避免 D2 过程监督向模型注入"过程推导出 233% 但 `<answer>33.3%</answer>`"的矛盾轨迹，Stage 0 严格执行协议 4.5 节规定：将此类不一致样本同时排除 D1/D2 配对训练组。

## 3. Stage 0/1 冻结数据清单、E00 Few-Shot 与保留任务开发集

| 清单文件 | 来源与隔离边界 | 样本数 | SHA256 前缀 |
|---|---|---:|---|
| [finqa_stage0_train_100_d1.jsonl](file:///d:/FinReason/data/manifests/stage0/finqa_stage0_train_100_d1.jsonl) | FinQA `train`（与 D2 严格配对） | 100 | `6a342b6ee9ff` |
| [finqa_stage0_train_100_d2.jsonl](file:///d:/FinReason/data/manifests/stage0/finqa_stage0_train_100_d2.jsonl) | FinQA `train`（首轮 Smoke 预登记） | 100 | `9afa30c7656a` |
| [finqa_stage0_dev_50.jsonl](file:///d:/FinReason/data/manifests/stage0/finqa_stage0_dev_50.jsonl) | FinQA `dev`（分层抽样） | 50 | `11e4476a38d3` |
| [finqa_e00_fewshot_3.json](file:///d:/FinReason/data/manifests/stage0/finqa_e00_fewshot_3.json) | FinQA `train`（与 Stage 1/RL 互斥） | 3 | `dd7992f6fd87` |
| [finqa_stage1_train_1000_d1.jsonl](file:///d:/FinReason/data/manifests/stage1/finqa_stage1_train_1000_d1.jsonl) / [d2](file:///d:/FinReason/data/manifests/stage1/finqa_stage1_train_1000_d2.jsonl) | FinQA `train`（Stage 1 配对池） | 1,000 | `.../751f36c44d31` |
| [finqa_dev_quick_200.jsonl](file:///d:/FinReason/data/manifests/stage1/finqa_dev_quick_200.jsonl) | FinQA `dev`（Stage 1–3 开发筛选） | 200 | `fea68ce92b3d` |
| [finqa_rl_reserved_300_ids.json](file:///d:/FinReason/data/manifests/stage0/finqa_rl_reserved_300_ids.json) | FinQA `train`（与 SFT 池互斥的 GRPO 预留） | 300 | `731fd17e6643` |
| [gsm8k_stage0_dev_30.jsonl](file:///d:/FinReason/data/manifests/stage0/gsm8k_stage0_dev_30.jsonl) / [dev_quick_150](file:///d:/FinReason/data/manifests/stage1/gsm8k_dev_quick_150.jsonl) | 仅来自 `openai/gsm8k` `train`（绝不触碰 test） | 30 / 150 | `102cf396.../9137d04b...` |
| [gsm8k_replay_pool_500.jsonl](file:///d:/FinReason/data/manifests/stage1/gsm8k_replay_pool_500.jsonl) | `openai/gsm8k` `train`（与 dev 互斥的 Replay 备选） | 500 | `9dbe8f9c833d` |
| [finesse_clean_dev_30.jsonl](file:///d:/FinReason/data/manifests/stage0/finesse_clean_dev_30.jsonl) / [supplement_200](file:///d:/FinReason/data/manifests/stage1/finesse_clean_supplement_200.jsonl) | 5 个客观 MC 子集分层互斥切分（200 题带 `supplement_holdout` 锁） | 30 / 200 | `58d40130.../b672f07b...` |
| [mmlu_nonfin_val_50.jsonl](file:///d:/FinReason/data/manifests/stage0/mmlu_nonfin_val_50.jsonl) + [fewshot_dev](file:///d:/FinReason/data/manifests/stage0/mmlu_nonfin_fewshot_dev.json) | `cais/mmlu` 5 非金融学科 `validation` + `dev` | 50 + 25 | `c770779e.../615ee236...` |

## 4. 真实 `Qwen/Qwen3-1.7B` 分词长度与证据保留审计（Stage 0 n=100 与 Stage 1 n=1,000）

使用固定 Revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` 的真实分词器与 `enable_thinking=False` 模板实测：

| 条件（样本量） | Min | P50 | P95 | Max | Mean | <=1024 覆盖 | <=2048 覆盖 | <=4096 覆盖 | 关键证据存活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 0 Oracle D1 (n=100) | 135 | 196 | 398 | 556 | 216.06 | 100% | 100% | 100% | 100% (@1024/2048) |
| Stage 0 Oracle D2 (n=100) | 171 | 260 | 472 | 623 | 276.81 | 100% | 100% | 100% | 100% (@1024/2048) |
| Stage 1 Oracle D1 (n=1,000) | 115 | 199 | 400 | 799 | 225.18 | 100% | 100% | 100% | 100% (@1024/2048) |
| Stage 1 Oracle D2 (n=1,000) | 153 | 265 | 481 | 948 | 286.64 | 100% | 100% | 100% | 100% (@1024/2048) |
| Stage 1 Context 输入 (n=1,000) | 234 | 1,043 | 1,599 | 3,287 | 1,068.63 | 47.2% | **98.7%** | **100%** | 58.8% (@1024), **99.3%** (@2048), **100%** (@4096) |

> 结论：主条件 Oracle D1/D2 在 `max_seq_len=2048` 下 1,000 条样本 **100% 无截断**（最大仅 948 token）；Context Evidence 在 `1024` 会丢失逾四成样本的证据，在 `2048` 覆盖 98.7%（证据存活 99.3%），在 `4096` 覆盖 100%。

## 5. FINESSE-Bench 排除、近重复审计与正式评测数据计划

已拉取固定版本 FINESSE-Bench 并完成 11 个子集（共 8,296 题）的结构与重合核查，详见 [finesse_exclusion_plan.json](file:///d:/FinReason/data/manifests/stage0/finesse_exclusion_plan.json) 与 [stage1_manifest_meta.json](file:///d:/FinReason/data/manifests/stage1/stage1_manifest_meta.json)：

- **明确排除出域外保留评测的子集**：
  - `finqa` (1,147 题)：直接域内来源重叠（Paper 3 778 题子集中包含 114 道 FinQA）。
  - `convfinqa` (1,488 题)：FinQA 对话衍生集。
  - `VLigaBench-ru` (324 题)：俄语题目，超出英文基线协议范围。
  - `Trading_TA` (413 题) 与 `Trading_derivatives` (544 题)：开放式长文本参考答案为主（单字母选项数为 0），无法在不引入 LLM Judge 的情况下客观自动评分。
  - `tatqa` (1,668 题)：单列作为可选外部金融表格泛化检查（不混入 FINESSE-clean 保留分）。
- **干净、可客观评分的域外金融保留候选池（2,712 题）**：
  - `cfa_like_level_1` (1,069)、`cfa_like_level_2` (293)、`cfa_like_level_3` (318)、`cfte_like_level_1` (781)、`cmt_like_level_2` (251) —— 全为单字母离散答案客观选择题。
  - **精确与近重复审计结果**：与 FinQA `train.json` 全部 6,251 题进行精确匹配及 3-word shingle Jaccard 相似度检索（阈值 `0.5`），**最大观测 Jaccard = `0.0548`，近重复命中数为 `0`**。
  - 已从中分层抽出彼此互斥的 `finesse_clean_dev_30.jsonl`（30 题开发集）与 `finesse_clean_supplement_200.jsonl`（200 题锁定补充测试集，受 `enforce_split_guard` 保护）。
- **正式测试集版本计划（Stage 0 均未读取）**：FinQA public test (`0f16e286...`, 1,147 题)、GSM8K main test (`openai/gsm8k@740312ad...`, 1,319 题)、MMLU 非金融学科 (`cais/mmlu@c30699e8...`, 100–200 题条件对数似然)。
