# LLM 标注实验拆分说明

本目录由 `scripts/prepare_llm_labeling_splits.py` 生成。

## 拆分口径

- 原始有效货物描述：28305 条
- 可映射为单一海关大类的银标签样本：6168 条
- 剔除少于 20 条的类别后，进入训练/测试拆分：6167 条，16 个大类
- 训练银标签：3086 条
- 隐藏测试银标签：3081 条
- 待 LLM 标注全集输入：28305 条
- 只需 LLM 补标/复核的输入：22137 条

## 文件说明

- `silver_labeled_train.csv`：给 LLM few-shot / 检索示例 / 微调使用的训练银标签。
- `silver_labeled_test_gold.csv`：隐藏测试集，包含银标签答案，用于最后算准确率；不要直接发给 LLM。
- `silver_labeled_test_input.jsonl`：隐藏测试集的无标签输入，发给 LLM 做离线验证。
- `to_annotate_all_input.jsonl`：全量待 LLM 标注输入，包含全部原始记录，但不含标签。
- `to_annotate_needs_llm_input.jsonl`：仅包含无 HS Code、跨大类冲突、HS Code 无法映射的记录，更适合正式补标。
- `fewshot_examples.jsonl`：每个大类最多 3 条 Top3 示例，可直接贴进 prompt 或用于检索；示例 top1 为银标签。
- `class_list.json`：可选海关大类列表。
- `split_summary.json`：本次拆分统计。

## 评价建议

先让 LLM 标注 `silver_labeled_test_input.jsonl`，再把输出与 `silver_labeled_test_gold.csv` 的 `silver_label` 比较。报告中应称为“相对于 HS Code 银标签的一致率”，不要称为人工真实准确率。

LLM 输出应为 JSONL；每行包含 `row_id`、`top_k_predictions`、`need_human_review`、`excluded_candidate`、`risk_level`、`reason`。`top_k_predictions` 默认给 3 个候选，按 `confidence` 从高到低排序。top1/top2 或 top2/top3 置信度差距小、语义混合、多货品混合时，应标记 `need_human_review: true`。

如果把 LLM 输出保存为 `outputs/llm_labeling_splits/llm_test_output.jsonl`，可运行：

```powershell
python scripts/evaluate_llm_labeling.py outputs/llm_labeling_splits/llm_test_output.jsonl
```

如果本机 `python` 命令不可用，可使用当前 Codex bundled Python：

```powershell
& "C:\Users\MLTZ\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" scripts\evaluate_llm_labeling.py outputs\llm_labeling_splits\llm_test_output.jsonl
```

它会输出 `top1_accuracy`、`top2_accuracy`、`top3_accuracy`、`top1_macro_f1`、`top1_weighted_f1`、`coverage_answered_class`、复核/弃权与非法标签统计、`top1_top2_margin` / `top2_top3_margin` 均值和中位数，以及 top-k 主要混淆类别。旧版只有 `hs_big_class` 的单一预测输出仍可评估为 top1。

## 分流评估

单独报告 Top1/Top2/Top3 不适合作为最终业务口径。当前推荐先把预测结果分成三路：

- `direct_top1`：可自动接受 Top1。
- `topk_assist`：Top1 不够稳，但 Top-k 候选有参考价值，进入候选辅助复核。
- `manual_review`：候选集本身不稳定，必须人工完整审核。

运行：

```powershell
& "C:\Users\MLTZ\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" scripts\route_topk_predictions.py --guard-config outputs\llm_labeling_splits\router_label_guard_config.json --out-jsonl outputs\llm_labeling_splits\trained_hf_ensemble_guarded_routed_predictions.jsonl --out-csv outputs\llm_labeling_splits\trained_hf_ensemble_guarded_routed_predictions.csv --route-prefix outputs\llm_labeling_splits\trained_hf_ensemble_guarded --report outputs\llm_labeling_splits\trained_hf_ensemble_guarded_router_report.json
```

当前 guarded 分流结果：

- `direct_top1`：1935 条，占 62.80%，Top1 一致率 97.31%。
- `topk_assist`：766 条，占 24.86%，Top3 命中率 93.99%。
- `manual_review`：380 条，占 12.33%，Top3 命中率 74.74%，应完整人工审核。

`router_label_guard_config.json` 中的类级 guard 来自当前验证集诊断：部分预测类在 normal direct tier 精度偏低，因此 normal 子档降入 `topk_assist`，只有 high 子档直接通过。该 guard 需要在人工金标准集上再次确认。
