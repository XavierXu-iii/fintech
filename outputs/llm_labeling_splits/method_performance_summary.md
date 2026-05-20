# 方法表现总结

评估口径：`silver_labeled_test_gold.csv`，共 3,081 条银标签测试样本。这里的准确率是与 HS-code 派生银标签的一致率，不等同于人工金标准确率。

## 原始分类器能力

| 方法 | 主要产物 | Top-1 | Top-2 | Top-3 | Top-5 | 判断 |
|---|---|---:|---:|---:|---:|---|
| MiMo 直接标注 | `mimo_silver_test_eval_report.json` | 77.99% | 90.20% | 94.13% | - | 可作为外部 LLM baseline，但 Top-1 明显弱，不适合作为主模型或可靠 gate |
| 无增强监督模型 | `trained_top3_eval_report.json` | 83.45% | 91.63% | 94.48% | - | 比 MiMo 好，作为无数据增强 baseline |
| 数据增强监督模型 | `trained_hf_augmented_eval_report.json` | 85.04% | 92.08% | 95.03% | - | 增强有效，Top-1 提升约 1.59 个百分点 |
| 增强 + ensemble / Top-5 | `trained_hf_ensemble_top5_eval_report.json` | 85.30% | 92.24% | 95.07% | 97.50% | 当前最好的原始分类器底座 |

结论：原始分类器的 Top-1 上限目前在 85% 左右，不能直接全自动使用；必须依赖分流器把高置信样本直出，把不稳定区域交给 Top-k 或人工复核。

## 分流器表现

| 方法 | 主要产物 | 直出数 | 直出占比 | 直出 Top-1 | Top-k 数 | Top-k 占比 | Top-k Top-5 | 人工复核 | 判断 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| guarded baseline | `trained_hf_ensemble_guarded_top5_router_report.json` | 1,935 | 62.80% | 97.31% | 766 | 24.86% | 97.26% | 380 / 12.33% | 覆盖高，但直出准确率偏低 |
| refined targeted Top-5 | `trained_hf_ensemble_refined_targeted_top5_router_report.json` | 1,701 | 55.21% | 98.12% | 885 | 28.72% | 98.42% | 495 / 16.07% | 原先推荐点，Top-k 少一些 |
| 高覆盖 98.5 推荐版 | `trained_hf_ensemble_high_coverage_985_router_report.json` | 1,606 | 52.13% | 98.51% | 970 | 31.48% | 98.45% | 505 / 16.39% | 当前推荐默认版本：直出准确率提高，Top-k 仍可控 |
| 99+ margin | `trained_hf_ensemble_99plus_margin_top5_router_report.json` | 936 | 30.38% | 99.04% | 1,636 | 53.10% | 99.02% | 509 / 16.52% | 准确率高，但 Top-k 超过一半，不适合作为默认 |

当前选择：默认使用“高覆盖 98.5 推荐版”。如果更看重少 Top-k，可以退回 `refined targeted Top-5`；如果某些场景必须 99%+，才使用 `99+ margin` 作为保守模式。

## 99+ 相关尝试

| 方法 | 主要产物 | 直出数 | 直出占比 | 直出 Top-1 | Top-k 数 | Top-k 占比 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| per-label OOF 阈值 | `learned_per_label_router_t015_s0_m5.json` | 942 | 30.57% | 99.04% | 1,644 | 53.36% | 与全局 99+ 接近，Top-k 仍过大 |
| slice guard | `learned_slice_guard_a995_r10_e1.json` | 973 | 31.58% | 99.08% | 1,613 | 52.35% | 99+ 下略好，但仍无法解决 Top-k 过多 |
| meta accept RF | `learned_meta_accept_rf_a988.json` | 967 | 31.39% | 99.38% | 1,619 | 52.55% | 直出准确率最高，但覆盖太低 |
| candidate reranker | `candidate_reranker_gm985.json` | 946 | 30.70% | 98.73% | 1,640 | 53.23% | 没有可靠提升，反而削弱直出准确率 |

结论：在现有数据和特征下，99%+ 直出准确率基本会把 Top-k 推到 52%-53%。这与“不接受大量 Top-k”的业务约束冲突。

## MiMo 相关尝试

| 方法 | 主要产物 | 指标 | 结论 |
|---|---|---|---|
| MiMo 直接分类 | `mimo_silver_test_eval_report.json` | Top-1 77.99%，Top-3 94.13% | Top-1 过低，不可靠 |
| MiMo rescue gate 最好的一档 | `mimo_rescue_gate_scan.json` | 直出 1,436 / 46.61%，直出 Top-1 98.61%，Top-k 1,150 / 37.33% | 有一定补充价值，但 MiMo 原始一致率弱，暂不作为默认主方案 |

MiMo 可以保留为外部 LLM baseline 或少量争议样本的辅助信号，但不建议直接决定最终分类。

## 最终建议

1. 默认主线：`trained_hf_ensemble_high_coverage_985`。
   - 直出 52.13%，直出准确率 98.51%。
   - Top-k 31.48%，没有出现 99+ 模式下一半以上都要 Top-k 的问题。

2. 对照 baseline：
   - MiMo：外部 LLM baseline。
   - `trained_top3`：无数据增强 baseline。
   - `trained_hf_augmented`：数据增强 baseline。
   - `trained_hf_ensemble_top5`：增强 + ensemble 原始分类器 baseline。

3. 不建议作为默认：
   - 99+ margin / learned gate：Top-k 过大。
   - candidate reranker：没有带来稳定收益。
   - MiMo rescue：指标尚可，但依赖一个 Top-1 本身不可靠的外部模型，需人工金标再验证。
