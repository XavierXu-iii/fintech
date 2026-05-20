# 消融图说明

## 图文件

- `method_ablation_nature_style.png`
- `method_ablation_nature_style.pdf`
- `method_ablation_nature_style.svg`
- `method_ablation_metrics.csv`

## 图设计

图分为三个面板：

- Panel a：原始分类器消融。比较 MiMo、无增强监督模型、数据增强模型、数据增强 + ensemble。
- Panel b：分桶区分度。展示 confidence/margin 分桶后，各桶的覆盖率和桶内 Top-1 一致性。
- Panel c：分流器运行点。比较 guarded baseline、targeted router、当前推荐的 high-coverage 98.5 router。

没有把 99+ learned gate、candidate reranker、MiMo rescue 放进主图，因为它们对当前目标帮助有限：要么 Top-k 占比过高，要么收益不稳定。

## 主结果

| 消融阶段 | Top-1 | Top-3 | 说明 |
|---|---:|---:|---|
| MiMo | 77.99% | 94.13% | 外部 LLM baseline |
| Supervised | 83.45% | 94.48% | 无数据增强 baseline |
| + Augmentation | 85.04% | 95.03% | 数据增强带来主要增益 |
| + Ensemble | 85.30% | 95.07% | 原始分类器最佳底座 |

| 分桶 | 覆盖率 | 桶内 Top-1 | 累计直出 Top-1 | 说明 |
|---|---:|---:|---:|---|
| High | 47.32% | 98.08% | 98.08% | 可以作为高置信直出核心 |
| Normal | 19.25% | 90.05% | 95.76% | 单独质量明显下降，不宜无条件直出 |
| Candidate | 17.53% | 78.89% | 92.24% | 更适合 Top-k/复核 |
| Review | 15.90% | 48.57% | - | 应进入人工复核 |

| 分流器 | 直出占比 | 直出 Top-1 | Top-k 占比 | 说明 |
|---|---:|---:|---:|---|
| Guarded | 62.80% | 97.31% | 24.86% | 覆盖高，但直出准确率偏低 |
| Targeted | 55.21% | 98.12% | 28.72% | 原推荐点 |
| Recommended | 52.13% | 98.51% | 31.48% | 当前默认建议 |

## 建议图注

Classifier, bucket and router ablation on 3,081 silver-labelled test rows. Panel a shows the incremental gain from MiMo to supervised learning, data augmentation and ensemble modelling. Panel b stratifies predictions by confidence/margin buckets and reports bucket-level coverage and Top-1 agreement. Panel c shows the operating trade-off between direct auto-accept coverage and direct Top-1 agreement; bubble area indicates the share routed to Top-k review.
