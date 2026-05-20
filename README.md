# Cargo Description HS Big-Class Classifier

本仓库是金融科技课程项目的可交付代码包，用于把货物自由文本描述分到海关大类，并先分流再评估：

- `direct_top1`: 高置信样本自动直出 Top-1。
- `topk_assist`: 不直出，但给 Top-k 候选辅助人工选择。
- `manual_review`: 候选也不够稳，完整人工复核。

所有离线准确率都是相对于 HS Code 派生银标签的一致率，不等同于人工金标准确率。

## Final Result

测试集为 `3,081` 条银标签样本。

| 方法 | Top-1 | Top-3 | Top-5 | 说明 |
| --- | ---: | ---: | ---: | --- |
| MiMo baseline | 77.99% | 94.13% | - | 外部 LLM baseline |
| 无数据增强监督模型 | 83.45% | 94.48% | - | TF-IDF + LogisticRegression |
| HF 数据增强监督模型 | 85.04% | 95.03% | - | 加入外部增强数据 |
| HF 增强 + ensemble | 85.30% | 95.07% | 97.50% | 最终分类器底座 |

推荐分流版本：`trained_hf_ensemble_high_coverage_985`

| 分流 | 数量 | 占比 | 关键指标 |
| --- | ---: | ---: | --- |
| direct_top1 | 1,606 | 52.13% | Top-1 一致率 98.51% |
| topk_assist | 970 | 31.48% | Top-5 命中率 98.45% |
| manual_review | 505 | 16.39% | 不自动采纳 |

## Repository Layout

```text
.
|-- scripts/                         # 训练、评估、预测、分流、画图脚本
|-- models/                          # 已导出的 sklearn joblib 模型工件
|-- configs/                         # 分流器 guard 配置
|-- data/hf_data/                    # 最终使用的外部增强数据
|-- outputs/llm_labeling_splits/     # 银标签拆分、最终预测、报告、图表
|-- prompts/                         # MiMo/LLM 标注 prompt
|-- docs/                            # 项目报告和图
|-- environment/                     # 环境记录
|-- requirements.txt
`-- README.md
```

三份原始 Excel 已按交付要求排除，没有上传到仓库。现有模型、银标签拆分和评估结果已经包含在仓库中，可以直接复现实验的预测与分流链路。

## Setup

推荐 Python 3.12。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果使用 conda：

```powershell
conda env create -f environment\environment.yml
conda activate cargo-hs-classifier
```

## Use Exported Model

用最终 ensemble 模型生成 Top-5：

```powershell
python scripts\predict_with_model_artifact.py --model models\hf_ensemble_top5.joblib --input outputs\llm_labeling_splits\silver_labeled_test_input.jsonl --output outputs\llm_labeling_splits\artifact_hf_ensemble_top5_test_output.jsonl --top-n 5
```

接推荐分流器：

```powershell
python scripts\route_topk_predictions.py --pred outputs\llm_labeling_splits\artifact_hf_ensemble_top5_test_output.jsonl --guard-config outputs\llm_labeling_splits\router_refined_targeted_topk_config.json --direct-margin 0.734845 --max-candidates 5 --out-jsonl outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985_routed_predictions.jsonl --out-csv outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985_routed_predictions.csv --route-prefix outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985 --report outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985_router_report.json
```

## Reproduce Training

如需从原始 Excel 重新生成银标签拆分，请先把三份 Excel 放到项目根目录，再运行：

```powershell
python scripts\prepare_llm_labeling_splits.py
```

无增强 baseline：

```powershell
python scripts\train_topk_text_classifier.py
```

HF 增强 baseline：

```powershell
python scripts\train_topk_text_classifier.py --optimized-default-outputs --silver-weight 2.0 --c-value 4.0
```

最终 ensemble Top-5：

```powershell
python scripts\train_hf_ensemble_classifier.py --top-n 5 --pred-out outputs\llm_labeling_splits\trained_hf_ensemble_top5_test_output.jsonl --report-out outputs\llm_labeling_splits\trained_hf_ensemble_top5_eval_report.json --summary-out outputs\llm_labeling_splits\trained_hf_ensemble_top5_training_summary.json
```

重新导出 `models/`：

```powershell
python scripts\export_final_model_artifacts.py --out-dir models
```

## MiMo Baseline

`api_mimo.txt` 不包含在仓库中。复跑 MiMo 时，在本地根目录新建 `api_mimo.txt`，只写 API key，不要提交到 GitHub。

```powershell
python scripts\run_mimo_llm_labeling.py
```

## Important Files

- `models/hf_ensemble_top5.joblib`: 最终分类器底座。
- `models/model_registry.json`: 模型工件登记和推荐分流器元数据。
- `outputs/llm_labeling_splits/method_performance_summary.md`: 方法对比总结。
- `outputs/llm_labeling_splits/trained_hf_ensemble_high_coverage_985_router_report.json`: 推荐分流结果。
- `outputs/llm_labeling_splits/three_bucket_breakdown.md`: 三档分流表格诊断。
- `outputs/llm_labeling_splits/method_ablation_nature_style.png`: 方法消融图。

## GitHub Notes

包内不含 API key、三份原始 Excel、`__pycache__`、运行日志和旧的大型中间 zip。模型和数据文件单个都低于 GitHub 100MB 硬限制；如果使用网页上传遇到 25MB 限制，请用 Git CLI 或 GitHub Desktop。
