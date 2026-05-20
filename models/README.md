# Model Artifacts

This directory contains the exported sklearn artifacts used by the final project pipeline.

## Files

- `no_augmentation_tfidf_logreg.joblib`: baseline trained only on the HS-code-derived silver labels.
- `hf_augmented_tfidf_logreg.joblib`: baseline trained on silver labels plus the selected HuggingFace-derived augmentation rows.
- `hf_ensemble_top5.joblib`: final classifier base. It is a weighted probability ensemble of three TF-IDF + LogisticRegression models.
- `model_registry.json`: artifact registry and recommended router metadata.

## Inference

Run Top-5 prediction:

```powershell
python scripts\predict_with_model_artifact.py --model models\hf_ensemble_top5.joblib --input outputs\llm_labeling_splits\silver_labeled_test_input.jsonl --output outputs\llm_labeling_splits\artifact_hf_ensemble_top5_test_output.jsonl --top-n 5
```

Then run the recommended router:

```powershell
python scripts\route_topk_predictions.py --pred outputs\llm_labeling_splits\artifact_hf_ensemble_top5_test_output.jsonl --guard-config outputs\llm_labeling_splits\router_refined_targeted_topk_config.json --direct-margin 0.734845 --max-candidates 5 --out-jsonl outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985_routed_predictions.jsonl --out-csv outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985_routed_predictions.csv --route-prefix outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985 --report outputs\llm_labeling_splits\artifact_hf_ensemble_high_coverage_985_router_report.json
```
