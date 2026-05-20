# Package Manifest

Created for GitHub handoff on 2026-05-20.

## Included

- Final sklearn model artifacts in `models/`.
- Training, evaluation, prediction, routing, plotting, and MiMo scripts in `scripts/`.
- Final route guard configs in `configs/` and `outputs/llm_labeling_splits/`.
- Silver-label train/test splits and final reports in `outputs/llm_labeling_splits/`.
- Final HF augmentation CSV and metadata in `data/hf_data/`.
- Raw Excel files in the repository root and `data/raw/`.
- Project report files in `docs/`.

## Not Included

- `api_mimo.txt` and any API key.
- `__pycache__` or Python bytecode.
- Run logs and smoke-test outputs.
- Older intermediate zip bundles.

## Final Pipeline

`models/hf_ensemble_top5.joblib` -> `scripts/predict_with_model_artifact.py` -> `scripts/route_topk_predictions.py` with `router_refined_targeted_topk_config.json` and `--direct-margin 0.734845`.
