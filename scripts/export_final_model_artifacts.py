from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[0]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

sys.path.insert(0, str(SCRIPT_DIR))

import experiment_hf_strategies as exp  # noqa: E402
import train_hf_ensemble_classifier as ensemble_script  # noqa: E402
import train_topk_text_classifier as topk_script  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def dump_artifact(path: Path, payload: dict[str, object]) -> dict[str, object]:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path, compress=3)
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "artifact_type": payload.get("artifact_type"),
        "model_name": payload.get("model_name"),
    }


def export_no_augmentation(out_dir: Path) -> dict[str, object]:
    train = topk_script.load_csv(SPLIT_DIR / "silver_labeled_train.csv")
    model = topk_script.build_model(c_value=4.0)
    model.fit(train["llm_text"].tolist(), train["silver_label"].tolist(), classifier__sample_weight=[1.0] * len(train))

    report_path = SPLIT_DIR / "trained_top3_eval_report.json"
    payload = {
        "artifact_type": "sklearn_single_model",
        "model_name": "no_augmentation_tfidf_logreg",
        "created_at_utc": utc_now(),
        "description": "Baseline TF-IDF word/char n-gram LogisticRegression trained only on silver labels.",
        "model": model,
        "classes": list(model.named_steps["classifier"].classes_),
        "training": {
            "silver_rows": int(len(train)),
            "hf_rows": 0,
            "c_value": 4.0,
            "sample_weight": "1.0 for all silver rows",
        },
        "source_report": str(report_path.relative_to(PROJECT_ROOT)),
        "evaluation": read_json(report_path),
    }
    return dump_artifact(out_dir / "no_augmentation_tfidf_logreg.joblib", payload)


def export_hf_augmented(out_dir: Path) -> dict[str, object]:
    silver_train = topk_script.load_csv(SPLIT_DIR / "silver_labeled_train.csv")
    combined_train, sample_weight, training_summary = topk_script.build_training_frame(
        silver_train=silver_train,
        use_hf=True,
        hf_path=PROJECT_ROOT / "data" / "hf_data" / "product_to_cn_code_manual_selected.csv",
        reliability_mode="high_medium",
        silver_weight=2.0,
    )
    model = topk_script.build_model(c_value=4.0)
    model.fit(
        combined_train["llm_text"].tolist(),
        combined_train["silver_label"].tolist(),
        classifier__sample_weight=sample_weight,
    )

    report_path = SPLIT_DIR / "trained_hf_augmented_eval_report.json"
    payload = {
        "artifact_type": "sklearn_single_model",
        "model_name": "hf_augmented_tfidf_logreg",
        "created_at_utc": utc_now(),
        "description": "TF-IDF word/char n-gram LogisticRegression with HF-derived augmentation.",
        "model": model,
        "classes": list(model.named_steps["classifier"].classes_),
        "training": {**training_summary, "c_value": 4.0},
        "source_report": str(report_path.relative_to(PROJECT_ROOT)),
        "evaluation": read_json(report_path),
    }
    return dump_artifact(out_dir / "hf_augmented_tfidf_logreg.joblib", payload)


def export_hf_ensemble(out_dir: Path) -> dict[str, object]:
    silver = exp.read_split("silver_labeled_train.csv")
    hf = exp.load_hf(set(silver["silver_label"].unique()))

    hf_high_medium = hf[hf["final_reliability"].isin(["high", "medium"])].copy()
    hf_big_class_ok = hf[hf["big_class_training_ok"].astype(str) == "True"].copy()

    silver_model = exp.fit_model(silver, [1.0] * len(silver), 12.0)
    hm_train, hm_weights = ensemble_script.combined_hf_train(silver, hf_high_medium, 3.0)
    hm_model = exp.fit_model(hm_train, hm_weights, 8.0)
    big_train, big_weights = ensemble_script.combined_hf_train(silver, hf_big_class_ok, 4.0)
    big_model = exp.fit_model(big_train, big_weights, 4.0)

    report_path = SPLIT_DIR / "trained_hf_ensemble_top5_eval_report.json"
    summary_path = SPLIT_DIR / "trained_hf_ensemble_top5_training_summary.json"
    payload = {
        "artifact_type": "sklearn_probability_ensemble",
        "model_name": "hf_ensemble_top5",
        "created_at_utc": utc_now(),
        "description": "Weighted probability ensemble used as the final classifier base before routing.",
        "models": {
            "silver_C12": silver_model,
            "hf_high_medium_C8_silver3": hm_model,
            "hf_big_class_ok_C4_silver4": big_model,
        },
        "weights": ensemble_script.ENSEMBLE_CONFIG,
        "classes": list(silver_model.named_steps["classifier"].classes_),
        "training": {
            "silver_rows": int(len(silver)),
            "hf_high_medium_rows": int(len(hf_high_medium)),
            "hf_big_class_ok_rows": int(len(hf_big_class_ok)),
            "top_n": 5,
        },
        "source_report": str(report_path.relative_to(PROJECT_ROOT)),
        "source_summary": str(summary_path.relative_to(PROJECT_ROOT)),
        "evaluation": read_json(report_path),
        "training_summary": read_json(summary_path),
    }
    return dump_artifact(out_dir / "hf_ensemble_top5.joblib", payload)


def write_registry(out_dir: Path, artifacts: list[dict[str, object]]) -> None:
    router_report = read_json(SPLIT_DIR / "trained_hf_ensemble_high_coverage_985_router_report.json")
    registry = {
        "created_at_utc": utc_now(),
        "recommended_pipeline": {
            "classifier_artifact": "models/hf_ensemble_top5.joblib",
            "prediction_script": "scripts/predict_with_model_artifact.py",
            "router_script": "scripts/route_topk_predictions.py",
            "router_report": "outputs/llm_labeling_splits/trained_hf_ensemble_high_coverage_985_router_report.json",
            "operating_summary": router_report.get("operating_summary", {}),
            "routing_thresholds": router_report.get("thresholds", {}),
        },
        "baseline_artifacts": [
            "models/no_augmentation_tfidf_logreg.joblib",
            "models/hf_augmented_tfidf_logreg.joblib",
            "models/hf_ensemble_top5.joblib",
        ],
        "artifacts": artifacts,
    }
    (out_dir / "model_registry.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export final sklearn model artifacts used by the project.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()

    artifacts = [
        export_no_augmentation(out_dir),
        export_hf_augmented(out_dir),
        export_hf_ensemble(out_dir),
    ]
    write_registry(out_dir, artifacts)
    print(json.dumps({"out_dir": str(out_dir), "artifacts": artifacts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
