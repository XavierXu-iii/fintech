from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from learn_per_label_router_thresholds import (  # noqa: E402
    load_gold,
    load_predictions,
    make_routed_rows,
    route_metrics,
    write_routed_csv,
)
from route_topk_predictions import load_guard_config  # noqa: E402


def entropy(probs: list[float]) -> float:
    vals = [max(1e-12, float(p)) for p in probs]
    total = sum(vals)
    vals = [p / total for p in vals]
    return float(-sum(p * np.log(p) for p in vals))


def load_payload_features(path: Path) -> dict[int, dict[str, Any]]:
    out = {}
    for payload in load_predictions(path):
        topk = sorted(payload["top_k_predictions"], key=lambda item: int(item.get("rank", 999)))
        confs = [float(item["confidence"]) for item in topk]
        labels = [str(item["hs_big_class"]).strip() for item in topk]
        row_id = int(payload["row_id"])
        out[row_id] = {
            "top1_confidence": confs[0] if len(confs) > 0 else 0.0,
            "top2_confidence": confs[1] if len(confs) > 1 else 0.0,
            "top3_confidence": confs[2] if len(confs) > 2 else 0.0,
            "top4_confidence": confs[3] if len(confs) > 3 else 0.0,
            "top5_confidence": confs[4] if len(confs) > 4 else 0.0,
            "margin12": (confs[0] - confs[1]) if len(confs) > 1 else 0.0,
            "margin23": (confs[1] - confs[2]) if len(confs) > 2 else 0.0,
            "entropy": entropy(confs),
            "top1_label": labels[0] if len(labels) > 0 else "",
            "top2_label": labels[1] if len(labels) > 1 else "",
            "top3_label": labels[2] if len(labels) > 2 else "",
            "top1_top2_pair": f"{labels[0]}=>{labels[1]}" if len(labels) > 1 else labels[0],
        }
    return out


def load_text_lengths(path: Path) -> dict[int, dict[str, float]]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            text = str(row.get("llm_text", ""))
            row_id = int(row["row_id"])
            out[row_id] = {
                "text_len": float(len(text)),
                "token_count": float(len(text.split())),
            }
    return out


def make_feature_rows(
    routed_rows: list[dict[str, Any]],
    payload_features: dict[int, dict[str, Any]],
    text_features: dict[int, dict[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    rows = []
    y = []
    for row in routed_rows:
        if row["base_route"] != "direct_top1":
            continue
        row_id = row["row_id"]
        features = {**payload_features[row_id], **text_features.get(row_id, {})}
        rows.append(features)
        y.append(1 if row["topk_labels"][:1] == [row["gold"]] else 0)
    return rows, np.array(y, dtype=int)


def build_model(kind: str) -> Pipeline:
    numeric_features = [
        "top1_confidence",
        "top2_confidence",
        "top3_confidence",
        "top4_confidence",
        "top5_confidence",
        "margin12",
        "margin23",
        "entropy",
        "text_len",
        "token_count",
    ]
    categorical_features = ["top1_label", "top2_label", "top3_label", "top1_top2_pair"]
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("scale", StandardScaler())]), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), categorical_features),
        ]
    )
    if kind == "logistic":
        classifier = LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=2000,
            random_state=20260514,
        )
    elif kind == "rf":
        classifier = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=20260514,
            n_jobs=-1,
        )
    elif kind == "hgb":
        # HistGradientBoosting cannot consume sparse one-hot output via this pipeline reliably,
        # so keep the tree baseline as RandomForest and use logistic as the calibrated default.
        classifier = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.04,
            l2_regularization=0.1,
            random_state=20260514,
        )
    else:
        raise ValueError(f"Unsupported model kind: {kind}")
    return Pipeline([("preprocess", preprocessor), ("classifier", classifier)])


def choose_threshold(scores: np.ndarray, y_true: np.ndarray, target_accuracy: float) -> dict[str, Any]:
    options = []
    for threshold in sorted(set(float(score) for score in scores)):
        accepted = scores >= threshold
        if not accepted.any():
            continue
        acc = float(y_true[accepted].mean())
        if acc >= target_accuracy:
            options.append(
                {
                    "threshold": threshold,
                    "accepted_rows": int(accepted.sum()),
                    "accepted_accuracy": acc,
                    "accepted_errors": int((1 - y_true[accepted]).sum()),
                }
            )
    if not options:
        return {
            "threshold": float("inf"),
            "accepted_rows": 0,
            "accepted_accuracy": None,
            "accepted_errors": None,
        }
    return max(options, key=lambda item: (item["accepted_rows"], -item["threshold"]))


def apply_meta_gate(
    routed_rows: list[dict[str, Any]],
    payload_features: dict[int, dict[str, Any]],
    text_features: dict[int, dict[str, float]],
    model: Pipeline,
    threshold: float,
) -> list[dict[str, Any]]:
    out = []
    direct_feature_rows = []
    direct_indices = []
    for idx, row in enumerate(routed_rows):
        routed = dict(row)
        routed["route"] = row["base_route"]
        routed["meta_accept_score"] = None
        out.append(routed)
        if row["base_route"] == "direct_top1":
            direct_indices.append(idx)
            direct_feature_rows.append({**payload_features[row["row_id"]], **text_features.get(row["row_id"], {})})
    if direct_feature_rows:
        scores = model.predict_proba(pd.DataFrame(direct_feature_rows))[:, 1]
        for idx, score in zip(direct_indices, scores):
            out[idx]["meta_accept_score"] = float(score)
            if score < threshold:
                out[idx]["route"] = "topk_assist"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-accuracy", type=float, default=0.99)
    parser.add_argument("--model-kind", choices=["logistic", "rf"], default="logistic")
    parser.add_argument(
        "--report-out",
        type=Path,
        default=SPLIT_DIR / "learned_meta_accept_router_report.json",
    )
    args = parser.parse_args()

    guard_config = load_guard_config(SPLIT_DIR / "router_refined_targeted_topk_config.json")
    oof_pred = SPLIT_DIR / "trained_hf_ensemble_oof_top5_train_output.jsonl"
    test_pred = SPLIT_DIR / "trained_hf_ensemble_top5_test_output.jsonl"
    oof_rows = make_routed_rows(
        load_predictions(oof_pred),
        load_gold(SPLIT_DIR / "silver_labeled_train.csv"),
        guard_config,
        5,
    )
    test_rows = make_routed_rows(
        load_predictions(test_pred),
        load_gold(SPLIT_DIR / "silver_labeled_test_gold.csv"),
        guard_config,
        5,
    )
    oof_payload_features = load_payload_features(oof_pred)
    test_payload_features = load_payload_features(test_pred)
    train_text_features = load_text_lengths(SPLIT_DIR / "silver_labeled_train.csv")
    test_text_features = load_text_lengths(SPLIT_DIR / "silver_labeled_test_gold.csv")

    x_train, y_train = make_feature_rows(oof_rows, oof_payload_features, train_text_features)
    model = build_model(args.model_kind)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260514)
    x_train_frame = pd.DataFrame(x_train)
    oof_scores = cross_val_predict(model, x_train_frame, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold_info = choose_threshold(oof_scores, y_train, args.target_accuracy)
    model.fit(x_train_frame, y_train)
    routed_test = apply_meta_gate(
        test_rows,
        test_payload_features,
        test_text_features,
        model,
        float(threshold_info["threshold"]),
    )
    out_csv = args.report_out.with_suffix(".test_routed.csv")
    write_routed_csv(out_csv, routed_test)

    try:
        auc = float(roc_auc_score(y_train, oof_scores))
    except ValueError:
        auc = None
    report = {
        "target_accuracy": args.target_accuracy,
        "model_kind": args.model_kind,
        "meta_train_rows": len(x_train),
        "meta_train_positive_rate": float(y_train.mean()),
        "meta_oof_auc": auc,
        "threshold_info": threshold_info,
        "base_router_metrics": route_metrics([{**row, "route": row["base_route"]} for row in test_rows]),
        "test_meta_router_metrics": route_metrics(routed_test),
        "outputs": {"test_routed_csv": str(out_csv), "report": str(args.report_out)},
    }
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "threshold_info": threshold_info,
                "meta_oof_auc": auc,
                "test": report["test_meta_router_metrics"]["operating_summary"],
                "report": str(args.report_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
