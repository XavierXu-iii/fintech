from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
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


def load_context(path: Path) -> dict[int, str]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            out[int(row["row_id"])] = str(row.get("llm_text") or row.get("item_description") or "")
    return out


def load_payload_by_id(path: Path) -> dict[int, dict[str, Any]]:
    return {int(row["row_id"]): row for row in load_predictions(path)}


def candidate_rows(
    routed_rows: list[dict[str, Any]],
    payloads: dict[int, dict[str, Any]],
    context: dict[int, str],
) -> pd.DataFrame:
    rows = []
    for routed in routed_rows:
        row_id = int(routed["row_id"])
        payload = payloads[row_id]
        topk = sorted(payload["top_k_predictions"], key=lambda item: int(item.get("rank", 999)))
        top1_conf = float(topk[0]["confidence"]) if topk else 0.0
        top2_conf = float(topk[1]["confidence"]) if len(topk) > 1 else 0.0
        top3_conf = float(topk[2]["confidence"]) if len(topk) > 2 else 0.0
        top1_label = str(topk[0]["hs_big_class"]).strip() if topk else ""
        top2_label = str(topk[1]["hs_big_class"]).strip() if len(topk) > 1 else ""
        text = context.get(row_id, "")
        for item in topk:
            rank = int(item.get("rank", 0))
            label = str(item["hs_big_class"]).strip()
            confidence = float(item["confidence"])
            rows.append(
                {
                    "row_id": row_id,
                    "base_route": routed["base_route"],
                    "gold": routed["gold"],
                    "candidate_label": label,
                    "candidate_rank": rank,
                    "candidate_confidence": confidence,
                    "candidate_is_top1": int(rank == 1),
                    "top1_label": top1_label,
                    "top2_label": top2_label,
                    "top1_confidence": top1_conf,
                    "top2_confidence": top2_conf,
                    "top3_confidence": top3_conf,
                    "margin12": top1_conf - top2_conf,
                    "margin23": top2_conf - top3_conf,
                    "conf_gap_from_top1": top1_conf - confidence,
                    "text": text,
                    "candidate_text": f"{label} [SEP] {text}",
                    "is_correct_candidate": int(label == routed["gold"]),
                }
            )
    return pd.DataFrame(rows)


def build_reranker() -> Pipeline:
    numeric = [
        "candidate_rank",
        "candidate_confidence",
        "candidate_is_top1",
        "top1_confidence",
        "top2_confidence",
        "top3_confidence",
        "margin12",
        "margin23",
        "conf_gap_from_top1",
    ]
    categorical = ["candidate_label", "top1_label", "top2_label", "base_route"]
    preprocessor = ColumnTransformer(
        [
            (
                "text",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                ),
                "candidate_text",
            ),
            ("num", Pipeline([("scale", StandardScaler())]), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), categorical),
        ]
    )
    classifier = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=3000,
        solver="lbfgs",
        random_state=20260514,
    )
    return Pipeline([("preprocess", preprocessor), ("classifier", classifier)])


def select_best_candidates(candidate_frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    sorted_frame = candidate_frame.sort_values(
        ["row_id", score_col, "candidate_confidence"],
        ascending=[True, False, False],
    )
    return sorted_frame.groupby("row_id", as_index=False).head(1).copy()


def direct_rows_with_route(rows: list[dict[str, Any]], route_name: str) -> list[dict[str, Any]]:
    return [row for row in rows if row["route"] == route_name]


def apply_start_gate(rows: list[dict[str, Any]], start_gate: str) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        routed = dict(row)
        if start_gate == "base":
            routed["route"] = row["base_route"]
        elif start_gate == "global_margin_099":
            if row["base_route"] == "direct_top1":
                routed["route"] = "direct_top1" if row["top1_top2_margin"] >= 0.933 else "topk_assist"
            else:
                routed["route"] = row["base_route"]
        else:
            raise ValueError(f"Unsupported start gate: {start_gate}")
        out.append(routed)
    return out


def apply_promotions(
    rows: list[dict[str, Any]],
    best_candidates: pd.DataFrame,
    threshold: float,
) -> list[dict[str, Any]]:
    by_id = {
        int(row.row_id): {
            "label": str(row.candidate_label),
            "score": float(row.rerank_score),
        }
        for row in best_candidates.itertuples(index=False)
    }
    out = []
    for row in rows:
        routed = dict(row)
        routed["rerank_promoted"] = False
        routed["rerank_score"] = None
        routed["rerank_label"] = None
        if row["route"] == "topk_assist":
            best = by_id.get(row["row_id"])
            if best is not None:
                routed["rerank_score"] = best["score"]
                routed["rerank_label"] = best["label"]
                if best["score"] >= threshold:
                    routed["route"] = "direct_top1"
                    routed["topk_labels"] = [best["label"]] + [
                        label for label in row["topk_labels"] if label != best["label"]
                    ]
                    routed["rerank_promoted"] = True
        out.append(routed)
    return out


def choose_threshold_for_final_accuracy(
    base_rows: list[dict[str, Any]],
    best_candidates: pd.DataFrame,
    target_accuracy: float,
) -> dict[str, Any]:
    thresholds = sorted({float(score) for score in best_candidates["rerank_score"]})
    options = []
    for threshold in thresholds:
        routed = apply_promotions(base_rows, best_candidates, threshold)
        direct = [row for row in routed if row["route"] == "direct_top1"]
        if not direct:
            continue
        correct = sum(row["topk_labels"][:1] == [row["gold"]] for row in direct)
        accuracy = correct / len(direct)
        if accuracy >= target_accuracy:
            promoted = [row for row in routed if row.get("rerank_promoted")]
            promoted_correct = sum(row["topk_labels"][:1] == [row["gold"]] for row in promoted)
            options.append(
                {
                    "threshold": float(threshold),
                    "direct_rows": len(direct),
                    "direct_accuracy": accuracy,
                    "direct_errors": len(direct) - correct,
                    "promoted_rows": len(promoted),
                    "promoted_accuracy": promoted_correct / len(promoted) if promoted else None,
                }
            )
    if not options:
        return {
            "threshold": float("inf"),
            "direct_rows": 0,
            "direct_accuracy": None,
            "direct_errors": None,
            "promoted_rows": 0,
            "promoted_accuracy": None,
        }
    return max(options, key=lambda item: (item["direct_rows"], item["direct_accuracy"]))


def prepare_rows(pred_path: Path, gold_path: Path, context_path: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    guard_config = load_guard_config(SPLIT_DIR / "router_refined_targeted_topk_config.json")
    payloads = load_payload_by_id(pred_path)
    routed_rows = make_routed_rows(list(payloads.values()), load_gold(gold_path), guard_config, 5)
    candidates = candidate_rows(routed_rows, payloads, load_context(context_path))
    return routed_rows, candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-gate", choices=["base", "global_margin_099"], default="global_margin_099")
    parser.add_argument("--target-final-accuracy", type=float, default=0.985)
    parser.add_argument(
        "--report-out",
        type=Path,
        default=SPLIT_DIR / "candidate_reranker_report.json",
    )
    args = parser.parse_args()

    oof_rows, oof_candidates = prepare_rows(
        SPLIT_DIR / "trained_hf_ensemble_oof_top5_train_output.jsonl",
        SPLIT_DIR / "silver_labeled_train.csv",
        SPLIT_DIR / "silver_labeled_train.csv",
    )
    test_rows, test_candidates = prepare_rows(
        SPLIT_DIR / "trained_hf_ensemble_top5_test_output.jsonl",
        SPLIT_DIR / "silver_labeled_test_gold.csv",
        SPLIT_DIR / "silver_labeled_test_gold.csv",
    )
    oof_start = apply_start_gate(oof_rows, args.start_gate)
    test_start = apply_start_gate(test_rows, args.start_gate)

    model = build_reranker()
    groups = oof_candidates["row_id"].astype(int).to_numpy()
    y = oof_candidates["is_correct_candidate"].astype(int).to_numpy()
    cv = GroupKFold(n_splits=5)
    oof_scores = cross_val_predict(
        model,
        oof_candidates,
        y,
        groups=groups,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_scored = oof_candidates.copy()
    oof_scored["rerank_score"] = oof_scores
    oof_best = select_best_candidates(oof_scored, "rerank_score")
    threshold_info = choose_threshold_for_final_accuracy(
        oof_start,
        oof_best,
        args.target_final_accuracy,
    )

    model.fit(oof_candidates, y)
    test_scored = test_candidates.copy()
    test_scored["rerank_score"] = model.predict_proba(test_candidates)[:, 1]
    test_best = select_best_candidates(test_scored, "rerank_score")
    routed_test = apply_promotions(test_start, test_best, float(threshold_info["threshold"]))

    out_csv = args.report_out.with_suffix(".test_routed.csv")
    write_routed_csv(out_csv, routed_test)

    report = {
        "start_gate": args.start_gate,
        "target_final_accuracy": args.target_final_accuracy,
        "threshold_learned_on_oof": threshold_info,
        "oof_start_metrics": route_metrics(oof_start),
        "oof_rerank_metrics": route_metrics(
            apply_promotions(oof_start, oof_best, float(threshold_info["threshold"]))
        ),
        "test_start_metrics": route_metrics(test_start),
        "test_rerank_metrics": route_metrics(routed_test),
        "outputs": {
            "test_routed_csv": str(out_csv),
            "report": str(args.report_out),
        },
    }
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "threshold": threshold_info,
                "test_start": report["test_start_metrics"]["operating_summary"],
                "test_rerank": report["test_rerank_metrics"]["operating_summary"],
                "report": str(args.report_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
