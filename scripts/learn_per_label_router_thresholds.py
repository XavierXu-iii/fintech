from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_ROOT / "scripts"
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
sys.path.insert(0, str(SCRIPT_DIR))

import experiment_hf_strategies as exp  # noqa: E402
from route_topk_predictions import load_guard_config, route_row  # noqa: E402


ENSEMBLE_CONFIG = {
    "silver_C12": 0.50,
    "hf_high_medium_C8_silver3": 0.30,
    "hf_big_class_ok_C4_silver4": 0.20,
}


def combined_hf_train(
    silver: pd.DataFrame,
    hf_part: pd.DataFrame,
    silver_weight: float,
) -> tuple[pd.DataFrame, list[float]]:
    silver_part = silver.copy()
    silver_part["sample_weight"] = silver_weight
    train = pd.concat(
        [
            silver_part[["llm_text", "silver_label", "sample_weight"]],
            hf_part[["llm_text", "silver_label", "sample_weight"]],
        ],
        ignore_index=True,
    )
    return train, train["sample_weight"].astype(float).tolist()


def make_payload(row_id: int, labels: list[str], probs: np.ndarray, top_n: int) -> dict[str, Any]:
    order = probs.argsort()[::-1][:top_n]
    top_k = [
        {
            "rank": rank,
            "hs_big_class": labels[idx],
            "confidence": round(float(probs[idx]), 6),
            "reason": "OOF/测试集 HF 融合模型概率排序。",
        }
        for rank, idx in enumerate(order, start=1)
    ]
    top1 = float(top_k[0]["confidence"]) if top_k else 0.0
    top2 = float(top_k[1]["confidence"]) if len(top_k) > 1 else 0.0
    return {
        "row_id": int(row_id),
        "top_k_predictions": top_k,
        "need_human_review": bool(top1 < 0.45 or top1 - top2 < 0.08),
        "excluded_candidate": False,
        "risk_level": "待人工复核" if top1 < 0.45 or top1 - top2 < 0.08 else "普通关注",
        "reason": f"HF融合模型预测：top1 confidence={top1:.6f}, margin={top1 - top2:.6f}。",
    }


def load_gold(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return {int(row["row_id"]): row["silver_label"] for row in csv.DictReader(file)}


def load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def labels_and_scores(payload: dict[str, Any]) -> tuple[list[str], float, float, str]:
    topk = sorted(payload["top_k_predictions"], key=lambda item: int(item.get("rank", 999)))
    labels = [str(item["hs_big_class"]).strip() for item in topk]
    top1_conf = float(topk[0]["confidence"]) if topk else 0.0
    top2_conf = float(topk[1]["confidence"]) if len(topk) > 1 else 0.0
    top1_label = labels[0] if labels else ""
    return labels, top1_conf, top1_conf - top2_conf, top1_label


def make_routed_rows(
    predictions: list[dict[str, Any]],
    gold: dict[int, str],
    guard_config: dict[str, Any],
    max_candidates: int,
) -> list[dict[str, Any]]:
    rows = []
    for payload in predictions:
        routed = route_row(
            payload,
            direct_conf=0.75,
            direct_margin=0.45,
            direct_high_conf=0.90,
            direct_high_margin=0.75,
            topk_conf=0.45,
            downgrade_direct_normal_labels=set(guard_config["downgrade_direct_normal_pred_labels"]),
            downgrade_direct_all_labels=set(guard_config["downgrade_direct_all_pred_labels"]),
            topk_to_manual_labels=set(guard_config["topk_to_manual_pred_labels"]),
            manual_topk_rules=guard_config["manual_topk_rules"],
            promote_topk_rules=guard_config["promote_topk_rules"],
            max_candidates=max_candidates,
        )
        row_id = int(payload["row_id"])
        labels, confidence, margin, top1_label = labels_and_scores(payload)
        rows.append(
            {
                "row_id": row_id,
                "base_route": routed["route"],
                "top1_label": top1_label,
                "top1_confidence": confidence,
                "top1_top2_margin": margin,
                "topk_labels": labels,
                "gold": gold[row_id],
            }
        )
    return rows


def route_metrics(rows: list[dict[str, Any]], route_key: str = "route") -> dict[str, Any]:
    total = len(rows)
    result = {}
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        current = [row for row in rows if row[route_key] == route]
        top1 = sum(row["topk_labels"][:1] == [row["gold"]] for row in current)
        top3 = sum(row["gold"] in row["topk_labels"][:3] for row in current)
        top5 = sum(row["gold"] in row["topk_labels"][:5] for row in current)
        result[route] = {
            "rows": len(current),
            "coverage": round(len(current) / total, 6) if total else 0.0,
            "top1_accuracy": round(top1 / len(current), 6) if current else None,
            "top3_hit_rate": round(top3 / len(current), 6) if current else None,
            "top5_hit_rate": round(top5 / len(current), 6) if current else None,
        }
    return {
        "route_counts": {route: result[route]["rows"] for route in result},
        "routes": result,
        "operating_summary": {
            "auto_accept_rows": result["direct_top1"]["rows"],
            "auto_accept_coverage": result["direct_top1"]["coverage"],
            "auto_accept_top1_accuracy": result["direct_top1"]["top1_accuracy"],
            "candidate_selection_rows": result["topk_assist"]["rows"],
            "candidate_selection_coverage": result["topk_assist"]["coverage"],
            "candidate_selection_top5_hit_rate": result["topk_assist"]["top5_hit_rate"],
            "manual_review_rows": result["manual_review"]["rows"],
            "manual_review_coverage": result["manual_review"]["coverage"],
        },
    }


def learn_per_label_thresholds(
    rows: list[dict[str, Any]],
    target_error_rate: float,
    smoothing_errors: float,
    min_direct_rows_per_label: int,
) -> dict[str, Any]:
    direct = [row for row in rows if row["base_route"] == "direct_top1"]
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in direct:
        by_label[row["top1_label"]].append(row)

    thresholds: dict[str, float] = {}
    diagnostics = []
    for label, label_rows in sorted(by_label.items()):
        candidates = []
        unique_thresholds = sorted({row["top1_top2_margin"] for row in label_rows}, reverse=True)
        for threshold in unique_thresholds:
            kept = [row for row in label_rows if row["top1_top2_margin"] >= threshold]
            errors = sum(row["topk_labels"][:1] != [row["gold"]] for row in kept)
            smoothed_error_rate = (errors + smoothing_errors) / len(kept)
            if len(kept) >= min_direct_rows_per_label and smoothed_error_rate <= target_error_rate:
                candidates.append((len(kept), errors, smoothed_error_rate, threshold))
        if candidates:
            kept_count, errors, smoothed_error_rate, threshold = max(
                candidates,
                key=lambda item: (item[0], -item[1], -item[3]),
            )
            thresholds[label] = float(threshold)
            diagnostics.append(
                {
                    "label": label,
                    "base_direct_rows": len(label_rows),
                    "threshold": round(float(threshold), 6),
                    "kept_rows": kept_count,
                    "kept_errors": errors,
                    "raw_error_rate": round(errors / kept_count, 6),
                    "smoothed_error_rate": round(smoothed_error_rate, 6),
                }
            )
        else:
            thresholds[label] = math.inf
            base_errors = sum(row["topk_labels"][:1] != [row["gold"]] for row in label_rows)
            diagnostics.append(
                {
                    "label": label,
                    "base_direct_rows": len(label_rows),
                    "threshold": None,
                    "kept_rows": 0,
                    "kept_errors": 0,
                    "raw_error_rate": None,
                    "smoothed_error_rate": None,
                    "base_errors": base_errors,
                    "base_error_rate": round(base_errors / len(label_rows), 6) if label_rows else None,
                }
            )

    return {"thresholds": thresholds, "diagnostics": diagnostics}


def apply_threshold_gate(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        routed = dict(row)
        if row["base_route"] == "direct_top1":
            threshold = thresholds.get(row["top1_label"], math.inf)
            routed["route"] = (
                "direct_top1" if row["top1_top2_margin"] >= threshold else "topk_assist"
            )
            routed["learned_threshold"] = None if math.isinf(threshold) else threshold
        else:
            routed["route"] = row["base_route"]
            routed["learned_threshold"] = None
        out.append(routed)
    return out


def write_routed_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "row_id",
        "route",
        "base_route",
        "top1_label",
        "top1_confidence",
        "top1_top2_margin",
        "learned_threshold",
        "gold",
        "top1_correct",
        "top3_hit",
        "top5_hit",
        "topk_labels",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "row_id": row["row_id"],
                    "route": row["route"],
                    "base_route": row["base_route"],
                    "top1_label": row["top1_label"],
                    "top1_confidence": row["top1_confidence"],
                    "top1_top2_margin": row["top1_top2_margin"],
                    "learned_threshold": row.get("learned_threshold"),
                    "gold": row["gold"],
                    "top1_correct": row["topk_labels"][:1] == [row["gold"]],
                    "top3_hit": row["gold"] in row["topk_labels"][:3],
                    "top5_hit": row["gold"] in row["topk_labels"][:5],
                    "topk_labels": " | ".join(row["topk_labels"]),
                }
            )


def make_oof_predictions(n_splits: int, top_n: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    silver = exp.read_split("silver_labeled_train.csv")
    hf = exp.load_hf(set(silver["silver_label"].unique()))
    hf_high_medium = hf[hf["final_reliability"].isin(["high", "medium"])].copy()
    hf_big_class_ok = hf[hf["big_class_training_ok"].astype(str) == "True"].copy()
    target_classes = sorted(silver["silver_label"].unique())

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=20260514)
    payloads: list[dict[str, Any]] = []
    fold_summaries = []
    for fold_idx, (train_idx, val_idx) in enumerate(
        splitter.split(silver["llm_text"], silver["silver_label"]),
        start=1,
    ):
        train = silver.iloc[train_idx].copy()
        val = silver.iloc[val_idx].copy()

        silver_model = exp.fit_model(train, [1.0] * len(train), 12.0)
        hm_train, hm_weights = combined_hf_train(train, hf_high_medium, 3.0)
        hm_model = exp.fit_model(hm_train, hm_weights, 8.0)
        big_train, big_weights = combined_hf_train(train, hf_big_class_ok, 4.0)
        big_model = exp.fit_model(big_train, big_weights, 4.0)

        silver_probs = exp.aligned_proba(silver_model, val, target_classes)
        hm_probs = exp.aligned_proba(hm_model, val, target_classes)
        big_probs = exp.aligned_proba(big_model, val, target_classes)
        probs = (
            ENSEMBLE_CONFIG["silver_C12"] * silver_probs
            + ENSEMBLE_CONFIG["hf_high_medium_C8_silver3"] * hm_probs
            + ENSEMBLE_CONFIG["hf_big_class_ok_C4_silver4"] * big_probs
        )
        fold_correct = 0
        for row, row_probs in zip(val.itertuples(index=False), probs):
            payload = make_payload(int(row.row_id), target_classes, row_probs, top_n)
            payloads.append(payload)
            labels, _, _, _ = labels_and_scores(payload)
            fold_correct += labels[:1] == [row.silver_label]
        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_rows": int(len(train)),
                "validation_rows": int(len(val)),
                "validation_top1": round(fold_correct / len(val), 6),
            }
        )

    out_path = SPLIT_DIR / "trained_hf_ensemble_oof_top5_train_output.jsonl"
    with out_path.open("w", encoding="utf-8") as file:
        for payload in sorted(payloads, key=lambda item: int(item["row_id"])):
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return payloads, {
        "oof_prediction_output": str(out_path),
        "n_splits": n_splits,
        "folds": fold_summaries,
        "oof_rows": len(payloads),
        "hf_high_medium_rows": int(len(hf_high_medium)),
        "hf_big_class_ok_rows": int(len(hf_big_class_ok)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--target-error-rate", type=float, default=0.01)
    parser.add_argument("--smoothing-errors", type=float, default=0.5)
    parser.add_argument("--min-direct-rows-per-label", type=int, default=5)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--reuse-oof", action="store_true")
    parser.add_argument(
        "--oof-pred",
        type=Path,
        default=SPLIT_DIR / "trained_hf_ensemble_oof_top5_train_output.jsonl",
    )
    parser.add_argument(
        "--test-pred",
        type=Path,
        default=SPLIT_DIR / "trained_hf_ensemble_top5_test_output.jsonl",
    )
    parser.add_argument(
        "--guard-config",
        type=Path,
        default=SPLIT_DIR / "router_refined_targeted_topk_config.json",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=SPLIT_DIR / "learned_per_label_router_report.json",
    )
    args = parser.parse_args()

    guard_config = load_guard_config(args.guard_config)
    if args.reuse_oof and args.oof_pred.exists():
        oof_predictions = load_predictions(args.oof_pred)
        oof_summary = {
            "oof_prediction_output": str(args.oof_pred),
            "n_splits": args.n_splits,
            "oof_rows": len(oof_predictions),
            "reused": True,
        }
    else:
        oof_predictions, oof_summary = make_oof_predictions(args.n_splits, args.top_n)
    train_gold = load_gold(SPLIT_DIR / "silver_labeled_train.csv")
    oof_rows = make_routed_rows(oof_predictions, train_gold, guard_config, args.top_n)
    learned = learn_per_label_thresholds(
        oof_rows,
        target_error_rate=args.target_error_rate,
        smoothing_errors=args.smoothing_errors,
        min_direct_rows_per_label=args.min_direct_rows_per_label,
    )

    test_gold = load_gold(SPLIT_DIR / "silver_labeled_test_gold.csv")
    test_predictions = load_predictions(args.test_pred)
    test_rows = make_routed_rows(test_predictions, test_gold, guard_config, args.top_n)
    routed_oof = apply_threshold_gate(oof_rows, learned["thresholds"])
    routed_test = apply_threshold_gate(test_rows, learned["thresholds"])

    test_csv = SPLIT_DIR / "learned_per_label_router_test_routed_predictions.csv"
    write_routed_csv(test_csv, routed_test)

    report = {
        "method": "OOF-learned per-label top1_top2_margin thresholds",
        "target_error_rate": args.target_error_rate,
        "smoothing_errors": args.smoothing_errors,
        "min_direct_rows_per_label": args.min_direct_rows_per_label,
        "ensemble_config": ENSEMBLE_CONFIG,
        "oof_summary": oof_summary,
        "learned_thresholds": {
            label: None if math.isinf(threshold) else round(float(threshold), 6)
            for label, threshold in learned["thresholds"].items()
        },
        "threshold_diagnostics": learned["diagnostics"],
        "oof_base_router_metrics": route_metrics(
            [{**row, "route": row["base_route"]} for row in oof_rows]
        ),
        "oof_learned_router_metrics": route_metrics(routed_oof),
        "test_base_router_metrics": route_metrics(
            [{**row, "route": row["base_route"]} for row in test_rows]
        ),
        "test_learned_router_metrics": route_metrics(routed_test),
        "outputs": {
            "test_routed_csv": str(test_csv),
            "report": str(args.report_out),
        },
    }
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "oof_learned": report["oof_learned_router_metrics"]["operating_summary"],
                "test_base": report["test_base_router_metrics"]["operating_summary"],
                "test_learned": report["test_learned_router_metrics"]["operating_summary"],
                "report": str(args.report_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
