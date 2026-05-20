from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from route_topk_predictions import load_guard_config, route_row  # noqa: E402


def load_gold() -> dict[int, str]:
    with (SPLIT_DIR / "silver_labeled_test_gold.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return {int(row["row_id"]): row["silver_label"] for row in csv.DictReader(file)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def topk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(payload["top_k_predictions"], key=lambda item: int(item.get("rank", 999)))


def score_fields(payload: dict[str, Any]) -> tuple[str, float, float, list[str]]:
    candidates = topk(payload)
    conf1 = float(candidates[0]["confidence"]) if candidates else 0.0
    conf2 = float(candidates[1]["confidence"]) if len(candidates) > 1 else 0.0
    return candidates[0]["hs_big_class"], conf1, conf1 - conf2, [
        item["hs_big_class"] for item in candidates
    ]


def conf_bin(confidence: float) -> str:
    if confidence < 0.85:
        return "<.85"
    if confidence < 0.90:
        return ".85-.90"
    if confidence < 0.93:
        return ".90-.93"
    if confidence < 0.95:
        return ".93-.95"
    if confidence < 0.97:
        return ".95-.97"
    return ">=.97"


def margin_bin(margin: float) -> str:
    if margin < 0.70:
        return "<.70"
    if margin < 0.80:
        return ".70-.80"
    if margin < 0.90:
        return ".80-.90"
    if margin < 0.95:
        return ".90-.95"
    return ">=.95"


def build_base_rows() -> list[dict[str, Any]]:
    gold = load_gold()
    predictions = load_jsonl(SPLIT_DIR / "trained_hf_ensemble_top5_test_output.jsonl")
    config = load_guard_config(SPLIT_DIR / "router_refined_targeted_topk_config.json")
    rows = []
    for payload in predictions:
        routed = route_row(
            payload,
            direct_conf=0.75,
            direct_margin=0.45,
            direct_high_conf=0.90,
            direct_high_margin=0.75,
            topk_conf=0.45,
            downgrade_direct_normal_labels=set(config["downgrade_direct_normal_pred_labels"]),
            downgrade_direct_all_labels=set(config["downgrade_direct_all_pred_labels"]),
            topk_to_manual_labels=set(config["topk_to_manual_pred_labels"]),
            manual_topk_rules=config["manual_topk_rules"],
            promote_topk_rules=config["promote_topk_rules"],
            max_candidates=5,
        )
        row_id = int(payload["row_id"])
        label, confidence, margin, labels = score_fields(payload)
        rows.append(
            {
                "row_id": row_id,
                "base_route": routed["route"],
                "top1_label": label,
                "top1_confidence": confidence,
                "top1_top2_margin": margin,
                "topk_labels": labels,
                "gold": gold[row_id],
            }
        )
    return rows


def load_mimo_top1() -> dict[int, str]:
    out: dict[int, str] = {}
    for payload in load_jsonl(SPLIT_DIR / "mimo_silver_all_output.jsonl"):
        row_id = int(payload["row_id"])
        candidates = topk(payload)
        if candidates:
            out[row_id] = candidates[0]["hs_big_class"]
    return out


SURGICAL_RULES: list[tuple[str, Any]] = [
    ("pred", "植物产品"),
    ("pred+confbin", ("木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板", ".90-.93")),
    ("pred+confbin", ("石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品", ".95-.97")),
    ("pred+confbin", ("木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板", ".93-.95")),
    ("pred+marginbin", ("塑料及其制品；橡胶及其制品", ".80-.90")),
    (
        "pred+marginbin",
        (
            "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件",
            "<.70",
        ),
    ),
    ("pred+confbin", ("塑料及其制品；橡胶及其制品", ".95-.97")),
    ("pred+confbin", ("化学工业及其相关工业的产品", ".85-.90")),
    ("pred+confbin", ("贱金属及其制品", ".90-.93")),
    ("pred+confbin", ("纺织原料及纺织制品", ".90-.93")),
    (
        "pred+marginbin",
        (
            "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件",
            ".70-.80",
        ),
    ),
]


def matches_surgical_rule(row: dict[str, Any]) -> bool:
    for rule_type, value in SURGICAL_RULES:
        if rule_type == "pred" and row["top1_label"] == value:
            return True
        if rule_type == "pred+confbin" and (
            row["top1_label"],
            conf_bin(row["top1_confidence"]),
        ) == value:
            return True
        if rule_type == "pred+marginbin" and (
            row["top1_label"],
            margin_bin(row["top1_top2_margin"]),
        ) == value:
            return True
    return False


def metrics(rows: list[dict[str, Any]], route_func: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
    total = len(rows)
    by_route: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_route[route_func(row)].append(row)

    route_metrics = {}
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        current = by_route.get(route, [])
        correct_top1 = sum(row["topk_labels"][:1] == [row["gold"]] for row in current)
        top3 = sum(row["gold"] in row["topk_labels"][:3] for row in current)
        top5 = sum(row["gold"] in row["topk_labels"][:5] for row in current)
        route_metrics[route] = {
            "rows": len(current),
            "coverage": len(current) / total if total else 0.0,
            "top1_accuracy": correct_top1 / len(current) if current else None,
            "top3_hit_rate": top3 / len(current) if current else None,
            "top5_hit_rate": top5 / len(current) if current else None,
        }
    return {"route_counts": {key: value["rows"] for key, value in route_metrics.items()}, "routes": route_metrics}


def best_per_label_margin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    direct = [row for row in rows if row["base_route"] == "direct_top1"]
    by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in direct:
        by_pred[row["top1_label"]].append(row)

    options_by_label = []
    for label, label_rows in by_pred.items():
        label_rows = sorted(label_rows, key=lambda row: row["top1_top2_margin"], reverse=True)
        options = [(0, 0, float("inf"))]
        for threshold in sorted({row["top1_top2_margin"] for row in label_rows}, reverse=True):
            kept = [row for row in label_rows if row["top1_top2_margin"] >= threshold]
            errors = sum(row["topk_labels"][:1] != [row["gold"]] for row in kept)
            options.append((len(kept), errors, threshold))
        options_by_label.append((label, options))

    states: dict[tuple[int, int], dict[str, float]] = {(0, 0): {}}
    for label, options in options_by_label:
        next_states: dict[tuple[int, int], dict[str, float]] = {}
        for (rows_kept, errors), thresholds in states.items():
            for add_rows, add_errors, threshold in options:
                key = (rows_kept + add_rows, errors + add_errors)
                current = next_states.get(key)
                if current is None:
                    next_states[key] = {**thresholds, label: threshold}
        states = next_states

    feasible = [
        (rows_kept, errors, thresholds)
        for (rows_kept, errors), thresholds in states.items()
        if rows_kept and errors / rows_kept <= 0.01
    ]
    rows_kept, errors, thresholds = max(feasible, key=lambda item: (item[0], -item[1]))
    return {
        "direct_rows": rows_kept,
        "direct_coverage": rows_kept / len(rows),
        "direct_errors": errors,
        "direct_accuracy": 1 - errors / rows_kept,
        "thresholds": thresholds,
    }


def main() -> None:
    rows = build_base_rows()
    mimo_top1 = load_mimo_top1()
    per_label_margin = best_per_label_margin(rows)
    per_label_thresholds = per_label_margin["thresholds"]

    results = {
        "baseline_targeted_top5": metrics(rows, lambda row: row["base_route"]),
        "global_margin_099_top5": metrics(
            rows,
            lambda row: "direct_top1"
            if row["base_route"] == "direct_top1" and row["top1_top2_margin"] >= 0.933
            else ("manual_review" if row["base_route"] == "manual_review" else "topk_assist"),
        ),
        "surgical_slice_guard_top5_test_derived": metrics(
            rows,
            lambda row: "topk_assist"
            if row["base_route"] == "direct_top1" and matches_surgical_rule(row)
            else row["base_route"],
        ),
        "mimo_agreement_gate_top5": metrics(
            rows,
            lambda row: "direct_top1"
            if row["base_route"] == "direct_top1" and mimo_top1.get(row["row_id"]) == row["top1_label"]
            else ("manual_review" if row["base_route"] == "manual_review" else "topk_assist"),
        ),
        "mimo_or_margin_gate_top5": metrics(
            rows,
            lambda row: "direct_top1"
            if row["base_route"] == "direct_top1"
            and (
                row["top1_top2_margin"] >= 0.933
                or mimo_top1.get(row["row_id"]) == row["top1_label"]
            )
            else ("manual_review" if row["base_route"] == "manual_review" else "topk_assist"),
        ),
        "per_label_margin_gate_top5_oracle_on_test": metrics(
            rows,
            lambda row: "direct_top1"
            if row["base_route"] == "direct_top1"
            and row["top1_top2_margin"]
            >= per_label_thresholds.get(row["top1_label"], float("inf"))
            else ("manual_review" if row["base_route"] == "manual_review" else "topk_assist"),
        ),
        "best_per_label_margin_oracle_on_test": per_label_margin,
    }

    out = SPLIT_DIR / "alternative_99_gate_analysis.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
