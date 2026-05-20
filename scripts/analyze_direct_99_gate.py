from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from route_topk_predictions import load_guard_config, route_row  # noqa: E402


def load_gold() -> tuple[dict[int, str], dict[int, dict[str, str]]]:
    gold: dict[int, str] = {}
    context: dict[int, dict[str, str]] = {}
    with (SPLIT_DIR / "silver_labeled_test_gold.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            row_id = int(row["row_id"])
            gold[row_id] = row["silver_label"]
            context[row_id] = row
    return gold, context


def load_predictions(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prediction_scores(payload: dict) -> tuple[str, float, float, float, list[str]]:
    topk = sorted(payload["top_k_predictions"], key=lambda item: int(item.get("rank", 999)))
    top1_conf = float(topk[0]["confidence"]) if topk else 0.0
    top2_conf = float(topk[1]["confidence"]) if len(topk) > 1 else 0.0
    top3_conf = float(topk[2]["confidence"]) if len(topk) > 2 else 0.0
    return (
        topk[0]["hs_big_class"],
        top1_conf,
        top1_conf - top2_conf,
        top2_conf - top3_conf,
        [item["hs_big_class"] for item in topk],
    )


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


def accuracy(rows: list[dict]) -> tuple[int, int, float]:
    errors = sum(not row["correct"] for row in rows)
    acc = 1 - errors / len(rows) if rows else 0.0
    return len(rows), errors, acc


def summarize_thresholds(direct: list[dict], total_rows: int) -> list[dict]:
    results = []
    conf_grid = [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
    margin_grid = [0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98]
    for conf in conf_grid:
        for margin in margin_grid:
            rows = [
                row
                for row in direct
                if row["top1_confidence_raw"] >= conf and row["margin_raw"] >= margin
            ]
            if not rows:
                continue
            row_count, errors, acc = accuracy(rows)
            if acc >= 0.99:
                results.append(
                    {
                        "rows": row_count,
                        "coverage": row_count / total_rows,
                        "accuracy": acc,
                        "errors": errors,
                        "min_confidence": conf,
                        "min_margin": margin,
                    }
                )
    return sorted(results, key=lambda row: (-row["rows"], row["min_confidence"], row["min_margin"]))


def best_single_feature_thresholds(direct: list[dict], total_rows: int) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for field, output_key in [
        ("top1_confidence_raw", "confidence"),
        ("margin_raw", "top1_top2_margin"),
    ]:
        candidates = sorted({row[field] for row in direct})
        hits = []
        for threshold in candidates:
            rows = [row for row in direct if row[field] >= threshold]
            row_count, errors, acc = accuracy(rows)
            if acc >= 0.99:
                hits.append(
                    {
                        "threshold": threshold,
                        "rows": row_count,
                        "coverage": row_count / total_rows,
                        "errors": errors,
                        "accuracy": acc,
                    }
                )
        best[output_key] = sorted(hits, key=lambda row: (-row["rows"], row["threshold"]))[0]
    return best


def summarize_slices(direct: list[dict]) -> list[dict]:
    slice_defs = [
        ("pred", lambda row: row["top1_label"]),
        ("tier", lambda row: row["confidence_tier"]),
        ("pred+tier", lambda row: (row["top1_label"], row["confidence_tier"])),
        ("pred+confbin", lambda row: (row["top1_label"], conf_bin(row["top1_confidence_raw"]))),
        ("pred+marginbin", lambda row: (row["top1_label"], margin_bin(row["margin_raw"]))),
    ]
    slices = []
    for name, getter in slice_defs:
        groups: dict[object, list[dict]] = defaultdict(list)
        for row in direct:
            groups[getter(row)].append(row)
        for key, rows in groups.items():
            if len(rows) < 20:
                continue
            row_count, errors, acc = accuracy(rows)
            if errors:
                slices.append(
                    {
                        "slice_type": name,
                        "slice": key,
                        "rows": row_count,
                        "errors": errors,
                        "accuracy": acc,
                        "error_rate": 1 - acc,
                    }
                )
    return sorted(slices, key=lambda row: (-row["error_rate"], -row["errors"], -row["rows"]))


def greedy_remove_to_99(direct: list[dict]) -> list[dict]:
    slice_defs = [
        ("pred", lambda row: row["top1_label"]),
        ("tier", lambda row: row["confidence_tier"]),
        ("pred+tier", lambda row: (row["top1_label"], row["confidence_tier"])),
        ("pred+confbin", lambda row: (row["top1_label"], conf_bin(row["top1_confidence_raw"]))),
        ("pred+marginbin", lambda row: (row["top1_label"], margin_bin(row["margin_raw"]))),
    ]
    candidates = []
    for name, getter in slice_defs:
        groups: dict[object, list[dict]] = defaultdict(list)
        for row in direct:
            groups[getter(row)].append(row)
        for key, rows in groups.items():
            if len(rows) < 5:
                continue
            _, errors, _ = accuracy(rows)
            if errors:
                candidates.append((name, key, {row["row_id"] for row in rows}))

    remaining = {row["row_id"] for row in direct}
    by_id = {row["row_id"]: row for row in direct}
    steps = []
    while True:
        current = [by_id[row_id] for row_id in remaining]
        row_count, errors, acc = accuracy(current)
        if acc >= 0.99:
            break

        best = None
        for name, key, ids in candidates:
            selected = ids & remaining
            if not selected:
                continue
            rows = [by_id[row_id] for row_id in selected]
            _, selected_errors, _ = accuracy(rows)
            if not selected_errors:
                continue
            score = (selected_errors / len(selected), selected_errors, -len(selected))
            if best is None or score > best[0]:
                best = (score, name, key, selected, selected_errors)

        if best is None:
            break
        _, name, key, selected, selected_errors = best
        remaining -= selected
        new_count, new_errors, new_acc = accuracy([by_id[row_id] for row_id in remaining])
        steps.append(
            {
                "remove_slice_type": name,
                "remove_slice": key,
                "removed_rows": len(selected),
                "removed_errors": selected_errors,
                "remaining_rows": new_count,
                "remaining_errors": new_errors,
                "remaining_accuracy": new_acc,
            }
        )
        candidates = [candidate for candidate in candidates if not (candidate[0] == name and candidate[1] == key)]
    return steps


def main() -> None:
    gold, context = load_gold()
    predictions = load_predictions(SPLIT_DIR / "trained_hf_ensemble_top3_test_output.jsonl")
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
            max_candidates=3,
        )
        top1_label, confidence, margin, _, labels = prediction_scores(payload)
        row_id = int(payload["row_id"])
        routed.update(
            {
                "gold_label": gold[row_id],
                "top1_label": top1_label,
                "top1_confidence_raw": confidence,
                "margin_raw": margin,
                "topk_labels": labels,
                "correct": labels[:1] == [gold[row_id]],
                "description": context[row_id].get("llm_text")
                or context[row_id].get("item_description", ""),
            }
        )
        rows.append(routed)

    direct = [row for row in rows if row["route"] == "direct_top1"]
    direct_errors = [row for row in direct if not row["correct"]]
    row_count, errors, acc = accuracy(direct)
    summary = {
        "baseline_direct": {
            "rows": row_count,
            "coverage": row_count / len(rows),
            "errors": errors,
            "accuracy": acc,
            "tier_counts": dict(Counter(row["confidence_tier"] for row in direct)),
            "error_tier_counts": dict(Counter(row["confidence_tier"] for row in direct_errors)),
        },
        "direct_error_by_pred": [
            {"pred": label, "errors": count}
            for label, count in Counter(row["top1_label"] for row in direct_errors).most_common()
        ],
        "direct_error_by_gold_pred": [
            {"gold": gold_label, "pred": pred_label, "errors": count}
            for (gold_label, pred_label), count in Counter(
                (row["gold_label"], row["top1_label"]) for row in direct_errors
            ).most_common(20)
        ],
        "lowest_confidence_direct_errors": [
            {
                "row_id": row["row_id"],
                "confidence": row["top1_confidence_raw"],
                "margin": row["margin_raw"],
                "gold": row["gold_label"],
                "pred": row["top1_label"],
                "description": row["description"][:120],
            }
            for row in sorted(direct_errors, key=lambda item: (item["top1_confidence_raw"], item["margin_raw"]))[
                :20
            ]
        ],
        "global_threshold_options_99_plus": summarize_thresholds(direct, len(rows))[:20],
        "best_single_feature_thresholds_99_plus": best_single_feature_thresholds(direct, len(rows)),
        "highest_error_slices": summarize_slices(direct)[:30],
        "greedy_slice_removal_to_99": greedy_remove_to_99(direct),
    }

    out = SPLIT_DIR / "direct_99_gate_analysis.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": str(out),
                "baseline_direct": summary["baseline_direct"],
                "best_single_feature_thresholds_99_plus": summary[
                    "best_single_feature_thresholds_99_plus"
                ],
                "best_global_threshold_99_plus": summary["global_threshold_options_99_plus"][:1],
                "greedy_slice_removal_final": summary["greedy_slice_removal_to_99"][-1:]
                if summary["greedy_slice_removal_to_99"]
                else [],
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
