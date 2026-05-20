from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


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


def top2_label(row: dict[str, Any]) -> str:
    return row["topk_labels"][1] if len(row["topk_labels"]) > 1 else ""


def slice_defs() -> list[tuple[str, Callable[[dict[str, Any]], Any]]]:
    return [
        ("pred", lambda row: row["top1_label"]),
        ("pred+confbin", lambda row: (row["top1_label"], conf_bin(row["top1_confidence"]))),
        ("pred+marginbin", lambda row: (row["top1_label"], margin_bin(row["top1_top2_margin"]))),
        ("pred+top2", lambda row: (row["top1_label"], top2_label(row))),
        (
            "pred+confbin+marginbin",
            lambda row: (
                row["top1_label"],
                conf_bin(row["top1_confidence"]),
                margin_bin(row["top1_top2_margin"]),
            ),
        ),
    ]


def is_correct(row: dict[str, Any]) -> bool:
    return row["topk_labels"][:1] == [row["gold"]]


def direct_accuracy(rows: list[dict[str, Any]], ids: set[int]) -> tuple[int, int, float]:
    current = [row for row in rows if row["row_id"] in ids]
    errors = sum(not is_correct(row) for row in current)
    acc = 1 - errors / len(current) if current else 0.0
    return len(current), errors, acc


def learn_slice_guards(
    oof_rows: list[dict[str, Any]],
    target_accuracy: float,
    min_slice_rows: int,
    min_slice_errors: int,
    max_rules: int,
) -> list[dict[str, Any]]:
    direct = [row for row in oof_rows if row["base_route"] == "direct_top1"]
    remaining = {row["row_id"] for row in direct}
    by_id = {row["row_id"]: row for row in direct}

    candidates = []
    for name, getter in slice_defs():
        groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in direct:
            groups[getter(row)].append(row)
        for value, rows in groups.items():
            errors = sum(not is_correct(row) for row in rows)
            if len(rows) >= min_slice_rows and errors >= min_slice_errors:
                candidates.append(
                    {
                        "slice_type": name,
                        "slice": value,
                        "row_ids": {row["row_id"] for row in rows},
                        "rows": len(rows),
                        "errors": errors,
                        "error_rate": errors / len(rows),
                    }
                )

    rules = []
    while len(rules) < max_rules:
        rows_left, errors_left, acc = direct_accuracy(direct, remaining)
        if acc >= target_accuracy:
            break
        best = None
        for candidate in candidates:
            selected = candidate["row_ids"] & remaining
            if not selected:
                continue
            selected_rows = [by_id[row_id] for row_id in selected]
            selected_errors = sum(not is_correct(row) for row in selected_rows)
            if selected_errors < min_slice_errors:
                continue
            score = (
                selected_errors / len(selected),
                selected_errors,
                -len(selected),
            )
            if best is None or score > best[0]:
                best = (score, candidate, selected, selected_errors)
        if best is None:
            break
        _, candidate, selected, selected_errors = best
        remaining -= selected
        rows_left, errors_left, acc = direct_accuracy(direct, remaining)
        rules.append(
            {
                "slice_type": candidate["slice_type"],
                "slice": candidate["slice"],
                "removed_rows_oof": len(selected),
                "removed_errors_oof": selected_errors,
                "remaining_direct_rows_oof": rows_left,
                "remaining_direct_errors_oof": errors_left,
                "remaining_direct_accuracy_oof": acc,
            }
        )
    return rules


def row_matches_rule(row: dict[str, Any], rule: dict[str, Any]) -> bool:
    for name, getter in slice_defs():
        if name == rule["slice_type"]:
            expected = rule["slice"]
            if isinstance(expected, list):
                expected = tuple(expected)
            return getter(row) == expected
    return False


def apply_slice_guards(rows: list[dict[str, Any]], rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        routed = dict(row)
        matched_rule = None
        if row["base_route"] == "direct_top1":
            for rule in rules:
                if row_matches_rule(row, rule):
                    matched_rule = rule
                    break
        if matched_rule:
            routed["route"] = "topk_assist"
            routed["guard_rule"] = {
                "slice_type": matched_rule["slice_type"],
                "slice": matched_rule["slice"],
            }
        else:
            routed["route"] = row["base_route"]
            routed["guard_rule"] = None
        out.append(routed)
    return out


def serialize_rules(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for rule in rules:
        item = dict(rule)
        if isinstance(item["slice"], tuple):
            item["slice"] = list(item["slice"])
        out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-accuracy", type=float, default=0.99)
    parser.add_argument("--min-slice-rows", type=int, default=10)
    parser.add_argument("--min-slice-errors", type=int, default=1)
    parser.add_argument("--max-rules", type=int, default=20)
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
        "--report-out",
        type=Path,
        default=SPLIT_DIR / "learned_slice_guard_router_report.json",
    )
    args = parser.parse_args()

    guard_config = load_guard_config(SPLIT_DIR / "router_refined_targeted_topk_config.json")
    oof_rows = make_routed_rows(
        load_predictions(args.oof_pred),
        load_gold(SPLIT_DIR / "silver_labeled_train.csv"),
        guard_config,
        5,
    )
    test_rows = make_routed_rows(
        load_predictions(args.test_pred),
        load_gold(SPLIT_DIR / "silver_labeled_test_gold.csv"),
        guard_config,
        5,
    )
    rules = learn_slice_guards(
        oof_rows,
        target_accuracy=args.target_accuracy,
        min_slice_rows=args.min_slice_rows,
        min_slice_errors=args.min_slice_errors,
        max_rules=args.max_rules,
    )
    routed_oof = apply_slice_guards(oof_rows, rules)
    routed_test = apply_slice_guards(test_rows, rules)
    out_csv = args.report_out.with_suffix(".test_routed.csv")
    write_routed_csv(out_csv, routed_test)

    report = {
        "target_accuracy": args.target_accuracy,
        "min_slice_rows": args.min_slice_rows,
        "min_slice_errors": args.min_slice_errors,
        "max_rules": args.max_rules,
        "rules": serialize_rules(rules),
        "oof_base_router_metrics": route_metrics([{**row, "route": row["base_route"]} for row in oof_rows]),
        "oof_slice_guard_metrics": route_metrics(routed_oof),
        "test_base_router_metrics": route_metrics([{**row, "route": row["base_route"]} for row in test_rows]),
        "test_slice_guard_metrics": route_metrics(routed_test),
        "outputs": {"test_routed_csv": str(out_csv), "report": str(args.report_out)},
    }
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "rules": len(rules),
                "oof": report["oof_slice_guard_metrics"]["operating_summary"],
                "test": report["test_slice_guard_metrics"]["operating_summary"],
                "report": str(args.report_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
