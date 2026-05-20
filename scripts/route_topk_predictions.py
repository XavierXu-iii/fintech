from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
DEFAULT_PRED = SPLIT_DIR / "trained_hf_ensemble_top3_test_output.jsonl"
DEFAULT_GOLD = SPLIT_DIR / "silver_labeled_test_gold.csv"
DEFAULT_OUT_JSONL = SPLIT_DIR / "trained_hf_ensemble_routed_predictions.jsonl"
DEFAULT_OUT_CSV = SPLIT_DIR / "trained_hf_ensemble_routed_predictions.csv"
DEFAULT_REPORT = SPLIT_DIR / "trained_hf_ensemble_router_report.json"
DEFAULT_ROUTE_PREFIX = SPLIT_DIR / "trained_hf_ensemble"
DEFAULT_GUARD_CONFIG = SPLIT_DIR / "router_label_guard_config.json"


def load_gold(path: Path | None) -> dict[int, str]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return {int(row["row_id"]): row["silver_label"] for row in reader}


def load_context(path: Path | None) -> dict[int, dict[str, str]]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return {
            int(row["row_id"]): {
                "item_description": row.get("item_description", ""),
                "llm_text": row.get("llm_text", ""),
            }
            for row in reader
        }


def load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if "row_id" not in payload:
                raise ValueError(f"Missing row_id on line {line_no}")
            rows.append(payload)
    return rows


def normalize_topk(payload: dict[str, Any], max_candidates: int = 3) -> list[dict[str, Any]]:
    raw = payload.get("top_k_predictions")
    if not isinstance(raw, list):
        return []
    out = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        try:
            rank = int(item.get("rank", idx))
        except (TypeError, ValueError):
            rank = idx
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        out.append(
            {
                "rank": rank,
                "hs_big_class": str(item.get("hs_big_class", "")).strip(),
                "confidence": confidence,
                "reason": str(item.get("reason", "")).strip(),
            }
        )
    out.sort(key=lambda row: row["rank"])
    return out[:max(1, max_candidates)]


def get_scores(topk: list[dict[str, Any]]) -> tuple[str, float, float, float]:
    if not topk:
        return "", 0.0, 0.0, 0.0
    top1_label = topk[0]["hs_big_class"]
    top1_conf = float(topk[0]["confidence"])
    top2_conf = float(topk[1]["confidence"]) if len(topk) > 1 else 0.0
    top3_conf = float(topk[2]["confidence"]) if len(topk) > 2 else 0.0
    return top1_label, top1_conf, top1_conf - top2_conf, top2_conf - top3_conf


def confidence_band(top1_conf: float, margin12: float) -> str:
    if top1_conf >= 0.90 and margin12 >= 0.75:
        return "very_high"
    if top1_conf >= 0.80 and margin12 >= 0.60:
        return "high"
    if top1_conf >= 0.70 and margin12 >= 0.40:
        return "medium_high"
    if top1_conf >= 0.60 and margin12 >= 0.25:
        return "medium"
    return "low"


def rule_matches_topk_slice(
    rule: dict[str, Any],
    top1_label: str,
    confidence_tier: str,
    top1_conf: float,
    margin12: float,
) -> bool:
    if str(rule.get("pred_label", "")).strip() != top1_label:
        return False

    rule_tier = str(rule.get("confidence_tier", "")).strip()
    if rule_tier and rule_tier != confidence_tier:
        return False

    bands = rule.get("confidence_bands", rule.get("confidence_band", []))
    if isinstance(bands, str):
        bands = [bands]
    if bands:
        allowed_bands = {str(band).strip() for band in bands if str(band).strip()}
        if confidence_band(top1_conf, margin12) not in allowed_bands:
            return False

    if "min_confidence" in rule and top1_conf < float(rule["min_confidence"]):
        return False
    if "max_confidence" in rule and top1_conf > float(rule["max_confidence"]):
        return False
    if "min_top1_top2_margin" in rule and margin12 < float(rule["min_top1_top2_margin"]):
        return False
    if "max_top1_top2_margin" in rule and margin12 > float(rule["max_top1_top2_margin"]):
        return False

    return True


def route_row(
    payload: dict[str, Any],
    direct_conf: float,
    direct_margin: float,
    direct_high_conf: float,
    direct_high_margin: float,
    topk_conf: float,
    downgrade_direct_normal_labels: set[str] | None = None,
    downgrade_direct_all_labels: set[str] | None = None,
    topk_to_manual_labels: set[str] | None = None,
    manual_topk_rules: list[dict[str, Any]] | None = None,
    promote_topk_rules: list[dict[str, Any]] | None = None,
    max_candidates: int = 3,
) -> dict[str, Any]:
    downgrade_direct_normal_labels = downgrade_direct_normal_labels or set()
    downgrade_direct_all_labels = downgrade_direct_all_labels or set()
    topk_to_manual_labels = topk_to_manual_labels or set()
    manual_topk_rules = manual_topk_rules or []
    promote_topk_rules = promote_topk_rules or []
    topk = normalize_topk(payload, max_candidates=max_candidates)
    top1_label, top1_conf, margin12, margin23 = get_scores(topk)

    if top1_label and top1_conf >= direct_conf and margin12 >= direct_margin:
        route = "direct_top1"
        workflow = "auto_accept_top1"
        review_level = "none"
        confidence_tier = (
            "high" if top1_conf >= direct_high_conf and margin12 >= direct_high_margin else "normal"
        )
        rationale = (
            f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
            "meets direct top1 acceptance thresholds."
        )
        if top1_label in downgrade_direct_all_labels:
            route = "topk_assist"
            workflow = "review_topk_candidates"
            review_level = "candidate_selection"
            confidence_tier = f"guarded_{confidence_tier}"
            rationale = (
                f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
                "meets direct thresholds, but this predicted class is guarded in all direct tiers."
            )
        elif confidence_tier == "normal" and top1_label in downgrade_direct_normal_labels:
            route = "topk_assist"
            workflow = "review_topk_candidates"
            review_level = "candidate_selection"
            confidence_tier = "guarded_candidate"
            rationale = (
                f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
                "meets general direct thresholds, but this predicted class is guarded in normal tier."
            )
    elif top1_label and top1_conf >= topk_conf:
        route = "topk_assist"
        workflow = "review_topk_candidates"
        review_level = "candidate_selection"
        confidence_tier = "candidate"
        rationale = (
            f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
            "not enough for direct acceptance, but candidates are informative."
        )
    else:
        route = "manual_review"
        workflow = "manual_review_required"
        review_level = "full_review"
        confidence_tier = "low"
        rationale = (
            f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
            "candidate set is too weak for reliable assisted routing."
        )

    if route == "topk_assist" and top1_label:
        for rule in promote_topk_rules:
            if rule_matches_topk_slice(rule, top1_label, confidence_tier, top1_conf, margin12):
                route = "direct_top1"
                workflow = "auto_accept_top1"
                review_level = "none"
                confidence_tier = f"promoted_{confidence_tier}"
                rationale = (
                    f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
                    "promoted from top-k assist by refined validation-derived rule."
                )
                break

    if route == "topk_assist" and top1_label:
        for rule in manual_topk_rules:
            if rule_matches_topk_slice(rule, top1_label, confidence_tier, top1_conf, margin12):
                route = "manual_review"
                workflow = "manual_review_required"
                review_level = "full_review"
                confidence_tier = f"manual_rule_{confidence_tier}"
                rationale = (
                    f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
                    "this top-k slice had weak validation Top3 hit rate."
                )
                break

    if route == "topk_assist" and top1_label in topk_to_manual_labels:
        route = "manual_review"
        workflow = "manual_review_required"
        review_level = "full_review"
        confidence_tier = f"manual_guard_{confidence_tier}"
        rationale = (
            f"top1 confidence={top1_conf:.6f}, margin={margin12:.6f}; "
            "top-k candidates for this predicted class were not reliable enough."
        )

    return {
        "row_id": int(payload["row_id"]),
        "route": route,
        "workflow": workflow,
        "human_review_level": review_level,
        "confidence_tier": confidence_tier,
        "auto_accept": route == "direct_top1",
        "top1_label": top1_label,
        "top1_confidence": round(top1_conf, 6),
        "top1_top2_margin": round(margin12, 6),
        "top2_top3_margin": round(margin23, 6),
        "top_k_predictions": topk,
        "source_need_human_review": bool(payload.get("need_human_review", False)),
        "route_reason": rationale,
    }


def load_guard_config(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "downgrade_direct_normal_pred_labels": [],
            "downgrade_direct_all_pred_labels": [],
            "topk_to_manual_pred_labels": [],
            "manual_topk_rules": [],
            "promote_topk_rules": [],
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    normal_labels = data.get("downgrade_direct_normal_pred_labels", [])
    all_labels = data.get("downgrade_direct_all_pred_labels", [])
    manual_labels = data.get("topk_to_manual_pred_labels", [])
    manual_rules = data.get("manual_topk_rules", [])
    promote_rules = data.get("promote_topk_rules", [])
    if not isinstance(normal_labels, list):
        raise ValueError("guard config field downgrade_direct_normal_pred_labels must be a list")
    if not isinstance(all_labels, list):
        raise ValueError("guard config field downgrade_direct_all_pred_labels must be a list")
    if not isinstance(manual_labels, list):
        raise ValueError("guard config field topk_to_manual_pred_labels must be a list")
    if not isinstance(manual_rules, list):
        raise ValueError("guard config field manual_topk_rules must be a list")
    if not isinstance(promote_rules, list):
        raise ValueError("guard config field promote_topk_rules must be a list")
    return {
        "downgrade_direct_normal_pred_labels": [
            str(label).strip() for label in normal_labels if str(label).strip()
        ],
        "downgrade_direct_all_pred_labels": [
            str(label).strip() for label in all_labels if str(label).strip()
        ],
        "topk_to_manual_pred_labels": [
            str(label).strip() for label in manual_labels if str(label).strip()
        ],
        "manual_topk_rules": manual_rules,
        "promote_topk_rules": promote_rules,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    gold: dict[int, str],
    context: dict[int, dict[str, str]] | None = None,
) -> None:
    context = context or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "row_id",
        "item_description",
        "llm_text",
        "route",
        "workflow",
        "human_review_level",
        "confidence_tier",
        "auto_accept",
        "top1_label",
        "top1_confidence",
        "top1_top2_margin",
        "top2_top3_margin",
        "top2_label",
        "top2_confidence",
        "top3_label",
        "top3_confidence",
        "top4_label",
        "top4_confidence",
        "top5_label",
        "top5_confidence",
        "gold_label",
        "top1_correct",
        "top2_hit",
        "top3_hit",
        "top4_hit",
        "top5_hit",
        "source_need_human_review",
        "route_reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            topk = row["top_k_predictions"]
            labels = [item["hs_big_class"] for item in topk]
            gold_label = gold.get(row["row_id"], "")
            row_context = context.get(row["row_id"], {})
            writer.writerow(
                {
                    **{field: row.get(field, "") for field in fields},
                    "item_description": row_context.get("item_description", ""),
                    "llm_text": row_context.get("llm_text", ""),
                    "top2_label": labels[1] if len(labels) > 1 else "",
                    "top2_confidence": topk[1]["confidence"] if len(topk) > 1 else "",
                    "top3_label": labels[2] if len(labels) > 2 else "",
                    "top3_confidence": topk[2]["confidence"] if len(topk) > 2 else "",
                    "top4_label": labels[3] if len(labels) > 3 else "",
                    "top4_confidence": topk[3]["confidence"] if len(topk) > 3 else "",
                    "top5_label": labels[4] if len(labels) > 4 else "",
                    "top5_confidence": topk[4]["confidence"] if len(topk) > 4 else "",
                    "gold_label": gold_label,
                    "top1_correct": (labels[:1] == [gold_label]) if gold_label else "",
                    "top2_hit": (gold_label in labels[:2]) if gold_label else "",
                    "top3_hit": (gold_label in labels[:3]) if gold_label else "",
                    "top4_hit": (gold_label in labels[:4]) if gold_label else "",
                    "top5_hit": (gold_label in labels[:5]) if gold_label else "",
                }
            )


def write_route_csvs(
    prefix: Path,
    rows: list[dict[str, Any]],
    gold: dict[int, str],
    context: dict[int, dict[str, str]] | None = None,
) -> dict[str, str]:
    outputs = {}
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        route_path = prefix.with_name(f"{prefix.name}_{route}.csv")
        write_csv(route_path, [row for row in rows if row["route"] == route], gold, context)
        outputs[route] = str(route_path)
    return outputs


def route_metrics(rows: list[dict[str, Any]], gold: dict[int, str]) -> dict[str, Any]:
    total = len(rows)
    by_route: dict[str, dict[str, Any]] = {}
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        current = [row for row in rows if row["route"] == route]
        labels = [[item["hs_big_class"] for item in row["top_k_predictions"]] for row in current]
        gold_labels = [gold.get(row["row_id"], "") for row in current]
        has_gold = [idx for idx, label in enumerate(gold_labels) if label]
        summary = {
            "rows": len(current),
            "coverage": round(len(current) / total, 6) if total else 0.0,
            "avg_confidence": round(
                sum(float(row["top1_confidence"]) for row in current) / len(current), 6
            )
            if current
            else None,
            "avg_margin": round(
                sum(float(row["top1_top2_margin"]) for row in current) / len(current), 6
            )
            if current
            else None,
            "confidence_tier_counts": dict(Counter(row["confidence_tier"] for row in current)),
        }
        if has_gold:
            top1 = sum(labels[idx][:1] == [gold_labels[idx]] for idx in has_gold) / len(has_gold)
            top2 = sum(gold_labels[idx] in labels[idx][:2] for idx in has_gold) / len(has_gold)
            top3 = sum(gold_labels[idx] in labels[idx][:3] for idx in has_gold) / len(has_gold)
            top4 = sum(gold_labels[idx] in labels[idx][:4] for idx in has_gold) / len(has_gold)
            top5 = sum(gold_labels[idx] in labels[idx][:5] for idx in has_gold) / len(has_gold)
            summary.update(
                {
                    "top1_accuracy": round(top1, 6),
                    "top2_hit_rate": round(top2, 6),
                    "top3_hit_rate": round(top3, 6),
                    "top4_hit_rate": round(top4, 6),
                    "top5_hit_rate": round(top5, 6),
                }
            )
        by_route[route] = summary

    direct = by_route["direct_top1"]
    topk = by_route["topk_assist"]
    review = by_route["manual_review"]
    return {
        "rows": total,
        "route_counts": {route: row["rows"] for route, row in by_route.items()},
        "routes": by_route,
        "operating_summary": {
            "auto_accept_rows": direct["rows"],
            "auto_accept_coverage": direct["coverage"],
            "auto_accept_top1_accuracy": direct.get("top1_accuracy"),
            "candidate_selection_rows": topk["rows"],
            "candidate_selection_coverage": topk["coverage"],
            "candidate_selection_top3_hit_rate": topk.get("top3_hit_rate"),
            "candidate_selection_top5_hit_rate": topk.get("top5_hit_rate"),
            "manual_review_rows": review["rows"],
            "manual_review_coverage": review["coverage"],
        },
    }


def route_diagnostics(rows: list[dict[str, Any]], gold: dict[int, str]) -> dict[str, Any]:
    if not gold:
        return {}

    diagnostics: dict[str, Any] = {}
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        current = [row for row in rows if row["route"] == route]
        gold_counts: Counter[str] = Counter()
        top1_confusions: Counter[tuple[str, str]] = Counter()
        top3_misses: Counter[tuple[str, str]] = Counter()
        for row in current:
            true_label = gold.get(row["row_id"], "")
            if not true_label:
                continue
            labels = [item["hs_big_class"] for item in row["top_k_predictions"]]
            gold_counts[true_label] += 1
            top1_label = labels[0] if labels else ""
            if top1_label != true_label:
                top1_confusions[(true_label, top1_label)] += 1
            if true_label not in labels[:3]:
                top3_misses[(true_label, top1_label)] += 1

        diagnostics[route] = {
            "gold_distribution_top10": [
                {"gold": label, "count": count} for label, count in gold_counts.most_common(10)
            ],
            "top1_confusions_top10": [
                {"gold": gold_label, "pred": pred_label, "count": count}
                for (gold_label, pred_label), count in top1_confusions.most_common(10)
            ],
            "top3_misses_top10": [
                {"gold": gold_label, "top1_pred": pred_label, "count": count}
                for (gold_label, pred_label), count in top3_misses.most_common(10)
            ],
        }
    return diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--route-prefix", type=Path, default=DEFAULT_ROUTE_PREFIX)
    parser.add_argument(
        "--guard-config",
        type=Path,
        default=None,
        help=(
            "Optional JSON config with direct/top-k guard and promotion rules. "
            f"A suggested config may be stored at {DEFAULT_GUARD_CONFIG}."
        ),
    )
    parser.add_argument("--direct-conf", type=float, default=0.75)
    parser.add_argument("--direct-margin", type=float, default=0.45)
    parser.add_argument("--direct-high-conf", type=float, default=0.90)
    parser.add_argument("--direct-high-margin", type=float, default=0.75)
    parser.add_argument("--topk-conf", type=float, default=0.45)
    parser.add_argument("--max-candidates", type=int, default=3)
    args = parser.parse_args()

    predictions = load_predictions(args.pred)
    gold = load_gold(args.gold)
    context = load_context(args.gold)
    guard_config = load_guard_config(args.guard_config)
    downgrade_labels = set(guard_config["downgrade_direct_normal_pred_labels"])
    downgrade_all_labels = set(guard_config["downgrade_direct_all_pred_labels"])
    topk_to_manual_labels = set(guard_config["topk_to_manual_pred_labels"])
    routed = [
        route_row(
            payload,
            direct_conf=args.direct_conf,
            direct_margin=args.direct_margin,
            direct_high_conf=args.direct_high_conf,
            direct_high_margin=args.direct_high_margin,
            topk_conf=args.topk_conf,
            downgrade_direct_normal_labels=downgrade_labels,
            downgrade_direct_all_labels=downgrade_all_labels,
            topk_to_manual_labels=topk_to_manual_labels,
            manual_topk_rules=guard_config["manual_topk_rules"],
            promote_topk_rules=guard_config["promote_topk_rules"],
            max_candidates=args.max_candidates,
        )
        for payload in predictions
    ]

    write_jsonl(args.out_jsonl, routed)
    write_csv(args.out_csv, routed, gold, context)
    route_csvs = write_route_csvs(args.route_prefix, routed, gold, context)
    report = {
        "input_prediction": str(args.pred),
        "gold": str(args.gold) if gold else None,
        "thresholds": {
            "direct_top1": {"confidence": args.direct_conf, "top1_top2_margin": args.direct_margin},
            "direct_top1_high_subtier": {
                "confidence": args.direct_high_conf,
                "top1_top2_margin": args.direct_high_margin,
            },
            "topk_assist_min_confidence": args.topk_conf,
            "max_candidates": args.max_candidates,
            "downgrade_direct_normal_pred_labels": guard_config["downgrade_direct_normal_pred_labels"],
            "downgrade_direct_all_pred_labels": guard_config["downgrade_direct_all_pred_labels"],
            "topk_to_manual_pred_labels": guard_config["topk_to_manual_pred_labels"],
            "manual_topk_rules": guard_config["manual_topk_rules"],
            "promote_topk_rules": guard_config["promote_topk_rules"],
        },
        **route_metrics(routed, gold),
        "diagnostics": route_diagnostics(routed, gold),
        "outputs": {
            "jsonl": str(args.out_jsonl),
            "csv": str(args.out_csv),
            "route_csvs": route_csvs,
            "report": str(args.report),
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
