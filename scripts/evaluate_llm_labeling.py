from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "silver_labeled_test_gold.csv"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "evaluation_report.json"
DEFAULT_CLASS_LIST = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "class_list.json"
ABSTAIN_LABEL = "待人工复核"


def load_gold(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return {int(row["row_id"]): row["silver_label"] for row in reader}


def load_predictions(path: Path) -> dict[int, dict[str, object]]:
    predictions: dict[int, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if "row_id" not in payload:
                raise ValueError(f"Missing row_id on line {line_no}")
            predictions[int(payload["row_id"])] = payload
    return predictions


def load_allowed_labels(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    labels: set[str] = set()
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("hs_big_class"):
                labels.add(str(item["hs_big_class"]).strip())
            elif isinstance(item, str):
                labels.add(item.strip())
    return {label for label in labels if label}


def compute_f1(labels: list[str], gold: dict[int, str], pred_labels: dict[int, str]) -> dict[str, object]:
    per_class = {}
    macro_f1_values = []
    weighted_f1_numer = 0.0
    support_total = 0

    for label in labels:
        tp = fp = fn = support = 0
        for row_id, true_label in gold.items():
            pred_label = pred_labels.get(row_id, "")
            if true_label == label:
                support += 1
            if true_label == label and pred_label == label:
                tp += 1
            elif true_label != label and pred_label == label:
                fp += 1
            elif true_label == label and pred_label != label:
                fn += 1

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        macro_f1_values.append(f1)
        weighted_f1_numer += f1 * support
        support_total += support

    return {
        "macro_f1": round(sum(macro_f1_values) / len(macro_f1_values), 6) if macro_f1_values else 0.0,
        "weighted_f1": round(weighted_f1_numer / support_total, 6) if support_total else 0.0,
        "per_class": per_class,
    }


def as_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_top_k(payload: dict[str, object]) -> list[dict[str, object]]:
    raw_top_k = payload.get("top_k_predictions")
    normalized: list[dict[str, object]] = []

    if isinstance(raw_top_k, list):
        for idx, item in enumerate(raw_top_k, start=1):
            if not isinstance(item, dict):
                continue
            label = str(item.get("hs_big_class", "")).strip()
            rank_value = item.get("rank", idx)
            try:
                rank = int(rank_value)
            except (TypeError, ValueError):
                rank = idx
            normalized.append(
                {
                    "rank": rank,
                    "hs_big_class": label,
                    "confidence": as_float(item.get("confidence")),
                    "reason": str(item.get("reason", "")).strip(),
                }
            )
    elif payload.get("hs_big_class"):
        normalized.append(
            {
                "rank": 1,
                "hs_big_class": str(payload.get("hs_big_class", "")).strip(),
                "confidence": as_float(payload.get("confidence")),
                "reason": str(payload.get("reason", "")).strip(),
            }
        )

    normalized.sort(key=lambda item: int(item.get("rank", 999)))
    return normalized[:3]


def margin(values: list[dict[str, object]], left: int, right: int) -> float | None:
    if len(values) < right:
        return None
    left_conf = values[left - 1].get("confidence")
    right_conf = values[right - 1].get("confidence")
    if not isinstance(left_conf, (int, float)) or not isinstance(right_conf, (int, float)):
        return None
    return float(left_conf) - float(right_conf)


def summarize_numbers(values: list[float]) -> dict[str, object]:
    return {
        "count": len(values),
        "avg": round(sum(values) / len(values), 6) if values else None,
        "median": round(median(values), 6) if values else None,
    }


def evaluate(gold_path: Path, pred_path: Path, class_list_path: Path | None = DEFAULT_CLASS_LIST) -> dict[str, object]:
    gold = load_gold(gold_path)
    predictions = load_predictions(pred_path)
    labels = sorted(set(gold.values()))
    valid_labels = set(labels) | load_allowed_labels(class_list_path)

    top1_pred_labels: dict[int, str] = {}
    review_count = 0
    abstain_count = 0
    missing_count = 0
    invalid_label_rows = 0
    invalid_label_predictions = 0
    top1_match = 0
    top2_match = 0
    top3_match = 0
    top1_answered_match = 0
    answered_count = 0
    review_or_abstain_count = 0
    top1_top2_margins: list[float] = []
    top2_top3_margins: list[float] = []
    rank_confusion: Counter[tuple[int, str, str]] = Counter()
    top3_miss_confusion: Counter[tuple[str, str]] = Counter()

    for row_id, true_label in gold.items():
        payload = predictions.get(row_id)
        if payload is None:
            missing_count += 1
            top1_pred_labels[row_id] = ""
            continue

        top_k = normalize_top_k(payload)
        pred_labels = [str(item.get("hs_big_class", "")).strip() for item in top_k]
        top1_label = pred_labels[0] if pred_labels else ""
        top1_pred_labels[row_id] = top1_label

        need_review = bool(payload.get("need_human_review", False))
        if need_review:
            review_count += 1
        if top1_label == ABSTAIN_LABEL or not top1_label:
            abstain_count += 1
        if need_review or top1_label == ABSTAIN_LABEL or not top1_label:
            review_or_abstain_count += 1

        row_has_invalid_label = False
        for rank, pred_label in enumerate(pred_labels[:3], start=1):
            clean_pred_label = pred_label.strip()
            if clean_pred_label not in valid_labels:
                if clean_pred_label and clean_pred_label != ABSTAIN_LABEL:
                    invalid_label_predictions += 1
                    row_has_invalid_label = True
                continue
            if clean_pred_label != true_label:
                rank_confusion[(rank, true_label, clean_pred_label)] += 1

        if row_has_invalid_label:
            invalid_label_rows += 1

        if top1_label in valid_labels:
            answered_count += 1
            if top1_label == true_label:
                top1_answered_match += 1

        if top1_label == true_label:
            top1_match += 1
        if true_label in pred_labels[:2]:
            top2_match += 1
        if true_label in pred_labels[:3]:
            top3_match += 1
        elif top1_label:
            top3_miss_confusion[(true_label, top1_label)] += 1

        top1_top2 = margin(top_k, 1, 2)
        top2_top3 = margin(top_k, 2, 3)
        if top1_top2 is not None:
            top1_top2_margins.append(top1_top2)
        if top2_top3 is not None:
            top2_top3_margins.append(top2_top3)

    total = len(gold)
    prediction_row_ids = set(predictions)
    extra_prediction_count = len(prediction_row_ids - set(gold))
    f1 = compute_f1(labels, gold, top1_pred_labels)
    top1_confusion = Counter((gold[row_id], top1_pred_labels.get(row_id, "")) for row_id in gold)
    top1_confusions = [
        {"gold": gold_label, "pred": pred_label, "count": count}
        for (gold_label, pred_label), count in top1_confusion.most_common(30)
        if gold_label != pred_label
    ]
    top_k_confusions = [
        {"rank": rank, "gold": gold_label, "pred": pred_label, "count": count}
        for (rank, gold_label, pred_label), count in rank_confusion.most_common(50)
    ]
    top3_miss_confusions = [
        {"gold": gold_label, "top1_pred": pred_label, "count": count}
        for (gold_label, pred_label), count in top3_miss_confusion.most_common(30)
        if gold_label != pred_label
    ]

    return {
        "gold_rows": total,
        "prediction_rows": len(predictions),
        "missing_prediction_rows": missing_count,
        "extra_prediction_rows": extra_prediction_count,
        "review_rows": review_count,
        "abstain_rows": abstain_count,
        "review_or_abstain_rows": review_or_abstain_count,
        "invalid_label_rows": invalid_label_rows,
        "invalid_label_predictions": invalid_label_predictions,
        "coverage_answered_class": round(answered_count / total, 6) if total else 0.0,
        "top1_accuracy": round(top1_match / total, 6) if total else 0.0,
        "top2_accuracy": round(top2_match / total, 6) if total else 0.0,
        "top3_accuracy": round(top3_match / total, 6) if total else 0.0,
        "top1_accuracy_answered_class_rows": round(top1_answered_match / answered_count, 6) if answered_count else 0.0,
        "top1_macro_f1": f1["macro_f1"],
        "top1_weighted_f1": f1["weighted_f1"],
        "top1_top2_margin": summarize_numbers(top1_top2_margins),
        "top2_top3_margin": summarize_numbers(top2_top3_margins),
        "top1_confusions": top1_confusions,
        "top_k_confusions": top_k_confusions,
        "top3_miss_confusions": top3_miss_confusions,
        "accuracy_all_rows": round(top1_match / total, 6) if total else 0.0,
        "accuracy_answered_class_rows": round(top1_answered_match / answered_count, 6) if answered_count else 0.0,
        "macro_f1_all_rows": f1["macro_f1"],
        "weighted_f1_all_rows": f1["weighted_f1"],
        "top_confusions": top1_confusions,
        "per_class": f1["per_class"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM JSONL labels against hidden silver-label gold data.")
    parser.add_argument("predictions", type=Path, help="Path to LLM JSONL output.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="Gold CSV path.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output report JSON path.")
    parser.add_argument("--class-list", type=Path, default=DEFAULT_CLASS_LIST, help="Allowed class list JSON path.")
    args = parser.parse_args()

    report = evaluate(args.gold, args.predictions, args.class_list)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
