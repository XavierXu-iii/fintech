from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "silver_labeled_test_gold.csv"
DEFAULT_PRED = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "trained_hf_ensemble_top3_test_output.jsonl"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "trained_hf_ensemble_banded_eval.json"


DEFAULT_BANDS = [
    ("auto_high", 0.90, 0.75),
    ("auto_normal", 0.75, 0.45),
    ("review_candidate", 0.50, 0.20),
    ("must_review", None, None),
]


def load_gold(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return {int(row["row_id"]): row["silver_label"] for row in reader}


def load_predictions(path: Path) -> dict[int, dict[str, object]]:
    predictions = {}
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if "row_id" not in payload:
                raise ValueError(f"Missing row_id on line {line_no}")
            predictions[int(payload["row_id"])] = payload
    return predictions


def top_k(payload: dict[str, object]) -> list[dict[str, object]]:
    values = payload.get("top_k_predictions")
    if not isinstance(values, list):
        return []
    out = []
    for idx, item in enumerate(values, start=1):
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
                "label": str(item.get("hs_big_class", "")).strip(),
                "confidence": confidence,
            }
        )
    out.sort(key=lambda row: row["rank"])
    return out[:3]


def row_features(payload: dict[str, object]) -> tuple[str, float, float]:
    candidates = top_k(payload)
    if not candidates:
        return "", 0.0, 0.0
    top1 = candidates[0]
    top2_conf = candidates[1]["confidence"] if len(candidates) > 1 else 0.0
    return top1["label"], top1["confidence"], top1["confidence"] - top2_conf


def assign_band(confidence: float, margin: float, bands: list[tuple[str, float | None, float | None]]) -> str:
    for name, min_conf, min_margin in bands:
        if min_conf is None or (confidence >= min_conf and margin >= min_margin):
            return name
    return bands[-1][0]


def evaluate_bands(
    gold: dict[int, str],
    predictions: dict[int, dict[str, object]],
    bands: list[tuple[str, float | None, float | None]],
) -> dict[str, object]:
    rows = []
    for row_id, true_label in gold.items():
        pred_label, confidence, margin = row_features(predictions.get(row_id, {}))
        rows.append(
            {
                "row_id": row_id,
                "gold": true_label,
                "pred": pred_label,
                "correct": pred_label == true_label,
                "confidence": confidence,
                "margin": margin,
                "band": assign_band(confidence, margin, bands),
            }
        )

    band_rows = []
    for name, min_conf, min_margin in bands:
        current = [row for row in rows if row["band"] == name]
        correct = sum(row["correct"] for row in current)
        count = len(current)
        band_rows.append(
            {
                "band": name,
                "rule": (
                    "fallback"
                    if min_conf is None
                    else f"top1_confidence >= {min_conf} and top1_top2_margin >= {min_margin}"
                ),
                "rows": count,
                "coverage": round(count / len(rows), 6) if rows else 0.0,
                "accuracy": round(correct / count, 6) if count else None,
                "avg_confidence": round(sum(row["confidence"] for row in current) / count, 6) if count else None,
                "avg_margin": round(sum(row["margin"] for row in current) / count, 6) if count else None,
            }
        )

    cumulative = []
    accepted = set()
    for name, min_conf, _ in bands:
        if min_conf is None:
            continue
        accepted.update(row["row_id"] for row in rows if row["band"] == name)
        current = [row for row in rows if row["row_id"] in accepted]
        correct = sum(row["correct"] for row in current)
        cumulative.append(
            {
                "accept_through_band": name,
                "auto_rows": len(current),
                "auto_coverage": round(len(current) / len(rows), 6) if rows else 0.0,
                "auto_accuracy": round(correct / len(current), 6) if current else None,
                "review_rows": len(rows) - len(current),
            }
        )

    return {
        "rows": len(rows),
        "bands": band_rows,
        "cumulative_auto_accept": cumulative,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--pred", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    report = evaluate_bands(load_gold(args.gold), load_predictions(args.pred), DEFAULT_BANDS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
