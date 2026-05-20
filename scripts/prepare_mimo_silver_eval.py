from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
DEFAULT_TRAIN = SPLIT_DIR / "silver_labeled_train.csv"
DEFAULT_TEST = SPLIT_DIR / "silver_labeled_test_gold.csv"
DEFAULT_INPUT = SPLIT_DIR / "mimo_silver_all_input.jsonl"
DEFAULT_GOLD = SPLIT_DIR / "mimo_silver_all_gold.csv"


def load_rows(path: Path, split: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = (row.get("llm_text") or row.get("item_description") or "").strip()
            label = (row.get("silver_label") or "").strip()
            row_id = (row.get("row_id") or "").strip()
            if not row_id or not text or not label:
                continue
            out = dict(row)
            out["split"] = split
            out["text"] = text
            rows.append(out)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hidden-label MiMo evaluation input from silver labels.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--input-out", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gold-out", type=Path, default=DEFAULT_GOLD)
    args = parser.parse_args()

    rows = load_rows(args.train, "train") + load_rows(args.test, "test")
    seen: set[int] = set()
    deduped: list[dict[str, str]] = []
    for row in rows:
        row_id = int(row["row_id"])
        if row_id in seen:
            continue
        seen.add(row_id)
        deduped.append(row)

    args.input_out.parent.mkdir(parents=True, exist_ok=True)
    with args.input_out.open("w", encoding="utf-8") as file:
        for row in deduped:
            file.write(json.dumps({"row_id": int(row["row_id"]), "text": row["text"]}, ensure_ascii=False) + "\n")

    fieldnames = [
        "row_id",
        "split",
        "item_description",
        "llm_text",
        "extracted_hs_codes",
        "mapped_big_classes",
        "silver_label",
        "label_status",
        "direct_label_source",
    ]
    with args.gold_out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in deduped:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    print(json.dumps({"rows": len(deduped), "input": str(args.input_out), "gold": str(args.gold_out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
