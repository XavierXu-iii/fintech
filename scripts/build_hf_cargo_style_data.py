from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

import experiment_hf_strategies as exp  # noqa: E402
import experiment_hf_cargo_style as style  # noqa: E402


OUT_CSV = PROJECT_ROOT / "data" / "hf_data" / "hf_cargo_style_training.csv"
OUT_JSONL = PROJECT_ROOT / "data" / "hf_data" / "hf_cargo_style_training.jsonl"
OUT_SUMMARY = PROJECT_ROOT / "data" / "hf_data" / "hf_cargo_style_training_summary.json"


def main() -> None:
    silver = exp.read_split("silver_labeled_train.csv")
    allowed_labels = set(silver["silver_label"].unique())
    hf = exp.load_hf(allowed_labels)

    export = hf.copy()
    export["clean_text"] = export["product_description"].map(style.clean_base)
    export["cargo_keywords_text"] = export["product_description"].map(style.cargo_keywords)
    export["cargo_core_text"] = export["product_description"].map(style.cargo_core)
    export = export[
        [
            "record_id",
            "split",
            "product_description",
            "clean_text",
            "cargo_keywords_text",
            "cargo_core_text",
            "silver_label",
            "final_cn_code",
            "final_cn_name",
            "final_cn_chapter",
            "final_reliability",
            "big_class_training_ok",
            "preserve_multi_codes",
            "sample_weight",
        ]
    ].copy()
    export.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    with OUT_JSONL.open("w", encoding="utf-8") as file:
        for row in export.to_dict(orient="records"):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "rows": int(len(export)),
        "columns": list(export.columns),
        "label_counts": export["silver_label"].value_counts().to_dict(),
        "final_reliability_counts": export["final_reliability"].value_counts().to_dict(),
        "recommended_training_view": "clean_text",
        "note": (
            "cargo_keywords_text and cargo_core_text are closer to cargo-description style, "
            "but experiments showed clean_text currently gives better Top1 performance."
        ),
        "outputs": {
            "csv": str(OUT_CSV),
            "jsonl": str(OUT_JSONL),
            "summary": str(OUT_SUMMARY),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
