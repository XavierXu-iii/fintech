import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd


BASE = Path("outputs/us_cn_accurate_mapping")
STANDARD_PATH = BASE / "product_to_cn_code_standard.csv"
CHINA_TARIFF_PATH = Path("outputs/direct_data_probe/szevl_2026_tariff.xlsx")


MANUAL_CODES = {
    "train:1032": {
        "code": "8536610000",
        "confidence": "0.93",
        "source": "manual_underlying_hts_853661",
        "note": (
            "The CROSS reasoning states that 9902.23.30 is a special treatment "
            "line whose underlying lamp-holder subheading is 8536.61.0000."
        ),
    },
    "train:4678": {
        "code": "8536610000",
        "confidence": "0.93",
        "source": "manual_underlying_hts_853661",
        "note": (
            "The product is a porcelain lamp holder with socket; CROSS reasoning "
            "states the underlying subheading is 8536.61.0000."
        ),
    },
    "train:2000": {
        "code": "8401409040",
        "confidence": "0.90",
        "source": "manual_underlying_hts_840140",
        "note": (
            "The CROSS reasoning gives underlying HTS 8401.40.00. The China "
            "line explicitly covers nuclear reactor pressure vessels/top plates "
            "and control rod drive structures."
        ),
    },
    "train:8024": {
        "code": "7507200000",
        "confidence": "0.70",
        "source": "manual_description_lookup",
        "note": (
            "CROSS did not provide a HTS code. Hastelloy C276 is a nickel alloy; "
            "nipples are threaded short pipe fittings used to connect valves and fittings."
        ),
    },
}


def load_china_name_lookup():
    df = pd.read_excel(CHINA_TARIFF_PATH, sheet_name=0, header=1, dtype=str)
    code_col = df.columns[0]
    name_col = df.columns[1]
    lookup = {}
    for _, row in df.iterrows():
        code = "".join(ch for ch in str(row.get(code_col, "")) if ch.isdigit())
        if len(code) >= 10:
            lookup[code[:10]] = str(row.get(name_col, "")).strip()
    return lookup


def main():
    name_lookup = load_china_name_lookup()
    std = pd.read_csv(STANDARD_PATH, dtype=str).fillna("")
    rows = []

    for _, r in std.iterrows():
        record = r.to_dict()
        codes = json.loads(record["cn_codes_json"]) if record["cn_codes_json"] else []
        standard_type = record["standard_type"]

        final_code = record["primary_cn_code"]
        final_name = record["primary_cn_name"]
        final_confidence = ""
        source = ""
        reliability = ""
        note = ""
        preserve_multi = False

        if standard_type == "single_cn_code":
            if codes:
                final_confidence = str(codes[0].get("confidence", ""))
            source = "mapped_single_cn_code"
            if str(record["need_human_review"]).lower() == "false":
                reliability = "high"
                note = "Single mapped China code; suitable as a single label."
            else:
                reliability = "medium_review_recommended"
                note = "Single mapped China code, but the source/ranking was flagged for review."
        elif standard_type == "multi_cn_code_same_chapter":
            if codes:
                final_code = codes[0]["cn_code"]
                final_name = codes[0]["cn_name"]
                final_confidence = str(codes[0].get("confidence", ""))
            source = "selected_primary_same_chapter"
            reliability = "medium"
            preserve_multi = True
            note = (
                "Multiple China detail codes in the same chapter; forced single "
                "label uses the first primary item, while detail-level use should preserve multilabels."
            )
        elif standard_type == "multi_cn_code_multi_chapter":
            if codes:
                final_code = codes[0]["cn_code"]
                final_name = codes[0]["cn_name"]
                final_confidence = str(codes[0].get("confidence", ""))
            source = "forced_primary_cross_chapter"
            reliability = "low_for_exact_code_medium_for_primary_class"
            preserve_multi = True
            note = (
                "Composite goods across chapters; forced single label uses the first "
                "US code mapped by CROSS. Preserve all codes or split items for accurate use."
            )
        elif standard_type == "unresolved":
            manual = MANUAL_CODES.get(record["record_id"])
            if manual:
                final_code = manual["code"]
                final_name = name_lookup.get(final_code, "")
                final_confidence = manual["confidence"]
                source = manual["source"]
                note = manual["note"]
                reliability = (
                    "manual_low_review_recommended"
                    if record["record_id"] == "train:8024"
                    else "manual_medium"
                )
                codes = [
                    {
                        "cn_code": final_code,
                        "cn_name": final_name,
                        "cn_chapter": final_code[:2],
                        "source_us_codes": json.loads(record["us_codes_json"])
                        if record["us_codes_json"]
                        else [],
                        "confidence": float(final_confidence),
                        "need_human_review": True,
                        "review_reason": "manual_unresolved_fill",
                        "top5_candidates": [],
                    }
                ]
            else:
                source = "unresolved_no_manual"
                reliability = "unresolved"
                note = "No manual fallback available."

        record.update(
            {
                "final_cn_code": final_code,
                "final_cn_name": final_name,
                "final_cn_chapter": final_code[:2] if final_code else "",
                "final_confidence": final_confidence,
                "final_selection_source": source,
                "final_reliability": reliability,
                "final_selection_note": note,
                "preserve_multi_codes": preserve_multi,
                "resolved_cn_codes_json": json.dumps(codes, ensure_ascii=False),
            }
        )
        rows.append(record)

    out_csv = BASE / "product_to_cn_code_manual_selected.csv"
    out_jsonl = BASE / "product_to_cn_code_manual_selected.jsonl"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "records": len(rows),
        "unfilled_final_code": sum(not r["final_cn_code"] for r in rows),
        "final_selection_source_counts": dict(
            Counter(r["final_selection_source"] for r in rows)
        ),
        "final_reliability_counts": dict(Counter(r["final_reliability"] for r in rows)),
        "preserve_multi_codes_count": sum(bool(r["preserve_multi_codes"]) for r in rows),
        "manual_filled_records": {
            record_id: {
                **manual,
                "name": name_lookup.get(manual["code"], ""),
            }
            for record_id, manual in MANUAL_CODES.items()
        },
        "outputs": {
            "csv": str(out_csv),
            "jsonl": str(out_jsonl),
        },
    }
    (BASE / "product_to_cn_code_manual_selected_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
