import csv
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


USITC_EXPORT_URL = (
    "https://hts.usitc.gov/reststop/exportList?"
    "format=JSON&from=0101&to=9999&styles=false"
)


def normalize_china_code(raw):
    s = "" if raw is None else str(raw).strip()
    if not s or s.lower() == "nan":
        return "", "", "", ""

    if "." in s:
        left, right = s.split(".", 1)
        left = re.sub(r"\D", "", left)
        right = re.sub(r"\D", "", right)
        if len(left) == 7:
            left = left.zfill(8)
        full = left + right
        base8 = left[:8]
    else:
        digits = re.sub(r"\D", "", s)
        if len(digits) == 7:
            digits = digits.zfill(8)
        full = digits
        base8 = digits[:8] if len(digits) >= 8 else digits

    return full, base8, base8[:6], base8[:2]


def normalize_us_code(htsno):
    return re.sub(r"\D", "", htsno or "")


def load_us_hts(cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        with urllib.request.urlopen(USITC_EXPORT_URL, timeout=180) as resp:
            cache_path.write_bytes(resp.read())
    return json.loads(cache_path.read_text(encoding="utf-8"))


def build_china_indexes(china_path):
    df = pd.read_excel(china_path, dtype=str)
    big_col = df.columns[1]
    sub_col = df.columns[2]
    code_col = df.columns[3]
    name_col = df.columns[4]

    rows = []
    for _, row in df.iterrows():
        full, base8, hs6, chapter = normalize_china_code(row[code_col])
        if not chapter:
            continue
        item = {
            "cn_raw_code": row[code_col],
            "cn_full_code": full,
            "cn_base8": base8,
            "cn_hs6": hs6,
            "cn_chapter": chapter,
            "cn_big_class": row[big_col],
            "cn_sub_class": row[sub_col],
            "cn_name": row[name_col],
        }
        rows.append(item)

    indexes = {
        "full": defaultdict(list),
        "base8": defaultdict(list),
        "hs6": defaultdict(list),
        "chapter": defaultdict(list),
    }
    for item in rows:
        indexes["full"][item["cn_full_code"]].append(item)
        indexes["base8"][item["cn_base8"]].append(item)
        indexes["hs6"][item["cn_hs6"]].append(item)
        indexes["chapter"][item["cn_chapter"]].append(item)

    return rows, indexes


def choose_candidates(us_digits, indexes):
    base8 = us_digits[:8] if len(us_digits) >= 8 else ""
    hs6 = us_digits[:6] if len(us_digits) >= 6 else ""
    chapter = us_digits[:2] if len(us_digits) >= 2 else ""

    if len(us_digits) >= 8 and indexes["base8"].get(base8):
        return "base8", indexes["base8"][base8]
    if len(us_digits) >= 6 and indexes["hs6"].get(hs6):
        return "hs6", indexes["hs6"][hs6]
    if indexes["chapter"].get(chapter):
        return "chapter", indexes["chapter"][chapter]
    return "none", []


def compact(values, limit=8):
    vals = []
    for value in values:
        if value not in vals:
            vals.append(value)
    text = " | ".join(vals[:limit])
    if len(vals) > limit:
        text += f" | ...(+{len(vals) - limit})"
    return text


def main():
    base = Path(".")
    outdir = base / "outputs" / "us_cn_hs_mapping"
    outdir.mkdir(parents=True, exist_ok=True)

    china_path = next(base.glob("*shcode*.xlsx"))
    us_cache = outdir / "usitc_export_0101_9999.json"
    us_rows = load_us_hts(us_cache)
    china_rows, indexes = build_china_indexes(china_path)

    master_rows = []
    pair_rows = []
    for row in us_rows:
        htsno = row.get("htsno") or ""
        us_digits = normalize_us_code(htsno)
        if not us_digits:
            continue

        level = len(us_digits)
        us_base8 = us_digits[:8] if level >= 8 else ""
        us_hs6 = us_digits[:6] if level >= 6 else ""
        us_chapter = us_digits[:2]
        match_level, candidates = choose_candidates(us_digits, indexes)
        big_classes = sorted({c["cn_big_class"] for c in candidates})
        base8s = sorted({c["cn_base8"] for c in candidates})

        master_rows.append(
            {
                "us_htsno": htsno,
                "us_digits": us_digits,
                "us_level": level,
                "us_base8": us_base8,
                "us_hs6": us_hs6,
                "us_chapter": us_chapter,
                "us_description": row.get("description") or "",
                "us_units": ";".join(row.get("units") or []),
                "us_general_rate": row.get("general") or "",
                "us_special_rate": row.get("special") or "",
                "us_other_rate": row.get("other") or "",
                "match_level": match_level,
                "cn_candidate_count": len(candidates),
                "cn_big_class_count": len(big_classes),
                "cn_big_classes": compact(big_classes, limit=5),
                "cn_base8_candidates": compact(base8s, limit=10),
                "cn_candidate_examples": compact(
                    [
                        f"{c['cn_base8']} {c['cn_name']}"
                        for c in candidates
                    ],
                    limit=6,
                ),
            }
        )

        if match_level in {"base8", "hs6"}:
            for candidate in candidates:
                pair_rows.append(
                    {
                        "us_htsno": htsno,
                        "us_digits": us_digits,
                        "us_description": row.get("description") or "",
                        "match_level": match_level,
                        **candidate,
                    }
                )

    master_path = outdir / "us_to_cn_mapping_master.csv"
    pair_path = outdir / "us_to_cn_candidate_pairs.csv"
    summary_path = outdir / "summary.json"

    with master_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        writer.writeheader()
        writer.writerows(master_rows)

    with pair_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)

    by_level = Counter(r["us_level"] for r in master_rows)
    match_by_level = defaultdict(Counter)
    for r in master_rows:
        match_by_level[str(r["us_level"])][r["match_level"]] += 1

    hts10 = [r for r in master_rows if r["us_level"] == 10]
    summary = {
        "us_source": USITC_EXPORT_URL,
        "china_source_file": str(china_path),
        "us_total_rows_with_code": len(master_rows),
        "us_code_length_counts": dict(sorted(by_level.items())),
        "china_rows": len(china_rows),
        "china_unique_base8": len(indexes["base8"]),
        "china_unique_hs6": len(indexes["hs6"]),
        "master_csv": str(master_path),
        "candidate_pairs_csv": str(pair_path),
        "match_counts_all_us_rows": dict(Counter(r["match_level"] for r in master_rows)),
        "match_counts_by_us_level": {
            level: dict(counter) for level, counter in sorted(match_by_level.items())
        },
        "hts10_match_rates": {
            level: {
                "count": sum(r["match_level"] == level for r in hts10),
                "rate": (
                    sum(r["match_level"] == level for r in hts10) / len(hts10)
                    if hts10
                    else 0
                ),
            }
            for level in ["base8", "hs6", "chapter", "none"]
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
