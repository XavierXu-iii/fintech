# -*- coding: utf-8 -*-
"""承保风险代理分析脚本。

This script implements module (三) of the course project:
turn free-form cargo descriptions into interpretable underwriting-risk
features. It does not estimate real claim probability because the dataset has
no claim/loss labels.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd


BASE_SCORE = 20
LEVEL_ORDER = ["High", "Medium", "Low", "Review"]


HS_PATTERNS = [
    re.compile(
        r"\b(?:H\s*\.?\s*S\s*\.?|HSCODE|HSC|HSN)\s*"
        r"(?:CODE|CODES|NO|NOS|NUMBER|#)?\s*[:#.]?\s*"
        r"([0-9][0-9.\-/\s]{3,24})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bNCM\s*(?:CODE|NO|#)?\s*[:#.]?\s*([0-9][0-9.\-/\s]{3,24})",
        re.IGNORECASE,
    ),
]

HS_REMOVE_PATTERNS = [
    re.compile(
        r"\b(?:H\s*\.?\s*S\s*\.?|HSCODE|HSC|HSN)\s*"
        r"(?:CODE|CODES|NO|NOS|NUMBER|#)?\s*[:#.]?\s*"
        r"[0-9][0-9.\-/\s]{3,24}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bNCM\s*(?:CODE|NO|#)?\s*[:#.]?\s*[0-9][0-9.\-/\s]{3,24}",
        re.IGNORECASE,
    ),
]

NOISE_PATTERNS = [
    re.compile(r"\b[A-Z]{4}\d{7}\b"),  # container number
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:KGS?|KILOS?|CBM|M3|PCS|CTNS|CARTONS?|PACKAGES?|PKGS?|PALLETS?)\b"),
    re.compile(r"\b(?:INV|INVOICE|PO|P/O|ORDER|MODEL|NO|NUMBER|REF|TAX CODE)\s*[:#.-]?\s*[A-Z0-9/-]{3,}\b"),
    re.compile(r"\bVIN\s*[:#.-]?\s*[A-Z0-9]{8,}\b"),
]

NOISE_PHRASES = [
    "AS PER BL",
    "AS PER B/L",
    "AS PER INVOICE",
    "AS PER INV",
    "SEE ATTACHED",
    "SAID TO CONTAIN",
    "FREIGHT PREPAID",
    "TOTAL",
    "N/M",
    "NIL",
    "N/A",
    "UNKNOWN",
]


@dataclass(frozen=True)
class ThemeRule:
    theme: str
    pattern: re.Pattern[str]
    strong_exclusion: bool
    danger_increment: int = 0
    equipment_increment: int = 0


def rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


THEME_RULES = [
    ThemeRule(
        "活动物/疫苗/血制品",
        rx(r"\b(LIVE\s+ANIMAL|ANIMAL|VACCINE|BLOOD|BIOLOGICAL)\b|活动物|动物产品|疫苗|血制品|生物制品"),
        True,
    ),
    ThemeRule(
        "易腐/冷冻/食品",
        rx(
            r"\b(FROZEN|CHILLED|REFRIGERATED|SEAFOOD|FISH|SHRIMP|PRAWN|MEAT|FRUIT|"
            r"VEGETABLE|GRAIN|SOYBEAN|PEANUT|NUTS?|BEANS?|FLOUR|FISH\s*MEAL|FOOD|FEED)\b|"
            r"冷冻|冷藏|海鲜|鱼|虾|肉|水果|蔬菜|谷物|粮|豆|花生|食品|饲料"
        ),
        True,
    ),
    ThemeRule(
        "危险品/化学品/电池",
        rx(
            r"\b(DG\s*CARGO|DANGEROUS\s*GOODS|UN\s*\d{4}|CLASS\s*[1-9]|BATTERY|BATTERIES|"
            r"LITHIUM|LI-?ION|LIFEPO4|CHEMICAL|SOLVENT|PAINT|INK|AEROSOL|ALCOHOL|"
            r"FLAMMABLE|EXPLOSIVE|FIREWORKS?|ACID|PESTICIDE|INSECTICIDE)\b|"
            r"危险品|易燃|易爆|烟花|爆竹|电池|锂电|化学|溶剂|油漆|杀虫剂"
        ),
        True,
        danger_increment=15,
    ),
    ThemeRule(
        "贵重品/艺术收藏",
        rx(
            r"\b(ARTWORK|WORKS\s+OF\s+ART|ANTIQUE|ANTIQUES|COLLECTIBLE|COLLECTION|"
            r"JEWEL(?:RY|LERY)?|GOLD|SILVER|DIAMOND|PEARL|GEM|SECURITIES|CASH)\b|"
            r"艺术品|收藏品|古物|珠宝|金银|钻石|有价证券|现金"
        ),
        True,
    ),
    ThemeRule(
        "精密设备/电子显示",
        rx(
            r"\b(SEMICONDUCTOR|CHIP|INTEGRATED\s*CIRCUIT|LCD|OLED|DISPLAY|TOUCH\s*PANEL|"
            r"PRECISION|INSTRUMENT|SENSOR|MEDICAL\s*DEVICE|OPTICAL|LAB\s+EQUIPMENT)\b|"
            r"芯片|集成块|液晶|显示器|精密|仪器|传感器"
        ),
        True,
        equipment_increment=10,
    ),
    ThemeRule(
        "机械设备",
        rx(r"\b(MACHINE|MACHINERY|EQUIPMENT|APPARATUS|DEVICE|PUMP|VALVE|MOTOR)\b|机器|机械|设备"),
        False,
        equipment_increment=10,
    ),
    ThemeRule(
        "车辆/航空器/船舶",
        rx(
            r"\b(VEHICLE|CAR|AUTOMOBILE|AUTO|TRUCK|MOTORCYCLE|SCOOTER|BICYCLE|AIRCRAFT|"
            r"AIRPLANE|SHIP|VESSEL|BOAT|YACHT|TRAILER|ROLL-?ON|ROLLING\s+STOCK)\b|"
            r"车辆|汽车|摩托车|航空器|飞机|船舶|运输设备|滚装"
        ),
        True,
    ),
    ThemeRule(
        "超大超重/港机",
        rx(r"\b(OVERSIZE|OVERWEIGHT|HEAVY\s*LIFT|GANTRY|CRANE|PORT\s+MACHINERY)\b|超大|超重|港机|龙门吊"),
        True,
    ),
    ThemeRule(
        "易碎品/玻璃陶瓷石材",
        rx(r"\b(GLASS|CERAMIC|PORCELAIN|TILE|STONE|MARBLE|GRANITE|SLATE|MIRROR)\b|玻璃|陶瓷|石材|大理石|花岗岩|易碎"),
        True,
    ),
    ThemeRule(
        "二手货物",
        rx(r"\b(USED|SECOND-?HAND|OLD|PRE-OWNED|WASTE|SCRAP)\b|二手|旧货|废料|废碎"),
        True,
    ),
]

HIGH_RISK_MAJOR_KEYWORDS = [
    "活动物",
    "天然或养殖珍珠",
    "贵金属",
    "艺术品",
    "车辆、航空器、船舶",
    "武器",
    "石料、石膏",
    "陶瓷",
    "玻璃",
]

MEDIUM_RISK_MAJOR_KEYWORDS = [
    "化学工业",
    "食品",
    "植物产品",
    "动、植物油",
    "光学",
    "精密仪器",
    "机器、机械",
]

MAJOR_TO_THEME = [
    ("活动物", "活动物/疫苗/血制品"),
    ("天然或养殖珍珠", "贵重品/艺术收藏"),
    ("贵金属", "贵重品/艺术收藏"),
    ("艺术品", "贵重品/艺术收藏"),
    ("车辆、航空器、船舶", "车辆/航空器/船舶"),
    ("武器", "危险品/化学品/电池"),
    ("石料、石膏", "易碎品/玻璃陶瓷石材"),
    ("陶瓷", "易碎品/玻璃陶瓷石材"),
    ("玻璃", "易碎品/玻璃陶瓷石材"),
    ("化学工业", "危险品/化学品/电池"),
    ("食品", "易腐/冷冻/食品"),
    ("植物产品", "易腐/冷冻/食品"),
    ("动、植物油", "易腐/冷冻/食品"),
    ("机器、机械", "机械设备"),
    ("光学", "精密设备/电子显示"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run underwriting-risk proxy analysis for cargo descriptions.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing the three Excel source files.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "risk_prediction")
    parser.add_argument("--sample-size", type=int, default=20, help="Rows sampled per risk level for manual review.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip built-in sanity checks.")
    return parser.parse_args()


def find_data_dir(cwd: Path, provided: Path | None) -> Path:
    if provided is not None:
        if not provided.exists():
            raise FileNotFoundError(f"Data directory not found: {provided}")
        return provided

    candidates = [cwd / "期末数据"]
    candidates.extend([p for p in cwd.iterdir() if p.is_dir()])
    for candidate in candidates:
        if candidate.exists() and len(list(candidate.glob("*.xlsx"))) >= 3:
            return candidate
    raise FileNotFoundError("Could not find a directory containing the three source .xlsx files.")


def identify_files(data_dir: Path) -> dict[str, Path]:
    files = list(data_dir.glob("*.xlsx"))
    if len(files) < 3:
        raise FileNotFoundError(f"Expected at least three .xlsx files in {data_dir}")

    cargo_path: Path | None = None
    shcode_path: Path | None = None
    excluded_path: Path | None = None

    for path in files:
        sample = pd.read_excel(path, nrows=5, dtype=str)
        cols = [str(c) for c in sample.columns]
        joined_cols = " ".join(cols).upper()
        if "HSCODE" in joined_cols and len(cols) >= 5:
            shcode_path = path
        elif "ITEMDESCRIPTION" in joined_cols or any("货物描述" in c for c in cols):
            cargo_path = path
        elif len(cols) == 1:
            excluded_path = path

    by_size = sorted(files, key=lambda p: p.stat().st_size)
    cargo_path = cargo_path or by_size[-1]
    excluded_path = excluded_path or by_size[0]
    if shcode_path is None:
        shcode_candidates = [p for p in files if "shcode" in p.name.lower() or "hscode" in p.name.lower()]
        if not shcode_candidates:
            raise FileNotFoundError("Could not identify the HSCODE mapping workbook.")
        shcode_path = shcode_candidates[0]

    return {"cargo": cargo_path, "shcode": shcode_path, "excluded": excluded_path}


def normalize_code(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    text = str(raw).strip().upper()
    if text.endswith(".0"):
        text = text[:-2]
    digits = re.sub(r"\D", "", text)
    if len(digits) < 4:
        return None
    return digits[:10]


def extract_hs_codes(text: object) -> list[str]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    source = str(text).upper()
    codes: list[str] = []
    for pattern in HS_PATTERNS:
        for match in pattern.finditer(source):
            raw = match.group(1)
            for part in re.split(r"[,;/\s]+", raw):
                code = normalize_code(part)
                if code and code not in codes:
                    codes.append(code)
    return codes


def clean_description(text: object) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    cleaned = str(text).upper()
    cleaned = cleaned.replace("\u3000", " ")
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    for pattern in HS_REMOVE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    for pattern in NOISE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    for phrase in NOISE_PHRASES:
        cleaned = re.sub(rf"\b{re.escape(phrase)}\b", " ", cleaned)
    cleaned = re.sub(r"[*_]+", " ", cleaned)
    cleaned = re.sub(r"[^\w\u4e00-\u9fff+\-/ ]+", " ", cleaned)
    cleaned = re.sub(r"\b(?:CODE|NHS|HS|HSC|HSCODE|HSN|NCM|STC|NOS?)\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -/")
    return cleaned


def majority_choice(values: Iterable[tuple[str, str]]) -> tuple[str, str]:
    rows = [(major, minor) for major, minor in values if major and major != "nan"]
    if not rows:
        return "unknown", ""
    major = Counter(row[0] for row in rows).most_common(1)[0][0]
    minor_values = [row[1] for row in rows if row[0] == major and row[1] and row[1] != "nan"]
    minor = Counter(minor_values).most_common(1)[0][0] if minor_values else ""
    return major, minor


def build_hscode_lookup(shcode_df: pd.DataFrame) -> dict[str, dict[str, tuple[str, str]]]:
    code_col = shcode_df.columns[3]
    major_col = shcode_df.columns[1]
    minor_col = shcode_df.columns[2]
    buckets: dict[str, defaultdict[str, list[tuple[str, str]]]] = {
        "exact": defaultdict(list),
        "prefix8": defaultdict(list),
        "prefix6": defaultdict(list),
        "prefix4": defaultdict(list),
        "prefix2": defaultdict(list),
    }

    for _, row in shcode_df.iterrows():
        code = normalize_code(row[code_col])
        if not code:
            continue
        major = str(row[major_col]).strip()
        minor = str(row[minor_col]).strip()
        buckets["exact"][code].append((major, minor))
        if len(code) >= 8:
            buckets["prefix8"][code[:8]].append((major, minor))
        if len(code) >= 6:
            buckets["prefix6"][code[:6]].append((major, minor))
        if len(code) >= 4:
            buckets["prefix4"][code[:4]].append((major, minor))
        if len(code) >= 2:
            buckets["prefix2"][code[:2]].append((major, minor))

    lookup: dict[str, dict[str, tuple[str, str]]] = {}
    for quality, bucket in buckets.items():
        lookup[quality] = {key: majority_choice(values) for key, values in bucket.items()}
    return lookup


def lookup_hscode(code: str | None, lookup: dict[str, dict[str, tuple[str, str]]]) -> tuple[str, str, str]:
    if not code:
        return "unknown", "", "none"
    if code in lookup["exact"]:
        major, minor = lookup["exact"][code]
        return major, minor, "exact"
    for prefix_len, quality in [(8, "prefix8"), (6, "prefix6"), (4, "prefix4"), (2, "prefix2")]:
        if len(code) >= prefix_len and code[:prefix_len] in lookup[quality]:
            major, minor = lookup[quality][code[:prefix_len]]
            return major, minor, quality
    return "unknown", "", "unmatched"


def add_major_theme(major_category: str, themes: set[str]) -> None:
    for keyword, theme in MAJOR_TO_THEME:
        if keyword in major_category:
            themes.add(theme)


def review_reasons(cleaned: str, hs_code: str | None, major_category: str, themes: set[str]) -> list[str]:
    condensed = re.sub(r"[^A-Z0-9\u4e00-\u9fff]+", "", cleaned)
    tokens = re.findall(r"[A-Z\u4e00-\u9fff][A-Z0-9+\-/\u4e00-\u9fff]{1,}", cleaned)
    reasons: list[str] = []
    if len(condensed) < 5:
        reasons.append("描述过短或清洗后信息不足")
    if len(tokens) <= 1 and not themes and not hs_code:
        reasons.append("只有编号/单词，无法判断货品属性")
    if major_category == "unknown" and not themes and (len(condensed) < 8 or len(tokens) <= 1):
        reasons.append("无HS映射且无风险关键词")
    if len(themes) >= 4:
        reasons.append("疑似多类货品混装，建议人工复核")
    return reasons


def score_record(raw_description: object, lookup: dict[str, dict[str, tuple[str, str]]]) -> dict[str, object]:
    raw_text = "" if pd.isna(raw_description) else str(raw_description)
    codes = extract_hs_codes(raw_text)
    hs_code = codes[0] if codes else None
    major, minor, match_quality = lookup_hscode(hs_code, lookup)
    cleaned = clean_description(raw_text)
    search_text = f"{raw_text.upper()} {cleaned}"

    themes: set[str] = set()
    strong_hits: list[str] = []
    danger_points = 0
    equipment_points = 0
    reasons = [f"基础分 {BASE_SCORE}"]

    for rule in THEME_RULES:
        if rule.pattern.search(search_text):
            themes.add(rule.theme)
            if rule.strong_exclusion:
                strong_hits.append(rule.theme)
            danger_points = max(danger_points, rule.danger_increment)
            equipment_points = max(equipment_points, rule.equipment_increment)

    add_major_theme(major, themes)

    score = BASE_SCORE
    if strong_hits:
        score += 50
        reasons.append("命中除外标的/强复核关键词: " + "、".join(sorted(set(strong_hits))))

    if major != "unknown" and any(keyword in major for keyword in HIGH_RISK_MAJOR_KEYWORDS):
        score += 25
        reasons.append("海关大类属于高风险承保类别")
    elif major != "unknown" and any(keyword in major for keyword in MEDIUM_RISK_MAJOR_KEYWORDS):
        score += 10
        reasons.append("海关大类属于中等风险关注类别")

    if danger_points:
        score += danger_points
        reasons.append(f"危险品/化学品/电池附加分 +{danger_points}")
    if equipment_points:
        score += equipment_points
        reasons.append(f"精密或机械设备附加分 +{equipment_points}")
    if len(themes) >= 3:
        score += 10
        reasons.append("多风险主题混合附加分 +10")

    score = min(score, 100)
    review = review_reasons(cleaned, hs_code, major, themes)

    if review:
        level = "Review"
    elif score >= 70:
        level = "High"
    elif score >= 40:
        level = "Medium"
    else:
        level = "Low"

    return {
        "description_raw": raw_text,
        "description_clean": cleaned,
        "hs_code_extracted": hs_code or "",
        "hs_codes_all": ";".join(codes),
        "hs_match_quality": match_quality,
        "major_category": major,
        "minor_category": minor,
        "risk_theme": "、".join(sorted(themes)) if themes else "一般货物/未命中风险主题",
        "risk_score": score,
        "risk_level": level,
        "risk_reasons": "；".join(reasons),
        "review_reason": "；".join(review),
    }


def classify_dataframe(cargo_df: pd.DataFrame, lookup: dict[str, dict[str, tuple[str, str]]]) -> pd.DataFrame:
    source_col = cargo_df.columns[0]
    rows = []
    for idx, value in enumerate(cargo_df[source_col], start=1):
        row = score_record(value, lookup)
        row["row_id"] = idx
        rows.append(row)
    columns = [
        "row_id",
        "description_raw",
        "description_clean",
        "hs_code_extracted",
        "hs_codes_all",
        "hs_match_quality",
        "major_category",
        "minor_category",
        "risk_theme",
        "risk_score",
        "risk_level",
        "risk_reasons",
        "review_reason",
    ]
    return pd.DataFrame(rows, columns=columns)


def split_themes(value: str) -> list[str]:
    if not value or value == "一般货物/未命中风险主题":
        return []
    return [part for part in value.split("、") if part]


def build_summaries(results: pd.DataFrame) -> dict[str, pd.DataFrame]:
    level_counts = (
        results["risk_level"]
        .value_counts()
        .reindex(LEVEL_ORDER, fill_value=0)
        .rename_axis("risk_level")
        .reset_index(name="count")
    )
    level_counts["share"] = level_counts["count"] / len(results)

    theme_counter: Counter[str] = Counter()
    for value in results["risk_theme"]:
        themes = split_themes(value)
        if not themes:
            theme_counter["一般货物/未命中风险主题"] += 1
        else:
            theme_counter.update(themes)
    theme_counts = pd.DataFrame(theme_counter.most_common(), columns=["risk_theme", "count"])
    theme_counts["share"] = theme_counts["count"] / len(results)

    grouped = results.groupby("major_category", dropna=False)
    major_rows = []
    for major, group in grouped:
        total = len(group)
        counts = group["risk_level"].value_counts()
        major_rows.append(
            {
                "major_category": major,
                "total": total,
                "high": int(counts.get("High", 0)),
                "medium": int(counts.get("Medium", 0)),
                "low": int(counts.get("Low", 0)),
                "review": int(counts.get("Review", 0)),
                "high_rate": counts.get("High", 0) / total,
                "review_rate": counts.get("Review", 0) / total,
            }
        )
    major_summary = pd.DataFrame(major_rows).sort_values(["high_rate", "total"], ascending=[False, False])

    return {
        "risk_level_distribution": level_counts,
        "risk_theme_distribution": theme_counts,
        "major_category_risk_summary": major_summary,
    }


def sample_for_review(results: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    samples = []
    for level in LEVEL_ORDER:
        subset = results[results["risk_level"] == level]
        if subset.empty:
            continue
        samples.append(subset.sample(n=min(sample_size, len(subset)), random_state=2026))
    return pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_bar_svg(
    data: list[tuple[str, float]],
    path: Path,
    title: str,
    value_format: Callable[[float], str] = lambda x: f"{int(x):,}",
    color: str = "#2563eb",
    width: int = 980,
) -> None:
    row_h = 34
    left = 250
    right = 120
    top = 70
    height = top + row_h * len(data) + 45
    max_value = max([v for _, v in data] or [1])
    max_value = max(max_value, 1)
    chart_w = width - left - right
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="Arial, Microsoft YaHei, sans-serif" font-size="22" font-weight="700" fill="#111827">{html.escape(title)}</text>',
    ]
    for idx, (label, value) in enumerate(data):
        y = top + idx * row_h
        bar_w = 0 if max_value == 0 else value / max_value * chart_w
        lines.append(
            f'<text x="24" y="{y + 21}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#374151">{html.escape(str(label)[:38])}</text>'
        )
        lines.append(f'<rect x="{left}" y="{y + 6}" width="{bar_w:.1f}" height="20" rx="3" fill="{color}"/>')
        lines.append(
            f'<text x="{left + bar_w + 8}" y="{y + 21}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13" fill="#111827">{html.escape(value_format(value))}</text>'
        )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_charts(summaries: dict[str, pd.DataFrame], output_dir: Path) -> None:
    levels = summaries["risk_level_distribution"]
    level_data = [(row["risk_level"], float(row["count"])) for _, row in levels.iterrows()]
    write_bar_svg(level_data, output_dir / "risk_level_distribution.svg", "风险等级分布", color="#dc2626")

    themes = summaries["risk_theme_distribution"].head(12)
    theme_data = [(row["risk_theme"], float(row["count"])) for _, row in themes.iterrows()]
    write_bar_svg(theme_data, output_dir / "top_risk_themes.svg", "Top 风险主题", color="#0f766e")

    major = summaries["major_category_risk_summary"]
    major = major[(major["major_category"] != "unknown") & (major["total"] >= 20)].head(12)
    major_data = [(row["major_category"], float(row["high_rate"])) for _, row in major.iterrows()]
    write_bar_svg(
        major_data,
        output_dir / "major_category_high_risk_rate.svg",
        "海关大类高风险占比（样本数 >= 20）",
        value_format=pct,
        color="#7c3aed",
    )


def write_report_notes(
    output_dir: Path,
    results: pd.DataFrame,
    summaries: dict[str, pd.DataFrame],
    source_files: dict[str, Path],
    tests: list[dict[str, object]],
) -> None:
    levels = summaries["risk_level_distribution"].copy()
    level_map = {row["risk_level"]: (int(row["count"]), pct(float(row["share"]))) for _, row in levels.iterrows()}
    hs_extracted = int((results["hs_code_extracted"] != "").sum())
    hs_mapped = int((results["major_category"] != "unknown").sum())
    review_count, review_share = level_map.get("Review", (0, "0.0%"))
    high_count, high_share = level_map.get("High", (0, "0.0%"))

    top_themes = summaries["risk_theme_distribution"].head(8)
    theme_lines = "\n".join(
        f"- {row['risk_theme']}: {int(row['count']):,} 条，占 {pct(float(row['share']))}"
        for _, row in top_themes.iterrows()
    )

    top_major = summaries["major_category_risk_summary"]
    top_major = top_major[(top_major["major_category"] != "unknown") & (top_major["total"] >= 20)].head(6)
    major_lines = "\n".join(
        f"- {row['major_category']}: 高风险占比 {pct(float(row['high_rate']))}，样本 {int(row['total']):,} 条"
        for _, row in top_major.iterrows()
    )

    failed_tests = [t for t in tests if not t["passed"]]
    test_text = "全部通过" if not failed_tests else f"{len(failed_tests)} 项未通过，请查看 analysis_summary.json"

    text = f"""# （三）风险预测初探：承保风险代理分析

## 可直接写进报告的核心表述

本模块将货品分类信息转化为承保风险代理特征，用于辅助判断“是否应快速承保、加价/补充材料、或进入人工复核”。由于数据集中没有真实出险、赔付金额或损失率标签，本文不把结果解释为真实赔付概率，而是解释为面向核保流程的风险筛查信号。

## 方法摘要

1. 从货品描述中提取 `HS CODE / HSCODE / HSN / NCM` 等编码，并与海关 HSCODE 表匹配到大类。
2. 基于保险除外标的表，将活动物/冷冻易腐、贵重品、危险品、电池、精密设备、车辆船舶航空器、超大超重、易碎品、二手货等定义为高风险或强复核主题。
3. 构造 0-100 的承保风险分数：基础分 20；命中除外标的或强复核关键词加 50；海关高风险大类加 25；危险品/电池加 15；精密或机械设备加 10。
4. 对描述过短、无法分类、或疑似多类货品混装的记录输出 `Review`，优先交给人工复核。

## 本次运行结果

- 总记录数：{len(results):,}
- 成功提取 HS 类编码：{hs_extracted:,} 条，占 {pct(hs_extracted / len(results))}
- 成功映射到海关大类：{hs_mapped:,} 条，占 {pct(hs_mapped / len(results))}
- 高风险 `High`：{high_count:,} 条，占 {high_share}
- 人工复核 `Review`：{review_count:,} 条，占 {review_share}
- 内置规则 sanity check：{test_text}

风险等级分布：

- High: {level_map.get('High', (0, '0.0%'))[0]:,} 条，占 {level_map.get('High', (0, '0.0%'))[1]}
- Medium: {level_map.get('Medium', (0, '0.0%'))[0]:,} 条，占 {level_map.get('Medium', (0, '0.0%'))[1]}
- Low: {level_map.get('Low', (0, '0.0%'))[0]:,} 条，占 {level_map.get('Low', (0, '0.0%'))[1]}
- Review: {level_map.get('Review', (0, '0.0%'))[0]:,} 条，占 {level_map.get('Review', (0, '0.0%'))[1]}

Top 风险主题：

{theme_lines}

高风险占比较高的海关大类：

{major_lines if major_lines else "- 当前可映射样本不足以稳定排序。"}

## PPT 讲稿建议

第 1 页：说明风险口径。强调这里预测的是“承保筛查风险”，不是赔付概率，因为缺少真实赔付标签。

第 2 页：展示流程图：货品描述清洗 -> HS CODE 提取 -> 海关大类映射 -> 除外标的/关键词规则 -> 风险分数和人工复核标签。

第 3 页：展示三张图：`risk_level_distribution.svg`、`top_risk_themes.svg`、`major_category_high_risk_rate.svg`。讲清楚哪些类别更容易触发强复核。

第 4 页：业务含义。High 进入拒保或强制人工核保；Medium 要求补充包装、温控、价值或危险品证明；Low 可进入快速报价；Review 代表模型不确定，必须人工看。

## 局限性与答辩提醒

- 结果不能解释成真实赔付率或损失率，只能解释成承保流程中的风险代理标签。
- 关键词和规则会误判，尤其是混合货物、缩写、跨语言描述、以及只写型号/编号的记录。
- 缺少货值、包装、航线、温控、历史赔案等重要变量，因此不适合直接替代核保员。
- 报告正文建议只放聚合统计和改写后的典型案例，不要粘贴大段原始货品描述。

## 源文件

- 货品描述：{source_files['cargo'].name}
- 海关 HSCODE 表：{source_files['shcode'].name}
- 保险除外标的表：{source_files['excluded'].name}
"""
    (output_dir / "report_ppt_notes.md").write_text(text, encoding="utf-8")


def run_sanity_tests(lookup: dict[str, dict[str, tuple[str, str]]]) -> list[dict[str, object]]:
    cases: list[tuple[str, Callable[[dict[str, object]], bool], str]] = [
        (
            "FROZEN SEAFOOD",
            lambda row: row["risk_level"] == "High" and "易腐/冷冻/食品" in str(row["risk_theme"]),
            "冷冻海鲜应为高风险或强复核",
        ),
        (
            "LITHIUM ION BATTERY",
            lambda row: row["risk_level"] == "High" and "危险品/化学品/电池" in str(row["risk_theme"]),
            "锂电池应为高风险或强复核",
        ),
        (
            "SPORT WEAR HS 6211332000",
            lambda row: row["risk_level"] == "Low" and "纺织" in str(row["major_category"]),
            "服装 HS 编码应映射纺织类且通常低风险",
        ),
        (
            "TOUCH PANEL WITH GLASS AND DISPLAY",
            lambda row: row["risk_level"] == "High"
            and "精密设备/电子显示" in str(row["risk_theme"])
            and "易碎品/玻璃陶瓷石材" in str(row["risk_theme"]),
            "触摸屏玻璃应提示精密和易碎风险",
        ),
        (
            "PLASTIC FLOWER",
            lambda row: row["risk_level"] == "Low",
            "塑料花通常应为低风险",
        ),
        (
            "AS PER BL",
            lambda row: row["risk_level"] == "Review",
            "信息不足描述应进入人工复核",
        ),
    ]

    results: list[dict[str, object]] = []
    for description, check, expectation in cases:
        row = score_record(description, lookup)
        passed = bool(check(row))
        results.append(
            {
                "description": description,
                "passed": passed,
                "expectation": expectation,
                "risk_level": row["risk_level"],
                "major_category": row["major_category"],
                "risk_theme": row["risk_theme"],
                "risk_score": row["risk_score"],
            }
        )
    return results


def main() -> None:
    args = parse_args()
    cwd = Path.cwd()
    data_dir = find_data_dir(cwd, args.data_dir)
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = cwd / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    source_files = identify_files(data_dir)
    cargo_df = pd.read_excel(source_files["cargo"], dtype=str)
    shcode_df = pd.read_excel(source_files["shcode"], dtype=str)
    excluded_df = pd.read_excel(source_files["excluded"], dtype=str)

    lookup = build_hscode_lookup(shcode_df)
    tests = [] if args.skip_tests else run_sanity_tests(lookup)

    results = classify_dataframe(cargo_df, lookup)
    summaries = build_summaries(results)
    review_sample = sample_for_review(results, args.sample_size)

    write_csv(results, output_dir / "risk_predictions.csv")
    write_csv(review_sample, output_dir / "manual_review_samples.csv")
    for name, summary_df in summaries.items():
        write_csv(summary_df, output_dir / f"{name}.csv")

    generate_charts(summaries, output_dir)

    summary_json = {
        "source_files": {key: str(path) for key, path in source_files.items()},
        "excluded_item_count": int(excluded_df.shape[0]),
        "rows": int(len(results)),
        "hs_extracted": int((results["hs_code_extracted"] != "").sum()),
        "hs_mapped": int((results["major_category"] != "unknown").sum()),
        "risk_level_distribution": summaries["risk_level_distribution"].to_dict(orient="records"),
        "risk_theme_distribution_top20": summaries["risk_theme_distribution"].head(20).to_dict(orient="records"),
        "major_category_high_risk_top20": summaries["major_category_risk_summary"].head(20).to_dict(orient="records"),
        "sanity_tests": tests,
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report_notes(output_dir, results, summaries, source_files, tests)

    failed = [test for test in tests if not test["passed"]]
    if failed:
        raise SystemExit(f"Sanity tests failed: {failed}")

    level_summary = summaries["risk_level_distribution"]
    print("Risk prediction analysis completed.")
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(level_summary.to_string(index=False))


if __name__ == "__main__":
    main()
