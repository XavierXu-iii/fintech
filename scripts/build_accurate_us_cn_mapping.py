import argparse
import csv
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


USITC_EXPORT_URL = (
    "https://hts.usitc.gov/reststop/exportList?"
    "format=JSON&from=0101&to=9999&styles=false"
)

CROSS_BASE_URL = (
    "https://huggingface.co/datasets/flexifyai/"
    "cross_rulings_hts_dataset_for_tariffs/resolve/main"
)

DEFAULT_CHINA_TARIFF_URL = (
    "https://download.s21i.co99.net/27678125/0/0/"
    "ABUIABA-GAAgt9DjygYovPvKoQM.xlsx?"
    "f=2026%E6%9C%80%E6%96%B0%E7%A8%8E%E5%88%99_20260101"
    "%EF%BC%88%E6%9C%97%E6%96%B0%E4%B8%80%E8%AF%BA%EF%BC%89.xlsx"
    "&v=1767434295"
)


HTS_CODE_RE = re.compile(r"\b\d{4}\.\d{2}\.\d{4}\b|\b\d{10}\b|\b\d{4}\.\d{2}\b")


EN_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "made",
    "of",
    "on",
    "or",
    "the",
    "to",
    "us",
    "used",
    "what",
    "with",
}


# Domain dictionary used only for candidate ranking inside a fixed HS6 candidate set.
# The HS6 boundary does the hard classification; these terms mainly resolve national
# 10-digit splits such as other vs. named goods, material, gender, or use.
CN_KEYWORDS = {
    "其他": ["other", "nesoi", "elsewhere", "unspecified"],
    "未列名": ["other", "nesoi", "unspecified"],
    "濒危": ["endangered", "cites"],
    "野生": ["wild"],
    "改良种": ["purebred", "breeding"],
    "非改良": ["other", "not", "purebred"],
    "种用": ["breeding"],
    "雄": ["male", "males"],
    "雌": ["female", "females"],
    "男": ["men", "male", "boys"],
    "女": ["women", "female", "girls"],
    "婴儿": ["infant", "baby", "babies"],
    "儿童": ["children", "child", "kids"],
    "女童": ["girls", "child", "children"],
    "男童": ["boys", "child", "children"],
    "棉": ["cotton"],
    "羊毛": ["wool"],
    "毛": ["wool", "hair"],
    "丝": ["silk"],
    "麻": ["flax", "linen", "hemp"],
    "化纤": ["synthetic", "manmade", "man-made", "fiber", "fibre"],
    "聚酯": ["polyester"],
    "尼龙": ["nylon"],
    "塑料": ["plastic", "plastics"],
    "橡胶": ["rubber"],
    "聚氯乙烯": ["polyvinyl", "pvc", "vinyl", "chloride"],
    "聚乙烯": ["polyethylene", "ethylene"],
    "聚丙烯": ["polypropylene", "propylene"],
    "树脂": ["resin"],
    "钢": ["steel", "iron"],
    "铁": ["iron"],
    "不锈钢": ["stainless", "steel"],
    "铜": ["copper"],
    "铝": ["aluminum", "aluminium"],
    "锌": ["zinc"],
    "镍": ["nickel"],
    "木": ["wood", "wooden"],
    "纸": ["paper"],
    "玻璃": ["glass"],
    "陶瓷": ["ceramic", "porcelain"],
    "机器": ["machine", "machinery"],
    "机械": ["machine", "machinery", "mechanical"],
    "设备": ["equipment", "apparatus"],
    "仪器": ["instrument", "instruments"],
    "零件": ["part", "parts"],
    "附件": ["accessory", "accessories"],
    "配件": ["accessory", "accessories", "parts"],
    "模具": ["mold", "mould", "molds", "moulds"],
    "注塑": ["injection", "molding", "moulding"],
    "注模": ["injection", "mold", "mould"],
    "压模": ["compression", "mold", "mould"],
    "电脑": ["computer"],
    "平板电脑": ["tablet", "computer"],
    "便携式": ["portable"],
    "自动数据处理": ["automatic", "data", "processing", "computer"],
    "电机": ["motor"],
    "发动机": ["engine"],
    "泵": ["pump"],
    "阀": ["valve"],
    "管": ["tube", "pipe"],
    "管子": ["tube", "pipe"],
    "螺钉": ["screw", "screws"],
    "螺栓": ["bolt", "bolts"],
    "螺母": ["nut", "nuts"],
    "垫圈": ["washer", "washers"],
    "紧固件": ["fastener", "fasteners"],
    "刀": ["knife", "knives", "cutter", "cutting"],
    "剪": ["shear", "scissor", "cutter"],
    "赖氨酸": ["lysine"],
    "盐": ["salt", "salts"],
    "酯": ["ester", "esters"],
    "酸": ["acid"],
    "药": ["drug", "medicine", "pharmaceutical"],
    "汽车": ["automotive", "vehicle", "car"],
    "车辆": ["vehicle", "vehicles"],
    "航空": ["aviation", "aircraft", "aerospace"],
    "船": ["ship", "boat", "vessel"],
    "冷冻": ["frozen"],
    "鲜": ["fresh"],
    "干": ["dried", "dry"],
    "粉": ["powder"],
    "片": ["sheet", "sheets", "piece"],
    "卷": ["roll", "rolls"],
    "袋": ["bag", "bags"],
    "箱": ["box", "boxes", "case", "carton"],
    "成套": ["set", "sets", "kit", "kits"],
}


def download_if_missing(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Referer": "https://www.szevl.com/nd.jsp?fromColId=2&id=217",
        },
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        path.write_bytes(resp.read())


def normalize_digits(value):
    return re.sub(r"\D", "", str(value or ""))


def tokenize_en(text):
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    out = []
    for token in tokens:
        if token.isdigit():
            continue
        if token in EN_STOPWORDS:
            continue
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 3 and token.endswith("es"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        out.append(token)
    return out


def extract_cross_codes(assistant_text):
    header = assistant_text.split("Reasoning ->", 1)[0]
    codes = []
    for code in HTS_CODE_RE.findall(header):
        digits = normalize_digits(code)
        if len(digits) == 6:
            digits += "0000"
        if len(digits) >= 6 and digits not in codes:
            codes.append(digits)
    return codes


def load_china_tariff(path):
    xl = pd.ExcelFile(path)
    sheet_name = None
    for candidate in xl.sheet_names:
        if "商品编码" in candidate and "作废" not in candidate and "新增" not in candidate:
            sheet_name = candidate
            break
    if sheet_name is None:
        sheet_name = xl.sheet_names[0]

    # The downloaded 2026 table has a one-row attribution banner, then headers.
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None, dtype=str)
    header_row = None
    for idx in range(min(8, len(raw))):
        row_values = [str(x).strip() for x in raw.iloc[idx].tolist()]
        if "商品编码" in row_values and "商品名称" in row_values:
            header_row = idx
            break
    if header_row is None:
        raise ValueError(f"Cannot locate 商品编码 header in {path}")

    df = pd.read_excel(path, sheet_name=sheet_name, header=header_row, dtype=str)
    code_col = "商品编码"
    name_col = "商品名称"
    spec_col = "规格型号" if "规格型号" in df.columns else None
    unit1_col = "法定第一单位" if "法定第一单位" in df.columns else None
    unit2_col = "法定第二单位" if "法定第二单位" in df.columns else None
    control_col = "海关监管条件" if "海关监管条件" in df.columns else None
    ciq_col = "检验检疫类别" if "检验检疫类别" in df.columns else None

    rows = []
    for _, row in df.iterrows():
        digits = normalize_digits(row.get(code_col, ""))
        if len(digits) < 8:
            continue
        if len(digits) == 8:
            cn_code = digits + "00"
        else:
            cn_code = digits[:10]
        item = {
            "cn_code": cn_code,
            "cn_base8": cn_code[:8],
            "cn_hs6": cn_code[:6],
            "cn_chapter": cn_code[:2],
            "cn_name": clean_cell(row.get(name_col, "")),
            "cn_spec": clean_cell(row.get(spec_col, "")) if spec_col else "",
            "cn_unit1": clean_cell(row.get(unit1_col, "")) if unit1_col else "",
            "cn_unit2": clean_cell(row.get(unit2_col, "")) if unit2_col else "",
            "cn_control": clean_cell(row.get(control_col, "")) if control_col else "",
            "cn_ciq": clean_cell(row.get(ciq_col, "")) if ciq_col else "",
        }
        rows.append(item)

    indexes = {
        "code10": defaultdict(list),
        "base8": defaultdict(list),
        "hs6": defaultdict(list),
        "chapter": defaultdict(list),
    }
    for item in rows:
        indexes["code10"][item["cn_code"]].append(item)
        indexes["base8"][item["cn_base8"]].append(item)
        indexes["hs6"][item["cn_hs6"]].append(item)
        indexes["chapter"][item["cn_chapter"]].append(item)

    return rows, indexes


def clean_cell(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def load_usitc_rows(path):
    download_if_missing(USITC_EXPORT_URL, path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    contexts = {}
    stack = []
    last_code_at_level = {}
    for row in rows:
        desc = clean_cell(row.get("description", ""))
        indent_text = clean_cell(row.get("indent", "0"))
        try:
            indent = int(float(indent_text))
        except ValueError:
            indent = 0

        stack = [x for x in stack if x[0] < indent]
        if desc:
            stack.append((indent, desc))

        htsno = clean_cell(row.get("htsno", ""))
        digits = normalize_digits(htsno)
        if not digits:
            continue
        path_text = " / ".join(x[1] for x in stack if x[1])
        contexts[digits] = {
            "us_htsno": htsno,
            "us_digits": digits,
            "us_description": desc,
            "us_context": path_text,
            "us_units": ";".join(row.get("units") or []),
            "us_general_rate": clean_cell(row.get("general", "")),
            "us_special_rate": clean_cell(row.get("special", "")),
            "us_other_rate": clean_cell(row.get("other", "")),
        }
        last_code_at_level[len(digits)] = digits
    return rows, contexts


def candidate_match(us_digits, cn_indexes):
    if len(us_digits) >= 10 and cn_indexes["code10"].get(us_digits[:10]):
        return "exact10", cn_indexes["code10"][us_digits[:10]]
    if len(us_digits) >= 8 and cn_indexes["base8"].get(us_digits[:8]):
        return "base8", cn_indexes["base8"][us_digits[:8]]
    if len(us_digits) >= 6 and cn_indexes["hs6"].get(us_digits[:6]):
        return "hs6", cn_indexes["hs6"][us_digits[:6]]
    if len(us_digits) >= 2 and cn_indexes["chapter"].get(us_digits[:2]):
        return "chapter", cn_indexes["chapter"][us_digits[:2]]
    return "none", []


def cn_keyword_tokens(cn_text):
    tokens = []
    for phrase, mapped in CN_KEYWORDS.items():
        if phrase in cn_text:
            tokens.extend(mapped)
    tokens.extend(tokenize_en(cn_text))
    return tokens


def rank_candidates(us_digits, us_text, us_context, match_level, candidates):
    if not candidates:
        return []

    primary_token_set = set(tokenize_en(us_text))
    us_tokens = Counter(tokenize_en(us_text + " " + us_context))
    us_token_set = set(us_tokens)
    has_other = bool(us_token_set & {"other", "nesoi", "unspecified", "elsewhere"})

    ranked = []
    for cand in candidates:
        cn_text = " ".join([cand["cn_name"], cand.get("cn_spec", "")])
        cn_tokens = Counter(cn_keyword_tokens(cn_text))
        cn_token_set = set(cn_tokens)
        overlap = us_token_set & cn_token_set
        overlap_score = sum(min(us_tokens[t], cn_tokens[t]) for t in overlap)

        score = 0.0
        reasons = []
        if match_level == "exact10":
            score += 100.0
            reasons.append("exact10")
        elif match_level == "base8":
            score += 70.0
            reasons.append("base8")
        elif match_level == "hs6":
            score += 45.0
            reasons.append("hs6")
        elif match_level == "chapter":
            score += 10.0
            reasons.append("chapter")

        score += 4.0 * overlap_score
        if overlap:
            reasons.append("kw=" + ",".join(sorted(overlap)[:8]))

        cn_has_other = "其他" in cand["cn_name"] or "未列名" in cand["cn_name"]
        if has_other and cn_has_other:
            score += 3.0
            reasons.append("other_match")
        elif not has_other and cn_has_other and len(candidates) > 1:
            score -= 2.5
            reasons.append("other_penalty")

        if "parts" in us_token_set and any(x in cand["cn_name"] for x in ["零件", "配件", "附件"]):
            score += 4.0
            reasons.append("parts_match")
        if "accessory" in us_token_set and any(x in cand["cn_name"] for x in ["附件", "配件"]):
            score += 3.0
            reasons.append("accessory_match")
        if "set" in us_token_set and "成套" in cand["cn_name"]:
            score += 2.0
            reasons.append("set_match")

        if "tablet" in us_token_set and "平板电脑" in cand["cn_name"]:
            score += 18.0
            reasons.append("tablet_exact")
        elif "tablet" in us_token_set and cand["cn_hs6"] == "847130":
            score -= 3.0
            reasons.append("tablet_penalty")

        if "paste" in us_token_set and "糊树脂" in cand["cn_name"]:
            score += 12.0
            reasons.append("paste_resin_match")
        elif "糊树脂" in cand["cn_name"] and "paste" not in us_token_set:
            score -= 5.0
            reasons.append("paste_resin_penalty")

        if us_token_set & {"hcl", "hydrochloride", "monohydrochloride"}:
            if "盐" in cand["cn_name"]:
                score += 8.0
                reasons.append("hydrochloride_salt_match")
        elif (
            "盐" in cand["cn_name"] or "酯" in cand["cn_name"]
        ) and not (primary_token_set & {"salt", "salts", "ester", "esters"}):
            score -= 9.0
            reasons.append("salt_ester_primary_penalty")
        if (
            "lysine" in primary_token_set
            and not (primary_token_set & {"hcl", "hydrochloride", "monohydrochloride", "salt", "salts", "ester", "esters"})
            and cand["cn_name"] == "赖氨酸"
        ):
            score += 5.0
            reasons.append("plain_lysine_match")

        if "摄像机" in cand["cn_name"] and not (
            us_token_set & {"camera", "camcorder", "video"}
        ):
            score -= 8.0
            reasons.append("camera_use_penalty")
        if "玩具" in cand["cn_name"] and "toy" not in us_token_set:
            score -= 8.0
            reasons.append("toy_use_penalty")
        if "机座尺寸" in cand["cn_name"] and not (
            us_token_set & {"frame", "base", "mm", "millimeter", "millimetre"}
        ):
            score -= 4.0
            reasons.append("frame_size_unknown_penalty")

        # Prefer the more specific national line when it does not conflict with the text.
        if len(candidates) > 1 and not cn_has_other:
            score += 0.5
        if len(candidates) > 1 and cand["cn_code"].endswith("90") and not has_other:
            score -= 0.3

        ranked.append(
            {
                **cand,
                "rank_score": round(score, 4),
                "rank_reason": ";".join(reasons),
                "matched_keywords": ",".join(sorted(overlap)),
            }
        )

    ranked.sort(key=lambda x: (-x["rank_score"], x["cn_code"]))
    return ranked


def confidence_and_review(match_level, ranked, record_big_class_count=1, record_code_count=1):
    if not ranked:
        return 0.0, True, "no_candidate"
    if match_level == "exact10" and len(ranked) == 1:
        return 0.99, False, "exact10_single"
    if match_level == "base8" and len(ranked) == 1:
        return 0.95, False, "base8_single"
    if match_level == "hs6" and len(ranked) == 1:
        return 0.9, False, "hs6_single"
    if match_level == "chapter":
        return 0.35, True, "chapter_only"

    top = ranked[0]["rank_score"]
    second = ranked[1]["rank_score"] if len(ranked) > 1 else top - 10
    gap = top - second
    if match_level == "base8":
        confidence = min(0.94, 0.72 + 0.04 * gap)
    else:
        confidence = min(0.88, 0.55 + 0.04 * gap)

    reasons = []
    if gap < 3.0:
        reasons.append("small_gap")
    if len(ranked) > 8:
        reasons.append("many_candidates")
    if record_big_class_count > 1:
        reasons.append("multi_big_class_record")
    if record_code_count > 1:
        reasons.append("multi_code_record")
    need_review = bool(reasons) or confidence < 0.75
    return round(confidence, 4), need_review, ",".join(reasons) if reasons else "ranked"


def serialize_topk(ranked, k=5):
    return json.dumps(
        [
            {
                "cn_code": r["cn_code"],
                "cn_name": r["cn_name"],
                "score": r["rank_score"],
                "reason": r["rank_reason"],
            }
            for r in ranked[:k]
        ],
        ensure_ascii=False,
    )


def load_cross_records(cache_dir):
    records = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "validation", "test"]:
        path = cache_dir / f"{split}.jsonl"
        if not path.exists():
            download_if_missing(f"{CROSS_BASE_URL}/{split}.jsonl", path)
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                rec = json.loads(line)
                user_text = rec["messages"][0]["content"]
                assistant_text = rec["messages"][1]["content"]
                codes = extract_cross_codes(assistant_text)
                records.append(
                    {
                        "record_id": f"{split}:{line_no}",
                        "split": split,
                        "us_product_text": user_text,
                        "assistant_header": assistant_text.split("Reasoning ->", 1)[0].strip(),
                        "us_codes": codes,
                    }
                )
    return records


def build_usitc_mapping(us_contexts, cn_indexes, output_path):
    rows = []
    for digits, ctx in sorted(us_contexts.items()):
        if len(digits) != 10:
            continue
        match_level, candidates = candidate_match(digits, cn_indexes)
        ranked = rank_candidates(digits, ctx["us_description"], ctx["us_context"], match_level, candidates)
        confidence, need_review, review_reason = confidence_and_review(match_level, ranked)
        top = ranked[0] if ranked else {}
        rows.append(
            {
                "us_htsno": ctx["us_htsno"],
                "us_digits": digits,
                "us_description": ctx["us_description"],
                "us_context": ctx["us_context"],
                "match_level": match_level,
                "cn_candidate_count": len(candidates),
                "top1_cn_code": top.get("cn_code", ""),
                "top1_cn_name": top.get("cn_name", ""),
                "top1_score": top.get("rank_score", ""),
                "confidence": confidence,
                "need_human_review": need_review,
                "review_reason": review_reason,
                "top5_candidates": serialize_topk(ranked, k=5),
            }
        )
    write_csv(output_path, rows)
    return rows


def build_cross_mapping(cross_records, us_contexts, cn_indexes, output_csv, output_jsonl):
    code_rows = []
    record_rows = []
    for record in cross_records:
        per_code = []
        current_code_rows = []
        provisional_big = []
        for us_digits in record["us_codes"]:
            ctx = us_contexts.get(us_digits) or us_contexts.get(us_digits[:8]) or {}
            us_context = " ".join(
                [
                    ctx.get("us_description", ""),
                    ctx.get("us_context", ""),
                    record["assistant_header"],
                ]
            )
            match_level, candidates = candidate_match(us_digits, cn_indexes)
            ranked = rank_candidates(
                us_digits,
                record["us_product_text"],
                us_context,
                match_level,
                candidates,
            )
            if ranked:
                provisional_big.append(ranked[0]["cn_chapter"])
            per_code.append((us_digits, match_level, candidates, ranked))

        record_big_count = len(set(provisional_big))
        for us_digits, match_level, candidates, ranked in per_code:
            confidence, need_review, review_reason = confidence_and_review(
                match_level,
                ranked,
                record_big_class_count=max(1, record_big_count),
                record_code_count=max(1, len(record["us_codes"])),
            )
            top = ranked[0] if ranked else {}
            code_row = {
                "record_id": record["record_id"],
                "split": record["split"],
                "us_code": us_digits,
                "us_hs6": us_digits[:6],
                "us_product_text": record["us_product_text"],
                "match_level": match_level,
                "cn_candidate_count": len(candidates),
                "top1_cn_code": top.get("cn_code", ""),
                "top1_cn_name": top.get("cn_name", ""),
                "top1_score": top.get("rank_score", ""),
                "confidence": confidence,
                "need_human_review": need_review,
                "review_reason": review_reason,
                "top5_candidates": serialize_topk(ranked, k=5),
            }
            code_rows.append(code_row)
            current_code_rows.append(code_row)

        cn_top1_chapters = sorted(
            {
                row["top1_cn_code"][:2]
                for row in current_code_rows
                if row.get("top1_cn_code")
            }
        )
        if not record["us_codes"]:
            composite_type = "no_us_code"
            training_use = "drop_or_manual_review"
        elif len(record["us_codes"]) == 1:
            composite_type = "single_code"
            training_use = "single_label_ok" if len(cn_top1_chapters) == 1 else "manual_review"
        elif len(cn_top1_chapters) <= 1:
            composite_type = "multi_us_codes_single_cn_chapter"
            training_use = "big_class_single_label_ok_detail_multilabel"
        else:
            composite_type = "multi_us_codes_multi_cn_chapter"
            training_use = "multilabel_or_split_items"

        record_rows.append(
            {
                "record_id": record["record_id"],
                "split": record["split"],
                "us_product_text": record["us_product_text"],
                "us_codes": record["us_codes"],
                "us_code_count": len(record["us_codes"]),
                "cn_top1_chapters": cn_top1_chapters,
                "cn_top1_chapter_count": len(cn_top1_chapters),
                "composite_type": composite_type,
                "recommended_training_use": training_use,
                "mapped_codes": [
                    {
                        "us_code": row["us_code"],
                        "top1_cn_code": row["top1_cn_code"],
                        "top1_cn_name": row["top1_cn_name"],
                        "confidence": row["confidence"],
                        "need_human_review": row["need_human_review"],
                        "review_reason": row["review_reason"],
                        "top5_candidates": json.loads(row["top5_candidates"]),
                    }
                    for row in current_code_rows
                ],
                "need_human_review": any(
                    row["need_human_review"] for row in current_code_rows
                ),
            }
        )

    write_csv(output_csv, code_rows)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in record_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return code_rows, record_rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, key="match_level"):
    return dict(Counter(row[key] for row in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="outputs/us_cn_accurate_mapping")
    parser.add_argument(
        "--china-tariff",
        default="outputs/direct_data_probe/szevl_2026_tariff.xlsx",
        help="China 10-digit tariff Excel. Downloaded if missing.",
    )
    parser.add_argument("--skip-cross", action="store_true")
    args = parser.parse_args()

    base = Path(".")
    outdir = base / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    china_path = base / args.china_tariff
    download_if_missing(DEFAULT_CHINA_TARIFF_URL, china_path)
    cn_rows, cn_indexes = load_china_tariff(china_path)

    _, us_contexts = load_usitc_rows(outdir / "usitc_export_0101_9999.json")
    usitc_rows = build_usitc_mapping(
        us_contexts,
        cn_indexes,
        outdir / "us_hts10_to_cn_ranked.csv",
    )

    summary = {
        "china_tariff_file": str(china_path),
        "china_rows": len(cn_rows),
        "china_unique_code10": len(cn_indexes["code10"]),
        "china_unique_base8": len(cn_indexes["base8"]),
        "china_unique_hs6": len(cn_indexes["hs6"]),
        "us_hts10_rows": len(usitc_rows),
        "us_hts10_match_level_counts": summarize(usitc_rows),
        "us_hts10_review_counts": dict(Counter(str(r["need_human_review"]) for r in usitc_rows)),
        "outputs": {
            "us_hts10_ranked": str(outdir / "us_hts10_to_cn_ranked.csv"),
        },
    }

    if not args.skip_cross:
        cross_records = load_cross_records(outdir / "cross_cache")
        cross_code_rows, cross_record_rows = build_cross_mapping(
            cross_records,
            us_contexts,
            cn_indexes,
            outdir / "cross_us_to_cn_code_rows.csv",
            outdir / "cross_us_to_cn_record_rows.jsonl",
        )
        summary.update(
            {
                "cross_records": len(cross_records),
                "cross_code_rows": len(cross_code_rows),
                "cross_match_level_counts": summarize(cross_code_rows),
                "cross_review_counts": dict(
                    Counter(str(r["need_human_review"]) for r in cross_code_rows)
                ),
                "cross_record_review_counts": dict(
                    Counter(str(r["need_human_review"]) for r in cross_record_rows)
                ),
                "cross_record_composite_type_counts": dict(
                    Counter(r["composite_type"] for r in cross_record_rows)
                ),
                "cross_record_training_use_counts": dict(
                    Counter(r["recommended_training_use"] for r in cross_record_rows)
                ),
                "outputs": {
                    **summary["outputs"],
                    "cross_code_rows": str(outdir / "cross_us_to_cn_code_rows.csv"),
                    "cross_record_rows": str(outdir / "cross_us_to_cn_record_rows.jsonl"),
                },
            }
        )

    (outdir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
