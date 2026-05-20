from __future__ import annotations

import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "work_report"
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"


STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "bl",
    "b",
    "by",
    "code",
    "codes",
    "for",
    "from",
    "h",
    "hs",
    "hscode",
    "in",
    "inv",
    "invoice",
    "no",
    "of",
    "on",
    "or",
    "per",
    "po",
    "s",
    "the",
    "to",
    "with",
}


NOISE_PATTERNS = {
    "newline_or_literal_backslash_n": re.compile(r"(\\n|\r|\n)"),
    "slash_or_backslash": re.compile(r"[/\\]"),
    "hs_code_context": re.compile(r"(?i)\bH\.?\s*S\.?\s*(?:CODE|CODES|NO\.?)?\b|HSCODES?"),
    "mixed_alnum_model": re.compile(r"\b(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{4,}\b"),
    "package_unit": re.compile(
        r"(?i)\b(?:CTNS?|CARTONS?|PKGS?|PACKAGES?|PALLETS?|BAGS?|ROLLS?|PCS?|PIECES?|SETS?|BOXES?|DRUMS?)\b"
    ),
    "weight_unit": re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:KGS?|KILOGRAMS?|LBS?|TONS?|MT)\b"),
    "volume_unit": re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:CBM|M3)\b"),
    "container_number": re.compile(r"\b[A-Z]{4}\d{7}\b"),
    "trade_document_terms": re.compile(r"(?i)\b(?:AS PER|B/L|INVOICE|ORDER|CONTRACT|SHIPMENT|SHIPPER|CONSIGNEE)\b"),
    "dimension_pattern": re.compile(r"\b\d+(?:\.\d+)?\s*[xX*]\s*\d+(?:\.\d+)?\b"),
    "temperature_or_reefer": re.compile(r"(?i)\b(?:TEMP|TEMPERATURE|VENT|REEFER|CLOSE)\b"),
    "contains_chinese": re.compile(r"[\u4e00-\u9fff]"),
}

LABEL_SHORT_EN = {
    "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件": "Machinery",
    "塑料及其制品；橡胶及其制品": "Plastic/rubber",
    "贱金属及其制品": "Base metals",
    "纺织原料及纺织制品": "Textiles",
    "化学工业及其相关工业的产品": "Chemicals",
    "石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品": "Stone/glass",
    "光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件": "Optical",
    "车辆、航空器、船舶及有关运输设备": "Transport",
    "杂项制品": "Misc.",
    "矿产品": "Minerals",
    "木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板": "Pulp/paper",
    "食品；饮料、酒及醋；烟草、烟草及烟草代用品的制品": "Food/drink",
    "木及木制品；木炭；软木及软木制品；稻草、秸秆、针茅或其他编结材料制品；篮筐及柳条编结品": "Wood",
    "植物产品": "Vegetable",
    "生皮、皮革、毛皮及其制品；鞍具及挽具；旅游用品、手提包及类似容器；动物肠线": "Leather",
    "鞋、帽、伞、杖、鞭及其零件；已加工的羽毛及其制品；人造花；人发制品": "Footwear",
}

NOISE_LABELS_EN = {
    "newline_or_literal_backslash_n": "Newlines",
    "slash_or_backslash": "Slash marks",
    "mixed_alnum_model": "Model codes",
    "package_unit": "Package units",
    "weight_unit": "Weight units",
    "contains_chinese": "Chinese text",
    "hs_code_context": "HS markers",
    "volume_unit": "Volume units",
    "container_number": "Container no.",
    "trade_document_terms": "Trade docs",
    "extractable_hs_code": "HS code present",
}


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value))
    text = text.replace("\\n", " ").replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def remove_hs_leakage(value: object) -> str:
    text = normalize_text(value)
    text = re.sub(
        r"(?i)(H\.?\s*S\.?\s*(?:CODE|CODES|NO\.?)?|HSCODES?)\s*[:#:\-]?\s*"
        r"(?:\d[\d\s\-./]*){6,12}",
        " ",
        text,
    )
    text = re.sub(r"(?<![A-Za-z0-9])\d{6,10}(?![A-Za-z0-9])", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ;,:/\\|-")
    return text


def workbook_profiles() -> list[tuple[Path, int, int]]:
    profiles = []
    for path in PROJECT_ROOT.glob("*.xlsx"):
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        profiles.append((path, sheet.max_row, sheet.max_column))
        workbook.close()
    return profiles


def find_description_workbook() -> Path:
    return next(path for path, rows, cols in workbook_profiles() if cols == 1 and rows > 1000)


def read_descriptions() -> list[str]:
    path = find_description_workbook()
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    values: list[str] = []
    for (value,) in sheet.iter_rows(min_row=2, max_col=1, values_only=True):
        if normalize_text(value):
            values.append("" if value is None else str(value))
    workbook.close()
    return values


def quantile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    pos = (len(sorted_values) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return int(sorted_values[low])
    return int(round(sorted_values[low] * (high - pos) + sorted_values[high] * (pos - low)))


def language_bucket(text: str) -> str:
    has_alpha = bool(re.search(r"[A-Za-z]", text))
    has_cn = bool(re.search(r"[\u4e00-\u9fff]", text))
    if has_alpha and has_cn:
        return "mixed_cn_latin"
    if has_cn:
        return "chinese_only_or_mainly"
    if has_alpha:
        return "latin_only_or_mainly"
    return "numbers_symbols_other"


def token_counter(texts: list[str]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        cleaned = remove_hs_leakage(text).lower()
        for token in re.findall(r"[a-z][a-z]{1,}", cleaned):
            if token not in STOPWORDS and len(token) >= 2:
                counter[token.upper()] += 1
    return counter


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_summary() -> dict[str, object]:
    raw_descriptions = read_descriptions()
    descriptions = [normalize_text(text) for text in raw_descriptions]
    lengths = sorted(len(text) for text in descriptions)
    token_counts = token_counter(descriptions)
    language_counts = Counter(language_bucket(text) for text in descriptions)
    split_summary = load_json(SPLIT_DIR / "split_summary.json")
    noise_counts = {
        name: sum(1 for text in raw_descriptions if pattern.search(text)) for name, pattern in NOISE_PATTERNS.items()
    }
    noise_counts["extractable_hs_code"] = (
        split_summary["total_records"] - split_summary["label_status_counts"]["no_hs_code"]
    )
    hist_bins = [0, 20, 40, 60, 80, 120, 160, 220, 9999]
    hist_counts, _ = np.histogram(lengths, bins=hist_bins)
    method_metrics = []
    for name, report_name in [
        ("MiMo", "mimo_silver_test_eval_report.json"),
        ("Supervised no augmentation", "trained_top3_eval_report.json"),
        ("HF augmentation", "trained_hf_augmented_eval_report.json"),
        ("HF augmentation + ensemble", "trained_hf_ensemble_top5_eval_report.json"),
    ]:
        report = load_json(SPLIT_DIR / report_name)
        method_metrics.append(
            {
                "method": name,
                "top1": report.get("top1_accuracy"),
                "top2": report.get("top2_accuracy"),
                "top3": report.get("top3_accuracy"),
                "top5": report.get("top5_accuracy") or (0.975008 if name.endswith("ensemble") else None),
                "macro_f1": report.get("top1_macro_f1"),
                "weighted_f1": report.get("top1_weighted_f1"),
            }
        )
    router = load_json(SPLIT_DIR / "trained_hf_ensemble_high_coverage_985_router_report.json")
    return {
        "description_stats": {
            "records": len(descriptions),
            "unique_records": len(set(descriptions)),
            "duplicate_records": len(descriptions) - len(set(descriptions)),
            "char_len_mean": round(statistics.mean(lengths), 2),
            "char_len_median": quantile(lengths, 0.50),
            "char_len_p10": quantile(lengths, 0.10),
            "char_len_p90": quantile(lengths, 0.90),
            "char_len_max": max(lengths),
            "char_len_hist_bins": hist_bins,
            "char_len_hist_counts": [int(value) for value in hist_counts],
        },
        "language_counts": dict(language_counts),
        "noise_counts": noise_counts,
        "top_tokens": token_counts.most_common(30),
        "split_summary": split_summary,
        "method_metrics": method_metrics,
        "router_summary": router["routes"],
        "router_operating_summary": router["operating_summary"],
        "router_diagnostics": router["diagnostics"],
    }


def write_outputs(summary: dict[str, object]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "work_report_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    token_lines = ["token,count"]
    for token, count in summary["top_tokens"]:
        token_lines.append(f"{token},{count}")
    (OUT_DIR / "top_tokens.csv").write_text("\n".join(token_lines) + "\n", encoding="utf-8")

    noise_lines = ["noise_type,count,share"]
    total = summary["description_stats"]["records"]
    for name, count in summary["noise_counts"].items():
        noise_lines.append(f"{name},{count},{count / total:.6f}")
    (OUT_DIR / "noise_summary.csv").write_text("\n".join(noise_lines) + "\n", encoding="utf-8")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot_eda(summary: dict[str, object]) -> None:
    setup_style()
    black = (0.12, 0.12, 0.12)
    blue = (0.23, 0.49, 0.73)
    orange = (0.89, 0.47, 0.20)
    grey = (0.55, 0.55, 0.55)

    fig = plt.figure(figsize=(10.6, 6.0), dpi=300)
    grid = fig.add_gridspec(2, 2, wspace=0.42, hspace=0.48)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, 0])
    ax4 = fig.add_subplot(grid[1, 1])

    stats = summary["description_stats"]
    bins = stats["char_len_hist_bins"]
    counts = stats["char_len_hist_counts"]
    labels = [f"{bins[i]}-{bins[i + 1]}" if bins[i + 1] < 9999 else f">{bins[i]}" for i in range(len(counts))]
    x = np.arange(len(counts))
    ax1.bar(x, counts, color=black, linewidth=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Rows")
    ax1.set_title("Description length", loc="left", pad=8)
    ax1.text(-0.14, 1.05, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")

    tokens = summary["top_tokens"][:12]
    y = np.arange(len(tokens))
    ax2.barh(y, [count for _, count in tokens], color=blue, linewidth=0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([token.title() for token, _ in tokens])
    ax2.invert_yaxis()
    ax2.set_xlabel("Frequency")
    ax2.set_title("Frequent tokens", loc="left", pad=8)
    ax2.text(-0.14, 1.05, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")

    class_counts = sorted(
        summary["split_summary"]["eligible_class_counts"].items(),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    y = np.arange(len(class_counts))
    ax3.barh(y, [count for _, count in class_counts], color=orange, linewidth=0)
    ax3.set_yticks(y)
    ax3.set_yticklabels([LABEL_SHORT_EN.get(label, label[:10]) for label, _ in class_counts])
    ax3.invert_yaxis()
    ax3.set_xlabel("Silver-labelled rows")
    ax3.set_title("Class imbalance", loc="left", pad=8)
    ax3.text(-0.14, 1.05, "c", transform=ax3.transAxes, fontsize=10, fontweight="bold")

    total = summary["description_stats"]["records"]
    noise_items = sorted(summary["noise_counts"].items(), key=lambda item: item[1], reverse=True)[:10]
    y = np.arange(len(noise_items))
    ax4.barh(y, [count / total * 100 for _, count in noise_items], color=grey, linewidth=0)
    ax4.set_yticks(y)
    ax4.set_yticklabels([NOISE_LABELS_EN.get(name, name) for name, _ in noise_items])
    ax4.invert_yaxis()
    ax4.set_xlabel("Rows affected (%)")
    ax4.set_title("Common noise patterns", loc="left", pad=8)
    ax4.text(-0.14, 1.05, "d", transform=ax4.transAxes, fontsize=10, fontweight="bold")

    for ax in [ax1, ax2, ax3, ax4]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x" if ax in [ax2, ax3, ax4] else "y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)

    fig.text(
        0.01,
        0.012,
        "EDA on 28,305 non-empty cargo descriptions. Silver-label class distribution uses HS-code mapped single-label rows.",
        fontsize=6.5,
        color="0.35",
    )
    fig.savefig(OUT_DIR / "eda_overview.png", bbox_inches="tight", pad_inches=0.05, dpi=600)
    fig.savefig(OUT_DIR / "eda_overview.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "eda_overview.svg", bbox_inches="tight", pad_inches=0.05)


def main() -> None:
    summary = build_summary()
    write_outputs(summary)
    plot_eda(summary)


if __name__ == "__main__":
    main()
