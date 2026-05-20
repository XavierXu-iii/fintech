from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
ROUTED_CSV = OUT_DIR / "trained_hf_ensemble_high_coverage_985_routed_predictions.csv"


ROUTE_ORDER = ["direct_top1", "topk_assist", "manual_review"]
ROUTE_LABELS = {
    "direct_top1": "Direct\nTop-1",
    "topk_assist": "Top-k\nassist",
    "manual_review": "Manual\nreview",
}
ROUTE_NAMES_CN = {
    "direct_top1": "直出 Top-1",
    "topk_assist": "Top-k 候选",
    "manual_review": "人工复核",
}

LABEL_SHORT_CN = {
    "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件": "机器电气",
    "塑料及其制品；橡胶及其制品": "塑料橡胶",
    "贱金属及其制品": "贱金属",
    "纺织原料及纺织制品": "纺织",
    "化学工业及其相关工业的产品": "化工",
    "石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品": "石料陶瓷玻璃",
    "光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件": "光学精密",
    "车辆、航空器、船舶及有关运输设备": "车辆船舶",
    "杂项制品": "杂项",
    "矿产品": "矿产品",
    "木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板": "木浆纸板",
    "木及木制品；木炭；软木及软木制品；稻草、秸秆、针茅或其他编结材料制品；篮筐及柳条编结品": "木制品",
    "植物产品": "植物",
    "食品；饮料、酒及醋；烟草、烟草及烟草代用品的制品": "食品饮料",
    "生皮、皮革、毛皮及其制品；鞍具及挽具；旅游用品、手提包及类似容器；动物肠线": "皮革箱包",
    "鞋、帽、伞、杖、鞭及其零件；已加工的羽毛及其制品；人造花；人发制品": "鞋帽伞杖",
}

LABEL_SHORT_EN = {
    "机器电气": "Machinery",
    "塑料橡胶": "Plastic/rubber",
    "贱金属": "Base metals",
    "纺织": "Textiles",
    "化工": "Chemicals",
    "石料陶瓷玻璃": "Stone/glass",
    "光学精密": "Optical",
    "车辆船舶": "Transport",
    "杂项": "Misc.",
    "矿产品": "Minerals",
    "木浆纸板": "Pulp/paper",
    "木制品": "Wood",
    "植物": "Vegetable",
    "食品饮料": "Food/drink",
    "皮革箱包": "Leather",
    "鞋帽伞杖": "Footwear",
}


def as_bool(value: str) -> bool:
    return str(value).lower() == "true"


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def short_cn(label: str) -> str:
    return LABEL_SHORT_CN.get(label, label[:10])


def short_en(label: str) -> str:
    return LABEL_SHORT_EN.get(short_cn(label), short_cn(label))


def pair_label(gold: str, pred: str, lang: str = "cn") -> str:
    if lang == "en":
        return f"{short_en(pred)} -> {short_en(gold)}"
    return f"{short_cn(pred)} -> {short_cn(gold)}"


def load_rows() -> list[dict[str, str]]:
    with ROUTED_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def route_rows(rows: list[dict[str, str]], route: str) -> list[dict[str, str]]:
    return [row for row in rows if row["route"] == route]


def summarize_routes(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    total = len(rows)
    out = []
    for route in ROUTE_ORDER:
        current = route_rows(rows, route)
        count = len(current)
        top1_hits = sum(as_bool(row["top1_correct"]) for row in current)
        top3_hits = sum(as_bool(row["top3_hit"]) for row in current)
        out.append(
            {
                "route": route,
                "name_cn": ROUTE_NAMES_CN[route],
                "rows": count,
                "share": count / total,
                "top1_hits": top1_hits,
                "top1_hit_rate": top1_hits / count,
                "top3_hits": top3_hits,
                "top3_hit_rate": top3_hits / count,
                "top1_errors": count - top1_hits,
                "top3_misses": count - top3_hits,
                "avg_confidence": sum(float(row["top1_confidence"]) for row in current) / count,
                "avg_margin": sum(float(row["top1_top2_margin"]) for row in current) / count,
            }
        )
    return out


def top1_error_pairs(rows: list[dict[str, str]], route: str) -> Counter[tuple[str, str]]:
    counter: Counter[tuple[str, str]] = Counter()
    for row in route_rows(rows, route):
        if not as_bool(row["top1_correct"]):
            counter[(row["gold_label"], row["top1_label"])] += 1
    return counter


def top3_miss_pairs(rows: list[dict[str, str]], route: str) -> Counter[tuple[str, str]]:
    counter: Counter[tuple[str, str]] = Counter()
    for row in route_rows(rows, route):
        if not as_bool(row["top3_hit"]):
            counter[(row["gold_label"], row["top1_label"])] += 1
    return counter


def label_distribution(rows: list[dict[str, str]], route: str, field: str) -> Counter[str]:
    return Counter(row[field] for row in route_rows(rows, route))


def tier_distribution(rows: list[dict[str, str]], route: str) -> Counter[str]:
    return Counter(row["confidence_tier"] for row in route_rows(rows, route))


def write_csvs(rows: list[dict[str, str]], summary: list[dict[str, object]]) -> None:
    summary_path = OUT_DIR / "three_bucket_breakdown_summary.csv"
    fields = [
        "route",
        "name_cn",
        "rows",
        "share",
        "top1_hits",
        "top1_hit_rate",
        "top3_hits",
        "top3_hit_rate",
        "top1_errors",
        "top3_misses",
        "avg_confidence",
        "avg_margin",
    ]
    with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({field: row[field] for field in fields})

    detail_path = OUT_DIR / "three_bucket_breakdown_detail.csv"
    detail_fields = ["route", "metric", "item", "count", "share_within_route"]
    rows_out: list[dict[str, object]] = []
    for route in ROUTE_ORDER:
        count = len(route_rows(rows, route))
        for (gold, pred), value in top1_error_pairs(rows, route).most_common(20):
            rows_out.append(
                {
                    "route": route,
                    "metric": "top1_error_pred_to_gold",
                    "item": pair_label(gold, pred),
                    "count": value,
                    "share_within_route": value / count,
                }
            )
        for (gold, pred), value in top3_miss_pairs(rows, route).most_common(20):
            rows_out.append(
                {
                    "route": route,
                    "metric": "top3_miss_top1pred_to_gold",
                    "item": pair_label(gold, pred),
                    "count": value,
                    "share_within_route": value / count,
                }
            )
        for label, value in label_distribution(rows, route, "gold_label").most_common(20):
            rows_out.append(
                {
                    "route": route,
                    "metric": "gold_distribution",
                    "item": short_cn(label),
                    "count": value,
                    "share_within_route": value / count,
                }
            )
    with detail_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(rows_out)


def table_lines(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
    ]


def counter_rows(
    counter: Counter[tuple[str, str]] | Counter[str],
    denominator: int,
    limit: int = 8,
    pairs: bool = True,
) -> list[list[str]]:
    out = []
    for key, value in counter.most_common(limit):
        if pairs:
            gold, pred = key
            item = pair_label(gold, pred)
        else:
            item = short_cn(str(key))
        out.append([item, str(value), pct(value / denominator)])
    return out


def write_markdown(rows: list[dict[str, str]], summary: list[dict[str, object]]) -> None:
    path = OUT_DIR / "three_bucket_breakdown.md"
    total = len(rows)
    lines = [
        "# 三桶分流诊断",
        "",
        "口径：`trained_hf_ensemble_high_coverage_985`，评估集为 3,081 条银标签测试样本。",
        "",
        "## 三桶总览",
        "",
    ]
    lines.extend(
        table_lines(
            ["桶", "行数", "占比", "Top-1 命中", "Top-3 命中", "Top-1 错误", "Top-3 未命中"],
            [
                [
                    str(row["name_cn"]),
                    str(row["rows"]),
                    pct(float(row["share"])),
                    f"{pct(float(row['top1_hit_rate']))} ({row['top1_hits']}/{row['rows']})",
                    f"{pct(float(row['top3_hit_rate']))} ({row['top3_hits']}/{row['rows']})",
                    str(row["top1_errors"]),
                    str(row["top3_misses"]),
                ]
                for row in summary
            ],
        )
    )
    lines.extend(["", "## 前两个桶主要错在什么", ""])
    for route in ["direct_top1", "topk_assist"]:
        current_n = len(route_rows(rows, route))
        top1_errors = top1_error_pairs(rows, route)
        top3_misses = top3_miss_pairs(rows, route)
        lines.extend(
            [
                f"### {ROUTE_NAMES_CN[route]}",
                "",
                f"- Top-1 错误共 {sum(top1_errors.values())} 条；Top-3 未命中共 {sum(top3_misses.values())} 条。",
                "",
                "Top-1 主要混淆：",
                "",
            ]
        )
        lines.extend(table_lines(["预测 -> 银标签", "条数", "占本桶"], counter_rows(top1_errors, current_n, 8)))
        lines.extend(["", "Top-3 未命中主要混淆：", ""])
        lines.extend(table_lines(["Top1预测 -> 银标签", "条数", "占本桶"], counter_rows(top3_misses, current_n, 8)))
        lines.append("")

    manual_n = len(route_rows(rows, "manual_review"))
    manual_gold = label_distribution(rows, "manual_review", "gold_label")
    manual_pred = label_distribution(rows, "manual_review", "top1_label")
    manual_tiers = tier_distribution(rows, "manual_review")
    lines.extend(
        [
            "## 第三个桶主要是什么",
            "",
            "人工复核桶的本质是低置信和规则拦截样本：",
            "",
        ]
    )
    lines.extend(
        table_lines(
            ["来源层级", "条数", "占人工复核桶"],
            [[tier, str(count), pct(count / manual_n)] for tier, count in manual_tiers.most_common()],
        )
    )
    lines.extend(["", "按银标签看，人工复核桶主要是：", ""])
    lines.extend(table_lines(["银标签", "条数", "占人工复核桶"], counter_rows(manual_gold, manual_n, 10, pairs=False)))
    lines.extend(["", "按模型 Top-1 预测看，人工复核桶主要被模型判成：", ""])
    lines.extend(table_lines(["Top-1 预测", "条数", "占人工复核桶"], counter_rows(manual_pred, manual_n, 10, pairs=False)))
    lines.extend(
        [
            "",
            "## 读法",
            "",
            f"- 第一桶只占 {pct(len(route_rows(rows, 'direct_top1')) / total)}，但 Top-1 已到 {pct(summary[0]['top1_hit_rate'])}，说明可以直出。",
            f"- 第二桶 Top-1 只有 {pct(summary[1]['top1_hit_rate'])}，但 Top-3 到 {pct(summary[1]['top3_hit_rate'])}，说明它适合候选辅助而不是自动直出。",
            f"- 第三桶 Top-1 只有 {pct(summary[2]['top1_hit_rate'])}，Top-3 也只有 {pct(summary[2]['top3_hit_rate'])}，且主要集中在塑料橡胶、机器电气、贱金属、化工等边界模糊类，所以应保留人工复核。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot(rows: list[dict[str, str]], summary: list[dict[str, object]]) -> None:
    setup_style()
    black = (0.12, 0.12, 0.12)
    blue = (0.23, 0.49, 0.73)
    orange = (0.89, 0.47, 0.20)
    grey = (0.55, 0.55, 0.55)
    pale_blue = (0.63, 0.78, 0.90)

    fig = plt.figure(figsize=(10.7, 6.2), dpi=300)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], wspace=0.42, hspace=0.47)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, 0])
    ax4 = fig.add_subplot(grid[1, 1])

    route_labels = [ROUTE_LABELS[str(row["route"])] for row in summary]
    shares = np.array([float(row["share"]) * 100 for row in summary])
    top1 = np.array([float(row["top1_hit_rate"]) * 100 for row in summary])
    top3 = np.array([float(row["top3_hit_rate"]) * 100 for row in summary])
    colors = [black, blue, orange]

    # Panel a: bucket shares.
    y = np.arange(len(summary))
    ax1.barh(y, shares, color=colors, linewidth=0)
    for i, value in enumerate(shares):
        ax1.text(value + 0.8, i, f"{value:.1f}%\n{summary[i]['rows']} rows", va="center", fontsize=7)
    ax1.set_xlim(0, 62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(route_labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of evaluation set (%)")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", color="0.9", lw=0.5)
    ax1.set_axisbelow(True)
    ax1.text(-0.16, 1.05, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")
    ax1.set_title("Bucket size", loc="left", pad=8)

    # Panel b: top1 and top3 hit rates per bucket.
    x = np.arange(len(summary))
    width = 0.34
    ax2.bar(x - width / 2, top1, width=width, color=black, label="Top-1", linewidth=0)
    ax2.bar(x + width / 2, top3, width=width, color=pale_blue, label="Top-3", linewidth=0)
    for i, value in enumerate(top1):
        ax2.text(i - width / 2, value + 1.0, f"{value:.1f}", ha="center", fontsize=6.7)
    for i, value in enumerate(top3):
        ax2.text(i + width / 2, value + 1.0, f"{value:.1f}", ha="center", fontsize=6.7)
    ax2.set_ylim(42, 103)
    ax2.set_xticks(x)
    ax2.set_xticklabels(route_labels)
    ax2.set_ylabel("Hit rate (%)")
    ax2.legend(frameon=False, ncol=2, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="0.9", lw=0.5)
    ax2.set_axisbelow(True)
    ax2.text(-0.16, 1.05, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")
    ax2.set_title("Bucket-level hit rates", loc="left", pad=8)

    # Panel c: what the first two buckets get wrong.
    direct_errors = top1_error_pairs(rows, "direct_top1").most_common(5)
    topk_errors = top1_error_pairs(rows, "topk_assist").most_common(5)
    error_items = [("Direct", item, value) for item, value in direct_errors] + [
        ("Top-k", item, value) for item, value in topk_errors
    ]
    labels = [f"{group}: {pair_label(gold, pred, 'en')}" for group, (gold, pred), _ in error_items]
    values = [value for _, _, value in error_items]
    err_colors = [grey] * len(direct_errors) + [blue] * len(topk_errors)
    y = np.arange(len(values))
    ax3.barh(y, values, color=err_colors, linewidth=0)
    for i, value in enumerate(values):
        ax3.text(value + 0.3, i, str(value), va="center", fontsize=6.5)
    ax3.set_yticks(y)
    ax3.set_yticklabels(labels)
    ax3.invert_yaxis()
    ax3.set_xlabel("Top-1 error count")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="x", color="0.9", lw=0.5)
    ax3.set_axisbelow(True)
    ax3.text(-0.16, 1.05, "c", transform=ax3.transAxes, fontsize=10, fontweight="bold")
    ax3.set_title("Dominant errors in first two buckets", loc="left", pad=8)

    # Panel d: what the manual bucket contains.
    manual_gold = label_distribution(rows, "manual_review", "gold_label").most_common(8)
    labels = [short_en(label) for label, _ in manual_gold]
    values = [value for _, value in manual_gold]
    total_manual = len(route_rows(rows, "manual_review"))
    y = np.arange(len(values))
    ax4.barh(y, values, color=orange, linewidth=0)
    for i, value in enumerate(values):
        ax4.text(value + 1.1, i, f"{value} ({value / total_manual * 100:.1f}%)", va="center", fontsize=6.5)
    ax4.set_yticks(y)
    ax4.set_yticklabels(labels)
    ax4.invert_yaxis()
    ax4.set_xlabel("Manual-review rows")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.grid(axis="x", color="0.9", lw=0.5)
    ax4.set_axisbelow(True)
    ax4.text(-0.16, 1.05, "d", transform=ax4.transAxes, fontsize=10, fontweight="bold")
    ax4.set_title("Manual bucket composition", loc="left", pad=8)

    fig.text(
        0.01,
        0.012,
        "Evaluation: 3,081 silver-labelled test rows. Three buckets are from the high-coverage 98.5 router; manual bucket hit rates are diagnostic only.",
        fontsize=6.5,
        color="0.35",
    )
    fig.savefig(OUT_DIR / "three_bucket_breakdown_nature_style.png", bbox_inches="tight", pad_inches=0.05, dpi=600)
    fig.savefig(OUT_DIR / "three_bucket_breakdown_nature_style.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "three_bucket_breakdown_nature_style.svg", bbox_inches="tight", pad_inches=0.05)


def main() -> None:
    rows = load_rows()
    summary = summarize_routes(rows)
    write_csvs(rows, summary)
    write_markdown(rows, summary)
    plot(rows, summary)


if __name__ == "__main__":
    main()
