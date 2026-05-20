from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
ROUTED_CSV = SPLIT_DIR / "trained_hf_ensemble_guarded_routed_predictions.csv"


LABEL_SHORT = {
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


def label_short(label: str) -> str:
    return LABEL_SHORT.get(label, label[:16])


def load_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with ROUTED_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            for key in ["top1_confidence", "top1_top2_margin", "top2_confidence", "top3_confidence"]:
                row[key] = float(row.get(key) or 0)
            for key in ["top1_correct", "top2_hit", "top3_hit"]:
                row[f"{key}_bool"] = str(row.get(key, "")).lower() == "true"
            rows.append(row)
    return rows


def route_summary(rows: list[dict[str, object]], route_fn: Callable[[dict[str, object]], str]) -> dict[str, dict[str, object]]:
    total = len(rows)
    out: dict[str, dict[str, object]] = {}
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        current = [row for row in rows if route_fn(row) == route]
        count = len(current)
        out[route] = {
            "rows": count,
            "coverage": count / total if total else 0.0,
            "top1_accuracy": sum(bool(row["top1_correct_bool"]) for row in current) / count if count else None,
            "top3_hit_rate": sum(bool(row["top3_hit_bool"]) for row in current) / count if count else None,
            "top1_errors": sum(not bool(row["top1_correct_bool"]) for row in current),
            "top3_misses": sum(not bool(row["top3_hit_bool"]) for row in current),
        }
    return out


def group_metrics(
    rows: list[dict[str, object]],
    route: str,
    key_fn: Callable[[dict[str, object]], str],
    min_rows: int = 1,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row["route"] == route:
            grouped[key_fn(row)].append(row)
    result = []
    for key, current in grouped.items():
        count = len(current)
        if count < min_rows:
            continue
        result.append(
            {
                "group": key,
                "rows": count,
                "top1_accuracy": sum(bool(row["top1_correct_bool"]) for row in current) / count,
                "top3_hit_rate": sum(bool(row["top3_hit_bool"]) for row in current) / count,
                "top1_errors": sum(not bool(row["top1_correct_bool"]) for row in current),
                "top3_misses": sum(not bool(row["top3_hit_bool"]) for row in current),
            }
        )
    return result


def print_summary(name: str, summary: dict[str, dict[str, object]]) -> None:
    print(f"\n{name}")
    for route in ["direct_top1", "topk_assist", "manual_review"]:
        row = summary[route]
        print(
            f"{route:14s} rows={row['rows']:4d} coverage={row['coverage']:.2%} "
            f"top1={row['top1_accuracy']:.2%} top3={row['top3_hit_rate']:.2%} "
            f"top1_errors={row['top1_errors']:3d} top3_misses={row['top3_misses']:3d}"
        )


def print_group_table(title: str, groups: list[dict[str, object]], sort_key: Callable[[dict[str, object]], object]) -> None:
    print(f"\n{title}")
    for row in sorted(groups, key=sort_key):
        print(
            f"{row['group']:24s} rows={row['rows']:4d} "
            f"top1={row['top1_accuracy']:.2%} top3={row['top3_hit_rate']:.2%} "
            f"top1_errors={row['top1_errors']:3d} top3_misses={row['top3_misses']:3d}"
        )


def main() -> None:
    rows = load_rows()

    print_summary("BASE", route_summary(rows, lambda row: str(row["route"])))

    direct_label = group_metrics(rows, "direct_top1", lambda row: label_short(str(row["top1_label"])), min_rows=10)
    print_group_table("DIRECT BY PREDICTED LABEL, low Top1 first", direct_label, lambda row: (row["top1_accuracy"], -row["rows"]))

    direct_label_tier = group_metrics(
        rows,
        "direct_top1",
        lambda row: f"{label_short(str(row['top1_label']))}|{row['confidence_tier']}",
        min_rows=10,
    )
    print_group_table(
        "DIRECT BY PREDICTED LABEL + TIER, low Top1 first",
        direct_label_tier,
        lambda row: (row["top1_accuracy"], -row["rows"]),
    )

    print("\nDIRECT TOP1 ERRORS BY pred -> gold")
    counter: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row["route"] == "direct_top1" and not row["top1_correct_bool"]:
            counter[(label_short(str(row["top1_label"])), label_short(str(row["gold_label"])))] += 1
    for (pred, gold), count in counter.most_common(20):
        print(f"{pred:12s} -> {gold:12s} {count}")

    print("\nDIRECT TOP3 MISS EXAMPLES")
    for row in [row for row in rows if row["route"] == "direct_top1" and not row["top3_hit_bool"]][:20]:
        print(
            f"row={row['row_id']} pred={label_short(str(row['top1_label']))} "
            f"gold={label_short(str(row['gold_label']))} conf={row['top1_confidence']:.3f} "
            f"margin={row['top1_top2_margin']:.3f} text={str(row['llm_text'])[:90]}"
        )

    topk_label = group_metrics(rows, "topk_assist", lambda row: label_short(str(row["top1_label"])), min_rows=10)
    print_group_table("TOPK BY PREDICTED LABEL, high Top1 first", topk_label, lambda row: (-row["top1_accuracy"], -row["rows"]))
    print_group_table("TOPK BY PREDICTED LABEL, low Top3 first", topk_label, lambda row: (row["top3_hit_rate"], -row["rows"]))

    print("\nTOPK TOP3 MISSES BY pred -> gold")
    counter = Counter()
    for row in rows:
        if row["route"] == "topk_assist" and not row["top3_hit_bool"]:
            counter[(label_short(str(row["top1_label"])), label_short(str(row["gold_label"])))] += 1
    for (pred, gold), count in counter.most_common(20):
        print(f"{pred:12s} -> {gold:12s} {count}")

    direct_to_topk_labels = {"杂项", "车辆船舶"}
    direct_normal_to_topk = {"贱金属", "塑料橡胶", "纺织"}

    def scenario_s1(row: dict[str, object]) -> str:
        route = str(row["route"])
        if route == "direct_top1" and label_short(str(row["top1_label"])) in direct_to_topk_labels:
            return "topk_assist"
        return route

    def scenario_s2(row: dict[str, object]) -> str:
        route = scenario_s1(row)
        if (
            route == "direct_top1"
            and row["confidence_tier"] == "normal"
            and label_short(str(row["top1_label"])) in direct_normal_to_topk
        ):
            return "topk_assist"
        return route

    def scenario_s3(row: dict[str, object]) -> str:
        route = scenario_s2(row)
        if route == "topk_assist" and label_short(str(row["top1_label"])) == "植物":
            return "manual_review"
        return route

    def scenario_s4(row: dict[str, object]) -> str:
        route = scenario_s2(row)
        if route == "topk_assist" and label_short(str(row["top1_label"])) in {"植物", "贱金属", "塑料橡胶"}:
            return "manual_review"
        return route

    print_summary("S1: direct pred 杂项/车辆船舶 -> topk_assist", route_summary(rows, scenario_s1))
    print_summary(
        "S2: S1 + direct normal 贱金属/塑料橡胶/纺织 -> topk_assist",
        route_summary(rows, scenario_s2),
    )
    print_summary("S3: S2 + topk pred 植物 -> manual_review", route_summary(rows, scenario_s3))
    print_summary(
        "S4: S2 + topk pred 植物/贱金属/塑料橡胶 -> manual_review",
        route_summary(rows, scenario_s4),
    )

    def conf_margin_bin(row: dict[str, object]) -> str:
        confidence = float(row["top1_confidence"])
        margin = float(row["top1_top2_margin"])
        if confidence >= 0.90 and margin >= 0.75:
            return "very_high"
        if confidence >= 0.80 and margin >= 0.60:
            return "high"
        if confidence >= 0.70 and margin >= 0.40:
            return "medium_high"
        if confidence >= 0.60 and margin >= 0.25:
            return "medium"
        return "low"

    topk_fine = group_metrics(
        rows,
        "topk_assist",
        lambda row: (
            f"{label_short(str(row['top1_label']))}|{row['confidence_tier']}|"
            f"{conf_margin_bin(row)}"
        ),
        min_rows=8,
    )
    print_group_table(
        "TOPK FINE GROUPS, possible promotion candidates",
        [row for row in topk_fine if float(row["top1_accuracy"]) >= 0.90],
        lambda row: (-row["top1_accuracy"], -row["rows"]),
    )
    print_group_table(
        "TOPK FINE GROUPS, possible manual-review candidates",
        [row for row in topk_fine if float(row["top3_hit_rate"]) < 0.90],
        lambda row: (row["top3_hit_rate"], -row["rows"]),
    )

    direct_fine = group_metrics(
        rows,
        "direct_top1",
        lambda row: (
            f"{label_short(str(row['top1_label']))}|{row['confidence_tier']}|"
            f"{label_short(str(row['top2_label']))}"
        ),
        min_rows=8,
    )
    print_group_table(
        "DIRECT FINE GROUPS, weakest auto-accept slices",
        [row for row in direct_fine if float(row["top1_accuracy"]) < 0.96],
        lambda row: (row["top1_accuracy"], -row["rows"]),
    )

    def scenario_s5(row: dict[str, object]) -> str:
        route = scenario_s3(row)
        if route == "topk_assist":
            label = label_short(str(row["top1_label"]))
            tier = str(row["confidence_tier"])
            bin_name = conf_margin_bin(row)
            if label == "纺织" and tier == "candidate" and bin_name in {"high", "medium_high"}:
                return "direct_top1"
            if label == "机器电气" and tier == "candidate" and bin_name == "high":
                return "direct_top1"
        return route

    print_summary(
        "S5: S3 + conservative topk promotions",
        route_summary(rows, scenario_s5),
    )


if __name__ == "__main__":
    main()
