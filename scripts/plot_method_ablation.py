from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"


RAW_METHODS = [
    {
        "method": "MiMo",
        "label": "MiMo\nLLM",
        "report": "mimo_silver_test_eval_report.json",
        "kind": "raw",
    },
    {
        "method": "Supervised",
        "label": "Supervised",
        "report": "trained_top3_eval_report.json",
        "kind": "raw",
    },
    {
        "method": "+ Augmentation",
        "label": "+ Aug.",
        "report": "trained_hf_augmented_eval_report.json",
        "kind": "raw",
    },
    {
        "method": "+ Ensemble",
        "label": "+ Ens.",
        "report": "trained_hf_ensemble_top5_eval_report.json",
        "kind": "raw",
        "top5": 0.975008,
    },
]


ROUTER_METHODS = [
    {
        "method": "Guarded",
        "label": "Guarded",
        "report": "trained_hf_ensemble_guarded_top5_router_report.json",
    },
    {
        "method": "Targeted",
        "label": "Targeted",
        "report": "trained_hf_ensemble_refined_targeted_top5_router_report.json",
    },
    {
        "method": "High-coverage 98.5",
        "label": "Recommended",
        "report": "trained_hf_ensemble_high_coverage_985_router_report.json",
    },
]


BUCKET_LABELS = {
    "auto_high": "High",
    "auto_normal": "Normal",
    "review_candidate": "Candidate",
    "must_review": "Review",
}


def load_json(name: str) -> dict:
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


def pct(value: float | None) -> float | None:
    return None if value is None else value * 100.0


def collect_rows() -> tuple[list[dict], list[dict], list[dict]]:
    raw_rows = []
    for item in RAW_METHODS:
        report = load_json(item["report"])
        raw_rows.append(
            {
                "stage": "classifier",
                "method": item["method"],
                "report": item["report"],
                "top1": report.get("top1_accuracy"),
                "top2": report.get("top2_accuracy"),
                "top3": report.get("top3_accuracy"),
                "top5": item.get("top5"),
                "macro_f1": report.get("top1_macro_f1"),
                "weighted_f1": report.get("top1_weighted_f1"),
            }
        )

    band_report = load_json("trained_hf_ensemble_banded_eval.json")
    cumulative_by_band = {
        row["accept_through_band"]: row for row in band_report.get("cumulative_auto_accept", [])
    }
    band_rows = []
    for row in band_report["bands"]:
        cumulative = cumulative_by_band.get(row["band"], {})
        band_rows.append(
            {
                "stage": "bucket",
                "method": BUCKET_LABELS.get(row["band"], row["band"]),
                "report": "trained_hf_ensemble_banded_eval.json",
                "band_rows": row["rows"],
                "band_coverage": row["coverage"],
                "band_accuracy": row["accuracy"],
                "avg_confidence": row["avg_confidence"],
                "avg_margin": row["avg_margin"],
                "cumulative_coverage": cumulative.get("auto_coverage"),
                "cumulative_accuracy": cumulative.get("auto_accuracy"),
            }
        )

    router_rows = []
    for item in ROUTER_METHODS:
        report = load_json(item["report"])
        summary = report["operating_summary"]
        router_rows.append(
            {
                "stage": "router",
                "method": item["method"],
                "report": item["report"],
                "direct_rows": summary["auto_accept_rows"],
                "direct_coverage": summary["auto_accept_coverage"],
                "direct_top1_accuracy": summary["auto_accept_top1_accuracy"],
                "topk_rows": summary["candidate_selection_rows"],
                "topk_coverage": summary["candidate_selection_coverage"],
                "topk_top5_hit_rate": summary.get("candidate_selection_top5_hit_rate"),
                "manual_rows": summary["manual_review_rows"],
                "manual_coverage": summary["manual_review_coverage"],
            }
        )

    return raw_rows, band_rows, router_rows


def write_csv(raw_rows: list[dict], band_rows: list[dict], router_rows: list[dict]) -> None:
    path = OUT_DIR / "method_ablation_metrics.csv"
    fields = [
        "stage",
        "method",
        "report",
        "top1",
        "top2",
        "top3",
        "top5",
        "macro_f1",
        "weighted_f1",
        "band_rows",
        "band_coverage",
        "band_accuracy",
        "avg_confidence",
        "avg_margin",
        "cumulative_coverage",
        "cumulative_accuracy",
        "direct_rows",
        "direct_coverage",
        "direct_top1_accuracy",
        "topk_rows",
        "topk_coverage",
        "topk_top5_hit_rate",
        "manual_rows",
        "manual_coverage",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in raw_rows + band_rows + router_rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.4,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def lighten(color: tuple[float, float, float], amount: float = 0.55) -> tuple[float, float, float]:
    return tuple(1 - (1 - channel) * amount for channel in color)


def plot(raw_rows: list[dict], band_rows: list[dict], router_rows: list[dict]) -> None:
    setup_style()

    fig = plt.figure(figsize=(10.6, 3.35), dpi=300)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.16, 0.96, 1.08], wspace=0.50)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[0, 2])

    black = (0.12, 0.12, 0.12)
    blue = (0.23, 0.49, 0.73)
    orange = (0.89, 0.47, 0.20)
    green = (0.22, 0.60, 0.45)
    grey = (0.55, 0.55, 0.55)

    # Panel a: classifier ablation.
    x = np.arange(len(raw_rows))
    width = 0.32
    top1 = np.array([pct(row["top1"]) for row in raw_rows])
    top3 = np.array([pct(row["top3"]) for row in raw_rows])
    labels = [item["label"] for item in RAW_METHODS]

    ax1.bar(x - width / 2, top1, width, color=black, label="Top-1", linewidth=0)
    ax1.bar(x + width / 2, top3, width, color=lighten(blue, 0.72), label="Top-3", linewidth=0)
    ax1.plot(x - width / 2, top1, color=black, lw=0.8, marker="o", ms=3)
    ax1.plot(x + width / 2, top3, color=blue, lw=0.8, marker="o", ms=3)

    deltas = [None] + [top1[i] - top1[i - 1] for i in range(1, len(top1))]
    for i, value in enumerate(top1):
        if deltas[i] is None:
            label = f"{value:.1f}"
        else:
            label = f"+{deltas[i]:.1f}"
        ax1.text(i - width / 2, value + 1.0, label, ha="center", va="bottom", fontsize=6.5)

    ax1.set_ylim(74, 99)
    ax1.set_ylabel("Agreement (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=1.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="0.9", lw=0.5)
    ax1.set_axisbelow(True)
    ax1.text(-0.17, 1.04, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")
    ax1.set_title("Classifier ablation", loc="left", pad=8)

    # Panel b: confidence/margin bucket stratification.
    bx = np.arange(len(band_rows))
    band_acc = np.array([pct(row["band_accuracy"]) for row in band_rows])
    band_cov = np.array([pct(row["band_coverage"]) for row in band_rows])
    band_labels = [row["method"] for row in band_rows]
    band_colors = [blue, lighten(blue, 0.70), orange, grey]

    ax2.bar(bx, band_acc, width=0.62, color=band_colors, linewidth=0)
    for i, (acc, cov) in enumerate(zip(band_acc, band_cov)):
        ax2.text(i, acc + 1.4, f"{acc:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax2.text(
            i,
            max(48.5, acc - 7.5),
            f"{cov:.1f}%\ncoverage",
            ha="center",
            va="center",
            fontsize=6.3,
            color="white" if i < 3 else "0.2",
        )

    ax2.set_ylim(45, 102)
    ax2.set_ylabel("Top-1 agreement (%)")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(band_labels, rotation=20, ha="right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="0.9", lw=0.5)
    ax2.set_axisbelow(True)
    ax2.text(-0.19, 1.04, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")
    ax2.set_title("Bucket stratification", loc="left", pad=8)

    # Panel c: router trade-off.
    router_labels = [item["label"] for item in ROUTER_METHODS]
    direct_cov = np.array([pct(row["direct_coverage"]) for row in router_rows])
    direct_acc = np.array([pct(row["direct_top1_accuracy"]) for row in router_rows])
    topk_cov = np.array([pct(row["topk_coverage"]) for row in router_rows])
    colors = [grey, blue, orange]

    for i, row in enumerate(router_rows):
        ax3.scatter(
            direct_cov[i],
            direct_acc[i],
            s=52 + topk_cov[i] * 2.2,
            color=colors[i],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        dx = -2.0 if i == 0 else 1.0
        dy = -0.18 if i == 0 else 0.08
        ax3.text(direct_cov[i] + dx, direct_acc[i] + dy, router_labels[i], fontsize=7)

    ax3.plot(direct_cov, direct_acc, color="0.55", lw=0.8, zorder=1)
    ax3.axhline(98.5, color=orange, lw=0.8, ls=(0, (3, 2)))
    ax3.text(31.0, 98.58, "98.5% target", color=orange, fontsize=6.5, va="bottom")

    ax3.set_xlim(27, 66)
    ax3.set_ylim(97.0, 99.25)
    ax3.set_xlabel("Direct auto-accept coverage (%)")
    ax3.set_ylabel("Direct Top-1 (%)")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="both", color="0.9", lw=0.5)
    ax3.set_axisbelow(True)
    ax3.text(-0.16, 1.04, "c", transform=ax3.transAxes, fontsize=10, fontweight="bold")
    ax3.set_title("Router operating points", loc="left", pad=8)

    # Size legend for Top-k share.
    for share in [25, 35, 50]:
        ax3.scatter([], [], s=52 + share * 2.2, color="0.7", edgecolor="white", label=f"{share}% Top-k")
    legend = ax3.legend(
        frameon=False,
        title="Bubble area",
        loc="lower left",
        bbox_to_anchor=(0.0, 0.00),
        handletextpad=1.0,
        labelspacing=0.65,
    )
    legend.get_title().set_fontsize(7)

    fig.text(
        0.01,
        0.01,
        "Evaluation: 3,081 silver-labelled test rows. Bucket panel uses confidence/margin bands; bubble area indicates Top-k review share.",
        fontsize=6.5,
        color="0.35",
    )

    fig.savefig(
        OUT_DIR / "method_ablation_nature_style.png",
        bbox_inches="tight",
        pad_inches=0.05,
        dpi=600,
    )
    fig.savefig(OUT_DIR / "method_ablation_nature_style.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "method_ablation_nature_style.svg", bbox_inches="tight", pad_inches=0.05)


def main() -> None:
    raw_rows, band_rows, router_rows = collect_rows()
    write_csv(raw_rows, band_rows, router_rows)
    plot(raw_rows, band_rows, router_rows)


if __name__ == "__main__":
    main()
