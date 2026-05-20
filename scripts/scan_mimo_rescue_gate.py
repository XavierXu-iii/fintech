from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from learn_per_label_router_thresholds import (  # noqa: E402
    load_gold,
    load_predictions,
    make_routed_rows,
    route_metrics,
)
from route_topk_predictions import load_guard_config  # noqa: E402


def load_mimo_top1() -> dict[int, str]:
    out = {}
    for payload in load_predictions(SPLIT_DIR / "mimo_silver_all_output.jsonl"):
        topk = sorted(payload["top_k_predictions"], key=lambda item: int(item.get("rank", 999)))
        if topk:
            out[int(payload["row_id"])] = str(topk[0]["hs_big_class"]).strip()
    return out


def apply_gate(
    rows: list[dict[str, Any]],
    mimo_top1: dict[int, str],
    base_margin: float,
    rescue_margin: float,
    rescue_conf: float,
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        routed = dict(row)
        if row["base_route"] == "direct_top1":
            direct = row["top1_top2_margin"] >= base_margin
            rescue = (
                mimo_top1.get(row["row_id"]) == row["top1_label"]
                and row["top1_top2_margin"] >= rescue_margin
                and row["top1_confidence"] >= rescue_conf
            )
            routed["route"] = "direct_top1" if direct or rescue else "topk_assist"
        else:
            routed["route"] = row["base_route"]
        out.append(routed)
    return out


def main() -> None:
    guard_config = load_guard_config(SPLIT_DIR / "router_refined_targeted_topk_config.json")
    mimo_top1 = load_mimo_top1()
    test_rows = make_routed_rows(
        load_predictions(SPLIT_DIR / "trained_hf_ensemble_top5_test_output.jsonl"),
        load_gold(SPLIT_DIR / "silver_labeled_test_gold.csv"),
        guard_config,
        5,
    )
    results = []
    for rescue_margin in [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92]:
        for rescue_conf in [0.85, 0.88, 0.90, 0.92, 0.94, 0.96]:
            routed = apply_gate(
                test_rows,
                mimo_top1,
                base_margin=0.933,
                rescue_margin=rescue_margin,
                rescue_conf=rescue_conf,
            )
            summary = route_metrics(routed)["operating_summary"]
            results.append(
                {
                    "base_margin": 0.933,
                    "rescue_margin": rescue_margin,
                    "rescue_confidence": rescue_conf,
                    **summary,
                }
            )
    results = sorted(
        results,
        key=lambda row: (
            row["auto_accept_top1_accuracy"] >= 0.99,
            row["auto_accept_rows"],
            row["auto_accept_top1_accuracy"],
        ),
        reverse=True,
    )
    out = SPLIT_DIR / "mimo_rescue_gate_scan.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results[:15], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
