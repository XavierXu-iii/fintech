from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

import experiment_hf_strategies as exp  # noqa: E402


SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
DEFAULT_PRED = SPLIT_DIR / "trained_hf_ensemble_top3_test_output.jsonl"
DEFAULT_REPORT = SPLIT_DIR / "trained_hf_ensemble_eval_report.json"
DEFAULT_SUMMARY = SPLIT_DIR / "trained_hf_ensemble_training_summary.json"
EVALUATE_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_llm_labeling.py"


ENSEMBLE_CONFIG = {
    "silver_C12": 0.50,
    "hf_high_medium_C8_silver3": 0.30,
    "hf_big_class_ok_C4_silver4": 0.20,
}


def combined_hf_train(silver: pd.DataFrame, hf_part: pd.DataFrame, silver_weight: float) -> tuple[pd.DataFrame, list[float]]:
    silver_part = silver.copy()
    silver_part["sample_weight"] = silver_weight
    train = pd.concat(
        [
            silver_part[["llm_text", "silver_label", "sample_weight"]],
            hf_part[["llm_text", "silver_label", "sample_weight"]],
        ],
        ignore_index=True,
    )
    return train, train["sample_weight"].astype(float).tolist()


def align_probabilities(model, test: pd.DataFrame, target_classes: list[str]):
    return exp.aligned_proba(model, test, target_classes)


def make_payload(row_id: int, labels: list[str], probs, top_n: int) -> dict[str, object]:
    order = probs.argsort()[::-1][:top_n]
    top_k = []
    for rank, idx in enumerate(order, start=1):
        top_k.append(
            {
                "rank": rank,
                "hs_big_class": labels[idx],
                "confidence": round(float(probs[idx]), 6),
                "reason": "银标签模型、HF高/中可信模型、HF宽口径大类模型的加权概率融合结果。",
            }
        )
    top1 = top_k[0]["confidence"]
    top2 = top_k[1]["confidence"] if len(top_k) > 1 else 0.0
    margin = float(top1) - float(top2)
    need_review = bool(top1 < 0.45 or margin < 0.08)
    return {
        "row_id": int(row_id),
        "top_k_predictions": top_k,
        "need_human_review": need_review,
        "excluded_candidate": False,
        "risk_level": "待人工复核" if need_review else "普通关注",
        "reason": (
            f"HF融合模型预测：top1 confidence={top1:.6f}, top1/top2 margin={margin:.6f}；"
            "未做保险除外规则判定。"
        ),
    }


def run_evaluation(pred_path: Path, gold_path: Path, report_path: Path) -> dict[str, object]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [sys.executable, str(EVALUATE_SCRIPT), str(pred_path), "--gold", str(gold_path), "--out", str(report_path)],
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env=env,
    )
    return json.loads(completed.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-out", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--top-n", type=int, default=3)
    args = parser.parse_args()

    silver = exp.read_split("silver_labeled_train.csv")
    test = exp.read_split("silver_labeled_test_gold.csv")
    hf = exp.load_hf(set(silver["silver_label"].unique()))

    hf_high_medium = hf[hf["final_reliability"].isin(["high", "medium"])].copy()
    hf_big_class_ok = hf[hf["big_class_training_ok"].astype(str) == "True"].copy()

    silver_model = exp.fit_model(silver, [1.0] * len(silver), 12.0)
    hm_train, hm_weights = combined_hf_train(silver, hf_high_medium, 3.0)
    hm_model = exp.fit_model(hm_train, hm_weights, 8.0)
    big_train, big_weights = combined_hf_train(silver, hf_big_class_ok, 4.0)
    big_model = exp.fit_model(big_train, big_weights, 4.0)

    target_classes = list(silver_model.named_steps["classifier"].classes_)
    silver_probs = align_probabilities(silver_model, test, target_classes)
    hm_probs = align_probabilities(hm_model, test, target_classes)
    big_probs = align_probabilities(big_model, test, target_classes)
    probs = (
        ENSEMBLE_CONFIG["silver_C12"] * silver_probs
        + ENSEMBLE_CONFIG["hf_high_medium_C8_silver3"] * hm_probs
        + ENSEMBLE_CONFIG["hf_big_class_ok_C4_silver4"] * big_probs
    )

    args.pred_out.parent.mkdir(parents=True, exist_ok=True)
    with args.pred_out.open("w", encoding="utf-8") as file:
        for row, row_probs in zip(test.itertuples(index=False), probs):
            file.write(
                json.dumps(
                    make_payload(int(row.row_id), target_classes, row_probs, max(1, args.top_n)),
                    ensure_ascii=False,
                )
                + "\n"
            )

    report = run_evaluation(args.pred_out, SPLIT_DIR / "silver_labeled_test_gold.csv", args.report_out)
    summary = {
        "ensemble_config": ENSEMBLE_CONFIG,
        "top_n": int(max(1, args.top_n)),
        "silver_rows": int(len(silver)),
        "hf_high_medium_rows": int(len(hf_high_medium)),
        "hf_big_class_ok_rows": int(len(hf_big_class_ok)),
        "test_rows": int(len(test)),
        "classes": int(len(target_classes)),
        "prediction_output": str(args.pred_out),
        "evaluation_report": str(args.report_out),
        "evaluation": report,
    }
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "silver_rows": summary["silver_rows"],
                "hf_high_medium_rows": summary["hf_high_medium_rows"],
                "hf_big_class_ok_rows": summary["hf_big_class_ok_rows"],
                "test_rows": summary["test_rows"],
                "top1_accuracy": report["top1_accuracy"],
                "top2_accuracy": report["top2_accuracy"],
                "top3_accuracy": report["top3_accuracy"],
                "top1_macro_f1": report["top1_macro_f1"],
                "top1_weighted_f1": report["top1_weighted_f1"],
                "prediction_output": str(args.pred_out),
                "evaluation_report": str(args.report_out),
                "training_summary": str(args.summary_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
