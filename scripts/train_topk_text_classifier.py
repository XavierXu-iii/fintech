from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from collections import Counter, defaultdict

import openpyxl
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion, Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
DEFAULT_TRAIN = SPLIT_DIR / "silver_labeled_train.csv"
DEFAULT_GOLD = SPLIT_DIR / "silver_labeled_test_gold.csv"
DEFAULT_PRED = SPLIT_DIR / "trained_top3_test_output.jsonl"
DEFAULT_REPORT = SPLIT_DIR / "trained_top3_eval_report.json"
DEFAULT_RETRIEVAL = SPLIT_DIR / "trained_retrieval_neighbors_test.jsonl"
DEFAULT_HF_DATA = PROJECT_ROOT / "data" / "hf_data" / "product_to_cn_code_manual_selected.csv"
DEFAULT_AUG_PRED = SPLIT_DIR / "trained_hf_augmented_top3_test_output.jsonl"
DEFAULT_AUG_REPORT = SPLIT_DIR / "trained_hf_augmented_eval_report.json"
DEFAULT_AUG_RETRIEVAL = SPLIT_DIR / "trained_hf_augmented_retrieval_neighbors_test.jsonl"
DEFAULT_AUG_SUMMARY = SPLIT_DIR / "trained_hf_augmented_training_summary.json"
EVALUATE_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_llm_labeling.py"

RELIABILITY_WEIGHTS = {
    "high": 1.0,
    "medium": 0.7,
    "medium_review_recommended": 0.45,
    "low_for_exact_code_medium_for_primary_class": 0.35,
    "manual_medium": 0.7,
    "manual_low_review_recommended": 0.25,
}


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"row_id", "llm_text", "silver_label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    frame = frame.dropna(subset=["llm_text", "silver_label"]).copy()
    frame["llm_text"] = frame["llm_text"].astype(str).str.strip()
    frame["silver_label"] = frame["silver_label"].astype(str).str.strip()
    frame = frame[(frame["llm_text"] != "") & (frame["silver_label"] != "")]
    if frame.empty:
        raise ValueError(f"{path} has no usable rows")
    return frame


def build_model(c_value: float) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    lowercase=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        n_jobs=None,
        random_state=20260511,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def find_shcode_workbook() -> Path:
    for path in PROJECT_ROOT.glob("*.xlsx"):
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        is_shcode = sheet.max_column >= 5 and sheet.max_row > 1000
        workbook.close()
        if is_shcode:
            return path
    raise FileNotFoundError("Could not find shcode workbook in project root")


def clean_hs_code(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return text.split(".")[0]
    if re.fullmatch(r"\d+\.\d+", text):
        return text.split(".")[0]
    return re.sub(r"\D", "", text)


def load_chapter_to_big_class() -> dict[str, str]:
    shcode_path = find_shcode_workbook()
    chapter_counter: defaultdict[str, Counter[str]] = defaultdict(Counter)
    workbook = openpyxl.load_workbook(shcode_path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if len(row) < 4 or row[1] is None or row[3] is None:
            continue
        code = clean_hs_code(row[3])
        if len(code) >= 2:
            chapter_counter[code[:2]][str(row[1]).strip()] += 1
    workbook.close()
    return {chapter: counts.most_common(1)[0][0] for chapter, counts in chapter_counter.items()}


def clean_hf_product_description(value: object) -> str:
    text = str(value)
    text = re.sub(r"^\s*What\s+is\s+the\s+HTS\s+US\s+Code\s+for\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\?\s*$", "", text).strip()
    text = re.sub(r"\s+from\s+China\s*$", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_hf_augmented_rows(
    path: Path,
    allowed_labels: set[str],
    reliability_mode: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    chapter_to_big = load_chapter_to_big_class()

    frame["chapter_norm"] = frame.apply(
        lambda row: str(row.get("final_cn_chapter") or str(row.get("final_cn_code", ""))[:2]).strip().zfill(2),
        axis=1,
    )
    frame["silver_label"] = frame["chapter_norm"].map(chapter_to_big).fillna("")
    frame["llm_text"] = frame["product_description"].map(clean_hf_product_description)
    frame["row_id"] = "hf:" + frame["record_id"].astype(str)
    frame["sample_weight"] = frame["final_reliability"].map(RELIABILITY_WEIGHTS).fillna(0.3)

    frame = frame[(frame["silver_label"].isin(allowed_labels)) & (frame["llm_text"].astype(str).str.strip() != "")]
    if reliability_mode == "high":
        frame = frame[frame["final_reliability"] == "high"]
    elif reliability_mode == "high_medium":
        frame = frame[frame["final_reliability"].isin(["high", "medium"])]
    elif reliability_mode == "big_class_ok":
        frame = frame[frame["big_class_training_ok"].astype(str) == "True"]
    else:
        raise ValueError(f"Unsupported reliability mode: {reliability_mode}")

    return frame[["row_id", "llm_text", "silver_label", "sample_weight", "final_reliability"]].copy()


def build_training_frame(
    silver_train: pd.DataFrame,
    use_hf: bool,
    hf_path: Path,
    reliability_mode: str,
    silver_weight: float,
) -> tuple[pd.DataFrame, list[float], dict[str, object]]:
    silver = silver_train[["row_id", "llm_text", "silver_label"]].copy()
    silver["row_id"] = silver["row_id"].astype(str)
    silver["source"] = "silver"
    silver["sample_weight"] = silver_weight
    silver["final_reliability"] = "silver"

    hf = pd.DataFrame(columns=["row_id", "llm_text", "silver_label", "sample_weight", "source", "final_reliability"])
    if use_hf:
        hf = load_hf_augmented_rows(hf_path, set(silver["silver_label"].unique()), reliability_mode)
        hf["source"] = "hf"

    combined = pd.concat(
        [
            silver[["row_id", "llm_text", "silver_label", "sample_weight", "source", "final_reliability"]],
            hf[["row_id", "llm_text", "silver_label", "sample_weight", "source", "final_reliability"]],
        ],
        ignore_index=True,
    )
    combined["sample_weight"] = combined["sample_weight"].astype(float)
    summary = {
        "use_hf_augmentation": use_hf,
        "hf_path": str(hf_path) if use_hf else None,
        "hf_reliability_mode": reliability_mode if use_hf else None,
        "silver_weight": silver_weight,
        "silver_rows": int(len(silver)),
        "hf_rows": int(len(hf)),
        "combined_rows": int(len(combined)),
        "combined_classes": int(combined["silver_label"].nunique()),
        "hf_reliability_counts": hf["final_reliability"].value_counts().to_dict() if use_hf else {},
        "combined_label_counts": combined["silver_label"].value_counts().to_dict(),
    }
    return combined, combined["sample_weight"].tolist(), summary


def make_topk_payload(row_id: int, labels: list[str], probs: list[float], model_note: str) -> dict[str, object]:
    order = sorted(range(len(labels)), key=lambda idx: probs[idx], reverse=True)[:3]
    top_k = []
    for rank, idx in enumerate(order, start=1):
        confidence = round(float(probs[idx]), 6)
        top_k.append(
            {
                "rank": rank,
                "hs_big_class": labels[idx],
                "confidence": confidence,
                "reason": f"{model_note} 基于去 HS Code 后的货物描述给出的概率排序。",
            }
        )

    top1 = top_k[0]["confidence"] if top_k else 0.0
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
            f"训练基线预测：top1 confidence={top1:.6f}, top1/top2 margin={margin:.6f}；"
            "未做保险除外规则判定。"
        ),
    }


def write_predictions(model: Pipeline, test: pd.DataFrame, out_path: Path, model_note: str) -> None:
    labels = list(model.named_steps["classifier"].classes_)
    probabilities = model.predict_proba(test["llm_text"].tolist())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        for row, probs in zip(test.itertuples(index=False), probabilities):
            payload = make_topk_payload(int(row.row_id), labels, probs.tolist(), model_note)
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_retrieval_neighbors(model: Pipeline, train: pd.DataFrame, test: pd.DataFrame, out_path: Path, top_n: int) -> None:
    vectorizer = model.named_steps["features"]
    train_vectors = vectorizer.transform(train["llm_text"].tolist())
    test_vectors = vectorizer.transform(test["llm_text"].tolist())
    similarities = cosine_similarity(test_vectors, train_vectors)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        for test_idx, row in enumerate(test.itertuples(index=False)):
            ranked = similarities[test_idx].argsort()[::-1][:top_n]
            neighbors = []
            for rank, train_idx in enumerate(ranked, start=1):
                train_row = train.iloc[int(train_idx)]
                neighbors.append(
                    {
                        "rank": rank,
                        "train_row_id": str(train_row["row_id"]),
                        "silver_label": str(train_row["silver_label"]),
                        "similarity": round(float(similarities[test_idx, train_idx]), 6),
                        "llm_text": str(train_row["llm_text"]),
                    }
                )
            file.write(
                json.dumps(
                    {
                        "row_id": int(row.row_id),
                        "llm_text": str(row.llm_text),
                        "neighbors": neighbors,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def run_evaluation(pred_path: Path, gold_path: Path, report_path: Path) -> dict[str, object]:
    cmd = [
        sys.executable,
        str(EVALUATE_SCRIPT),
        str(pred_path),
        "--gold",
        str(gold_path),
        "--out",
        str(report_path),
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        cmd,
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env=env,
    )
    return json.loads(completed.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a TF-IDF text classifier and emit Top3 JSONL predictions.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--pred-out", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--retrieval-out", type=Path, default=DEFAULT_RETRIEVAL)
    parser.add_argument("--retrieval-top-n", type=int, default=5)
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--use-hf-augmentation", action="store_true")
    parser.add_argument("--hf-data", type=Path, default=DEFAULT_HF_DATA)
    parser.add_argument("--hf-reliability-mode", choices=["high", "high_medium", "big_class_ok"], default="high_medium")
    parser.add_argument("--silver-weight", type=float, default=1.0)
    parser.add_argument("--c-value", type=float, default=4.0)
    parser.add_argument("--training-summary-out", type=Path, default=None)
    parser.add_argument("--optimized-default-outputs", action="store_true")
    args = parser.parse_args()

    if args.optimized_default_outputs:
        args.use_hf_augmentation = True
        args.silver_weight = 2.0
        args.pred_out = DEFAULT_AUG_PRED
        args.report_out = DEFAULT_AUG_REPORT
        args.retrieval_out = DEFAULT_AUG_RETRIEVAL
        args.training_summary_out = DEFAULT_AUG_SUMMARY

    train = load_csv(args.train)
    test = load_csv(args.gold)
    combined_train, sample_weight, training_summary = build_training_frame(
        train,
        args.use_hf_augmentation,
        args.hf_data,
        args.hf_reliability_mode,
        args.silver_weight,
    )

    model = build_model(args.c_value)
    model.fit(
        combined_train["llm_text"].tolist(),
        combined_train["silver_label"].tolist(),
        classifier__sample_weight=sample_weight,
    )

    model_note = (
        "HF增强 TF-IDF word/char ngram LogisticRegression"
        if args.use_hf_augmentation
        else "TF-IDF word/char ngram LogisticRegression"
    )
    write_predictions(model, test, args.pred_out, model_note)
    report = run_evaluation(args.pred_out, args.gold, args.report_out)

    if not args.skip_retrieval:
        write_retrieval_neighbors(model, combined_train, test, args.retrieval_out, max(1, args.retrieval_top_n))

    if args.training_summary_out is not None:
        args.training_summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.training_summary_out.write_text(
            json.dumps({**training_summary, "evaluation": report}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary = {
        "train_rows": int(len(combined_train)),
        "silver_rows": training_summary["silver_rows"],
        "hf_rows": training_summary["hf_rows"],
        "test_rows": int(len(test)),
        "classes": int(combined_train["silver_label"].nunique()),
        "prediction_output": str(args.pred_out),
        "evaluation_report": str(args.report_out),
        "retrieval_output": None if args.skip_retrieval else str(args.retrieval_out),
        "training_summary_output": str(args.training_summary_out) if args.training_summary_out else None,
        "top1_accuracy": report.get("top1_accuracy"),
        "top2_accuracy": report.get("top2_accuracy"),
        "top3_accuracy": report.get("top3_accuracy"),
        "top1_macro_f1": report.get("top1_macro_f1"),
        "top1_weighted_f1": report.get("top1_weighted_f1"),
        "top1_top2_margin": report.get("top1_top2_margin"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
