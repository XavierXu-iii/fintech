from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

import experiment_hf_strategies as exp  # noqa: E402


warnings.filterwarnings("ignore")

OUT = PROJECT_ROOT / "outputs" / "llm_labeling_splits" / "hf_supervised_upper_bound_report.json"


BANDS = [
    ("auto_high", 0.90, 0.75),
    ("auto_normal", 0.75, 0.45),
    ("review_candidate", 0.50, 0.20),
    ("must_review", None, None),
]


def build_model(c_value: float = 8.0) -> Pipeline:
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
        random_state=20260513,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def metrics_from_proba(y_true: list[str], classes: list[str], probs: np.ndarray) -> dict[str, float]:
    order = np.argsort(-probs, axis=1)
    y_pred = [classes[idx] for idx in order[:, 0]]
    return {
        "top1": round(float(accuracy_score(y_true, y_pred)), 6),
        "top2": round(float(np.mean([true in [classes[idx] for idx in row[:2]] for true, row in zip(y_true, order)])), 6),
        "top3": round(float(np.mean([true in [classes[idx] for idx in row[:3]] for true, row in zip(y_true, order)])), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
    }


def band_name(confidence: float, margin: float) -> str:
    for name, min_conf, min_margin in BANDS:
        if min_conf is None or (confidence >= min_conf and margin >= min_margin):
            return name
    return BANDS[-1][0]


def band_report(y_true: list[str], classes: list[str], probs: np.ndarray) -> list[dict[str, object]]:
    order = np.argsort(-probs, axis=1)
    p1 = probs[np.arange(len(probs)), order[:, 0]]
    p2 = probs[np.arange(len(probs)), order[:, 1]] if probs.shape[1] > 1 else np.zeros(len(probs))
    margin = p1 - p2
    pred = np.array([classes[idx] for idx in order[:, 0]])
    true = np.array(y_true)
    assigned = np.array([band_name(float(conf), float(gap)) for conf, gap in zip(p1, margin)])

    report = []
    for name, min_conf, min_margin in BANDS:
        mask = assigned == name
        count = int(mask.sum())
        report.append(
            {
                "band": name,
                "rule": (
                    "fallback"
                    if min_conf is None
                    else f"top1_confidence >= {min_conf} and top1_top2_margin >= {min_margin}"
                ),
                "rows": count,
                "coverage": round(count / len(true), 6) if len(true) else 0.0,
                "accuracy": round(float((pred[mask] == true[mask]).mean()), 6) if count else None,
                "avg_confidence": round(float(p1[mask].mean()), 6) if count else None,
                "avg_margin": round(float(margin[mask].mean()), 6) if count else None,
            }
        )
    return report


def cumulative_auto(bands: list[dict[str, object]]) -> list[dict[str, object]]:
    auto_rows = 0
    weighted_correct = 0.0
    total = sum(int(row["rows"]) for row in bands)
    out = []
    for row in bands:
        if row["band"] == "must_review":
            continue
        rows = int(row["rows"])
        acc = row["accuracy"] or 0.0
        auto_rows += rows
        weighted_correct += rows * float(acc)
        out.append(
            {
                "accept_through_band": row["band"],
                "auto_rows": auto_rows,
                "auto_coverage": round(auto_rows / total, 6) if total else 0.0,
                "auto_accuracy": round(weighted_correct / auto_rows, 6) if auto_rows else None,
                "review_rows": total - auto_rows,
            }
        )
    return out


def lowest_f1(y_true: list[str], y_pred: list[str]) -> list[dict[str, object]]:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows = []
    for label, values in report.items():
        if not isinstance(values, dict) or label in {"macro avg", "weighted avg"}:
            continue
        rows.append(
            {
                "label": label,
                "f1": round(float(values["f1-score"]), 6),
                "support": int(values["support"]),
                "precision": round(float(values["precision"]), 6),
                "recall": round(float(values["recall"]), 6),
            }
        )
    rows.sort(key=lambda row: (row["f1"], row["support"]))
    return rows[:8]


def evaluate_subset(name: str, frame) -> dict[str, object]:
    counts = frame["silver_label"].value_counts()
    eligible_labels = set(counts[counts >= 20].index)
    data = frame[frame["silver_label"].isin(eligible_labels)].copy()
    train_x, test_x, train_y, test_y = train_test_split(
        data["llm_text"],
        data["silver_label"],
        test_size=0.2,
        random_state=20260513,
        stratify=data["silver_label"],
    )

    model = build_model()
    model.fit(train_x.tolist(), train_y.tolist())
    probs = model.predict_proba(test_x.tolist())
    classes = list(model.named_steps["classifier"].classes_)
    top1_pred = [classes[idx] for idx in np.argsort(-probs, axis=1)[:, 0]]
    bands = band_report(test_y.tolist(), classes, probs)
    return {
        "name": name,
        "rows_after_min20": int(len(data)),
        "classes": int(data["silver_label"].nunique()),
        "train_rows": int(len(train_x)),
        "test_rows": int(len(test_x)),
        "label_counts_top8": data["silver_label"].value_counts().head(8).to_dict(),
        "metrics": metrics_from_proba(test_y.tolist(), classes, probs),
        "bands": bands,
        "cumulative_auto_accept": cumulative_auto(bands),
        "lowest_f1": lowest_f1(test_y.tolist(), top1_pred),
    }


def main() -> None:
    silver = exp.read_split("silver_labeled_train.csv")
    hf = exp.load_hf(set(silver["silver_label"].unique())).copy()
    for column in ["preserve_multi_codes", "exact_code_training_ok", "big_class_training_ok"]:
        hf[column + "_bool"] = hf[column].astype(str).str.lower().eq("true")

    subsets = {
        "strict_high_single_exact_ok": hf[
            (hf["final_reliability"] == "high")
            & (hf["final_selection_source"] == "mapped_single_cn_code")
            & (~hf["preserve_multi_codes_bool"])
            & (hf["exact_code_training_ok_bool"])
        ],
        "high_medium_single_or_same_chapter": hf[hf["final_reliability"].isin(["high", "medium"])],
        "big_class_training_ok_wide": hf[hf["big_class_training_ok_bool"]],
    }
    report = {name: evaluate_subset(name, frame) for name, frame in subsets.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
