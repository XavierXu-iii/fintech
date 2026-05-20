from __future__ import annotations

import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline


warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
HF_DATA = PROJECT_ROOT / "data" / "hf_data" / "product_to_cn_code_manual_selected.csv"
OUT = SPLIT_DIR / "hf_strategy_experiment_results.json"

RELIABILITY_WEIGHTS = {
    "high": 1.0,
    "medium": 0.7,
    "medium_review_recommended": 0.45,
    "low_for_exact_code_medium_for_primary_class": 0.35,
    "manual_medium": 0.7,
    "manual_low_review_recommended": 0.25,
}


def read_split(name: str) -> pd.DataFrame:
    frame = pd.read_csv(SPLIT_DIR / name, encoding="utf-8-sig")
    frame = frame.dropna(subset=["llm_text", "silver_label"]).copy()
    frame["row_id"] = frame["row_id"].astype(str)
    frame["llm_text"] = frame["llm_text"].astype(str).str.strip()
    frame["silver_label"] = frame["silver_label"].astype(str).str.strip()
    return frame[(frame["llm_text"] != "") & (frame["silver_label"] != "")]


def find_shcode_workbook() -> Path:
    for path in PROJECT_ROOT.glob("*.xlsx"):
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        is_shcode = sheet.max_column >= 5 and sheet.max_row > 1000
        workbook.close()
        if is_shcode:
            return path
    raise FileNotFoundError("shcode workbook not found")


def clean_hs_code(value: object) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text) or re.fullmatch(r"\d+\.\d+", text):
        return text.split(".")[0]
    return re.sub(r"\D", "", text)


def chapter_to_big_class() -> dict[str, str]:
    workbook = openpyxl.load_workbook(find_shcode_workbook(), read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    counter: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if len(row) >= 4 and row[1] and row[3]:
            code = clean_hs_code(row[3])
            if len(code) >= 2:
                counter[code[:2]][str(row[1]).strip()] += 1
    workbook.close()
    return {chapter: counts.most_common(1)[0][0] for chapter, counts in counter.items()}


def clean_hf_text(value: object) -> str:
    text = str(value)
    text = re.sub(r"^\s*What\s+is\s+the\s+HTS\s+US\s+Code\s+for\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\?\s*$", "", text).strip()
    text = re.sub(r"\s+from\s+China\s*$", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_hf(allowed_labels: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(HF_DATA, encoding="utf-8-sig")
    chap_map = chapter_to_big_class()
    frame["chapter_norm"] = frame.apply(
        lambda row: str(row.get("final_cn_chapter") or str(row.get("final_cn_code", ""))[:2]).strip().zfill(2),
        axis=1,
    )
    frame["silver_label"] = frame["chapter_norm"].map(chap_map).fillna("")
    frame["llm_text"] = frame["product_description"].map(clean_hf_text)
    frame["final_cn_name_text"] = frame["final_cn_name"].fillna("").astype(str).str.strip()
    frame["sample_weight"] = frame["final_reliability"].map(RELIABILITY_WEIGHTS).fillna(0.3)
    frame = frame[(frame["silver_label"].isin(allowed_labels)) & (frame["llm_text"].astype(str).str.strip() != "")]
    return frame


def build_model(c_value: float = 4.0, word_ngram: tuple[int, int] = (1, 2), char_ngram: tuple[int, int] = (3, 5)) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=word_ngram,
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
                    ngram_range=char_ngram,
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
        random_state=20260512,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def metrics_from_proba(y_true: list[str], classes: list[str], probs) -> dict[str, float]:
    top_k = []
    for row in probs:
        order = row.argsort()[::-1][:3]
        top_k.append([classes[idx] for idx in order])
    y_pred = [row[0] for row in top_k]
    labels = sorted(set(y_true))
    return {
        "top1": round(accuracy_score(y_true, y_pred), 6),
        "top2": round(sum(true in pred[:2] for true, pred in zip(y_true, top_k)) / len(y_true), 6),
        "top3": round(sum(true in pred[:3] for true, pred in zip(y_true, top_k)) / len(y_true), 6),
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 6),
        "weighted_f1": round(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0), 6),
    }


def fit_model(frame: pd.DataFrame, weights: list[float], c_value: float) -> Pipeline:
    model = build_model(c_value=c_value)
    model.fit(frame["llm_text"].tolist(), frame["silver_label"].tolist(), classifier__sample_weight=weights)
    return model


def evaluate_model(name: str, model: Pipeline, test: pd.DataFrame, train_rows: int, extra: dict[str, object] | None = None) -> dict[str, object]:
    probs = model.predict_proba(test["llm_text"].tolist())
    classes = list(model.named_steps["classifier"].classes_)
    result: dict[str, object] = {
        "name": name,
        "train_rows": train_rows,
        "classes": len(classes),
        **metrics_from_proba(test["silver_label"].tolist(), classes, probs),
    }
    if extra:
        result.update(extra)
    return result


def aligned_proba(model: Pipeline, test: pd.DataFrame, target_classes: list[str]):
    model_classes = list(model.named_steps["classifier"].classes_)
    raw = model.predict_proba(test["llm_text"].tolist())
    index = {label: idx for idx, label in enumerate(model_classes)}
    aligned = []
    for row in raw:
        aligned.append([row[index[label]] if label in index else 0.0 for label in target_classes])
    import numpy as np

    return np.array(aligned)


def main() -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    silver = read_split("silver_labeled_train.csv")
    test = read_split("silver_labeled_test_gold.csv")
    hf = load_hf(set(silver["silver_label"].unique()))

    results: list[dict[str, object]] = []
    trained: dict[str, Pipeline] = {}

    silver_variants = [
        ("silver_C4", 4.0),
        ("silver_C8", 8.0),
        ("silver_C12", 12.0),
    ]
    for name, c_value in silver_variants:
        model = fit_model(silver, [1.0] * len(silver), c_value)
        trained[name] = model
        results.append(evaluate_model(name, model, test, len(silver), {"c_value": c_value, "source": "silver"}))

    hf_sets = {
        "hf_high": hf[hf["final_reliability"] == "high"].copy(),
        "hf_high_medium": hf[hf["final_reliability"].isin(["high", "medium"])].copy(),
        "hf_big_class_ok": hf[hf["big_class_training_ok"].astype(str) == "True"].copy(),
    }
    for set_name, hf_part in hf_sets.items():
        for c_value in [4.0, 8.0]:
            for silver_weight in [1.5, 2.0, 3.0, 4.0]:
                silver_part = silver.copy()
                silver_part["sample_weight"] = silver_weight
                hf_train = hf_part[["llm_text", "silver_label", "sample_weight"]].copy()
                train = pd.concat([silver_part[["llm_text", "silver_label", "sample_weight"]], hf_train], ignore_index=True)
                name = f"{set_name}_C{c_value:g}_sw{silver_weight:g}"
                model = fit_model(train, train["sample_weight"].astype(float).tolist(), c_value)
                if name in {"hf_high_medium_C4_sw2", "hf_high_medium_C8_sw3", "hf_high_C8_sw3"}:
                    trained[name] = model
                results.append(
                    evaluate_model(
                        name,
                        model,
                        test,
                        len(train),
                        {
                            "source": set_name,
                            "c_value": c_value,
                            "silver_weight": silver_weight,
                            "hf_rows": int(len(hf_part)),
                        },
                    )
                )

    # Chinese product-name prototypes from HF final_cn_name, kept low-weight.
    hf_proto = hf[hf["final_reliability"].isin(["high", "medium"])].copy()
    proto_rows = hf_proto[hf_proto["final_cn_name_text"] != ""][["final_cn_name_text", "silver_label"]].rename(
        columns={"final_cn_name_text": "llm_text"}
    )
    proto_rows["sample_weight"] = 0.25
    base_hf = hf_proto[["llm_text", "silver_label", "sample_weight"]].copy()
    for silver_weight in [2.0, 3.0]:
        silver_part = silver.copy()
        silver_part["sample_weight"] = silver_weight
        train = pd.concat([silver_part[["llm_text", "silver_label", "sample_weight"]], base_hf, proto_rows], ignore_index=True)
        name = f"hf_high_medium_plus_cnname_C8_sw{silver_weight:g}"
        model = fit_model(train, train["sample_weight"].astype(float).tolist(), 8.0)
        trained[name] = model
        results.append(
            evaluate_model(
                name,
                model,
                test,
                len(train),
                {
                    "source": "hf_high_medium_plus_cnname",
                    "c_value": 8.0,
                    "silver_weight": silver_weight,
                    "hf_rows": int(len(hf_proto)),
                    "prototype_rows": int(len(proto_rows)),
                },
            )
        )

    # Probability ensembles: use HF as an auxiliary model rather than a direct data pool.
    import numpy as np

    target_classes = list(trained["silver_C8"].named_steps["classifier"].classes_)
    y_true = test["silver_label"].tolist()
    ensemble_sources = [
        ("silver_C8", "hf_high_medium_C4_sw2"),
        ("silver_C8", "hf_high_medium_C8_sw3"),
        ("silver_C8", "hf_high_C8_sw3"),
        ("silver_C12", "hf_high_medium_C8_sw3"),
    ]
    for left, right in ensemble_sources:
        if left not in trained or right not in trained:
            continue
        left_probs = aligned_proba(trained[left], test, target_classes)
        right_probs = aligned_proba(trained[right], test, target_classes)
        for left_weight in [0.25, 0.4, 0.5, 0.6, 0.75]:
            probs = left_weight * left_probs + (1 - left_weight) * right_probs
            result = {
                "name": f"ensemble_{left}_{right}_lw{left_weight:g}",
                "train_rows": None,
                "classes": len(target_classes),
                "source": "probability_ensemble",
                "left_model": left,
                "right_model": right,
                "left_weight": left_weight,
                **metrics_from_proba(y_true, target_classes, probs),
            }
            results.append(result)

    results = sorted(results, key=lambda row: (row["top1"], row["macro_f1"], row["top3"]), reverse=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results[:15], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
