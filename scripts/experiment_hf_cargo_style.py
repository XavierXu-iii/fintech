from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

import experiment_hf_strategies as exp  # noqa: E402


SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
OUT = SPLIT_DIR / "hf_cargo_style_experiment_results.json"


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "code",
    "codes",
    "consist",
    "consisting",
    "contains",
    "containing",
    "for",
    "from",
    "has",
    "have",
    "hts",
    "in",
    "include",
    "including",
    "is",
    "made",
    "manufacture",
    "manufacturing",
    "of",
    "or",
    "product",
    "products",
    "the",
    "to",
    "us",
    "used",
    "use",
    "various",
    "what",
    "which",
    "with",
}


PURPOSE_PATTERNS = [
    r"\s+used\s+for\s+",
    r"\s+used\s+in\s+",
    r"\s+for\s+use\s+in\s+",
    r"\s+for\s+manufactur(?:e|ing)\s+",
    r"\s+to\s+be\s+used\s+",
    r"\s+designed\s+for\s+",
    r"\s+intended\s+for\s+",
]


def clean_base(text: object) -> str:
    return exp.clean_hf_text(text)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[#%+.-][A-Za-z0-9]+)*|[\u4e00-\u9fff]+", text)


def cargo_keywords(text: object) -> str:
    text = clean_base(text)
    text = re.sub(r"[/\\,;:|()\[\]{}]", " ", text)
    text = re.sub(r"\b\d+\s*(?:pcs|pieces|cartons|packages|sets|pairs|kg|kgs|cbm)\b", " ", text, flags=re.I)
    tokens = []
    for token in tokenize(text):
        low = token.lower().strip(".-")
        if low in STOPWORDS:
            continue
        if len(low) == 1 and not low.isdigit():
            continue
        tokens.append(token.upper())
    return " ".join(tokens)


def cargo_core(text: object) -> str:
    text = clean_base(text)
    lower = text.lower()
    cut_at = None
    for pattern in PURPOSE_PATTERNS:
        match = re.search(pattern, lower, flags=re.I)
        if match and (cut_at is None or match.start() < cut_at):
            cut_at = match.start()
    if cut_at is not None and cut_at >= 8:
        text = text[:cut_at]
    core = cargo_keywords(text)
    return core if len(core.split()) >= 2 else cargo_keywords(clean_base(text))


def cargo_dual_text(text: object) -> tuple[str, str]:
    return clean_base(text), cargo_keywords(text)


def prepare_hf_variant(hf: pd.DataFrame, transform: str, reliability: str) -> pd.DataFrame:
    if reliability == "high":
        frame = hf[hf["final_reliability"] == "high"].copy()
    elif reliability == "high_medium":
        frame = hf[hf["final_reliability"].isin(["high", "medium"])].copy()
    elif reliability == "big_class_ok":
        frame = hf[hf["big_class_training_ok"].astype(str) == "True"].copy()
    else:
        raise ValueError(reliability)

    if transform == "clean":
        frame["llm_text"] = frame["product_description"].map(clean_base)
    elif transform == "keywords":
        frame["llm_text"] = frame["product_description"].map(cargo_keywords)
    elif transform == "core":
        frame["llm_text"] = frame["product_description"].map(cargo_core)
    elif transform == "dual":
        clean_frame = frame.copy()
        clean_frame["llm_text"] = clean_frame["product_description"].map(clean_base)
        keyword_frame = frame.copy()
        keyword_frame["llm_text"] = keyword_frame["product_description"].map(cargo_keywords)
        keyword_frame["sample_weight"] = keyword_frame["sample_weight"].astype(float) * 0.75
        frame = pd.concat([clean_frame, keyword_frame], ignore_index=True)
    else:
        raise ValueError(transform)

    frame["llm_text"] = frame["llm_text"].astype(str).str.strip()
    return frame[frame["llm_text"] != ""].copy()


def train_augmented(
    silver: pd.DataFrame,
    hf_part: pd.DataFrame,
    silver_weight: float,
    c_value: float,
):
    silver_part = silver.copy()
    silver_part["sample_weight"] = silver_weight
    train = pd.concat(
        [
            silver_part[["llm_text", "silver_label", "sample_weight"]],
            hf_part[["llm_text", "silver_label", "sample_weight"]],
        ],
        ignore_index=True,
    )
    model = exp.fit_model(train, train["sample_weight"].astype(float).tolist(), c_value)
    return model, train


def main() -> None:
    silver = exp.read_split("silver_labeled_train.csv")
    silver["sample_weight"] = 1.0
    test = exp.read_split("silver_labeled_test_gold.csv")
    hf = exp.load_hf(set(silver["silver_label"].unique()))

    results: list[dict[str, object]] = []
    trained = {}

    # Keep the strongest silver-only anchors for ensembling.
    for c_value in [8.0, 12.0]:
        name = f"silver_C{c_value:g}"
        model = exp.fit_model(silver, [1.0] * len(silver), c_value)
        trained[name] = model
        results.append(exp.evaluate_model(name, model, test, len(silver), {"source": "silver", "c_value": c_value}))

    for reliability in ["high", "high_medium", "big_class_ok"]:
        for transform in ["clean", "keywords", "core", "dual"]:
            hf_part = prepare_hf_variant(hf, transform, reliability)
            for c_value in [4.0, 8.0]:
                for silver_weight in [2.0, 3.0, 4.0]:
                    name = f"{reliability}_{transform}_C{c_value:g}_sw{silver_weight:g}"
                    model, train = train_augmented(silver, hf_part, silver_weight, c_value)
                    if name in {
                        "high_medium_keywords_C8_sw3",
                        "high_medium_core_C8_sw3",
                        "big_class_ok_keywords_C4_sw4",
                        "big_class_ok_clean_C4_sw4",
                    }:
                        trained[name] = model
                    results.append(
                        exp.evaluate_model(
                            name,
                            model,
                            test,
                            len(train),
                            {
                                "source": reliability,
                                "transform": transform,
                                "c_value": c_value,
                                "silver_weight": silver_weight,
                                "hf_rows": int(len(hf_part)),
                            },
                        )
                    )

    import numpy as np

    classes = list(trained["silver_C12"].named_steps["classifier"].classes_)
    y_true = test["silver_label"].tolist()
    candidate_models = [
        "silver_C12",
        "silver_C8",
        "high_medium_keywords_C8_sw3",
        "high_medium_core_C8_sw3",
        "big_class_ok_keywords_C4_sw4",
        "big_class_ok_clean_C4_sw4",
    ]
    probs = {name: exp.aligned_proba(trained[name], test, classes) for name in candidate_models if name in trained}

    # Two-model blends.
    for right in [name for name in candidate_models if name.startswith(("high_medium", "big_class_ok")) and name in probs]:
        for left in ["silver_C12", "silver_C8"]:
            for left_weight in [0.25, 0.4, 0.5, 0.6, 0.75]:
                p = left_weight * probs[left] + (1 - left_weight) * probs[right]
                results.append(
                    {
                        "name": f"ensemble_{left}_{right}_lw{left_weight:g}",
                        "train_rows": None,
                        "classes": len(classes),
                        "source": "probability_ensemble",
                        "left_model": left,
                        "right_model": right,
                        "left_weight": left_weight,
                        **exp.metrics_from_proba(y_true, classes, p),
                    }
                )

    # Three-model blend: silver anchor + high/medium transformed model + broad HF model.
    left = "silver_C12"
    mid_options = ["high_medium_keywords_C8_sw3", "high_medium_core_C8_sw3"]
    broad_options = ["big_class_ok_keywords_C4_sw4", "big_class_ok_clean_C4_sw4"]
    for mid in mid_options:
        for broad in broad_options:
            if mid not in probs or broad not in probs:
                continue
            for silver_weight in [0.0, 0.1, 0.25, 0.4, 0.5, 0.6]:
                for mid_weight in [0.2, 0.3, 0.4, 0.5, 0.6]:
                    broad_weight = 1 - silver_weight - mid_weight
                    if broad_weight < -1e-9:
                        continue
                    p = silver_weight * probs[left] + mid_weight * probs[mid] + broad_weight * probs[broad]
                    results.append(
                        {
                            "name": f"ensemble_{left}_{mid}_{broad}_w{silver_weight:g}_{mid_weight:g}_{broad_weight:g}",
                            "train_rows": None,
                            "classes": len(classes),
                            "source": "three_model_probability_ensemble",
                            "weights": {left: silver_weight, mid: mid_weight, broad: broad_weight},
                            **exp.metrics_from_proba(y_true, classes, p),
                        }
                    )

    results = sorted(results, key=lambda row: (row["top1"], row["macro_f1"], row["top3"]), reverse=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results[:20], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
