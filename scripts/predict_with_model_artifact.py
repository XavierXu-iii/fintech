from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if "row_id" not in payload:
                raise ValueError(f"{path} line {line_no} missing row_id")
            text = payload.get("text", payload.get("llm_text", payload.get("item_description", "")))
            payload["text"] = str(text)
            rows.append(payload)
    return rows


def aligned_probabilities(model: Any, texts: list[str], target_classes: list[str]) -> np.ndarray:
    model_classes = list(model.named_steps["classifier"].classes_)
    raw = model.predict_proba(texts)
    index = {label: idx for idx, label in enumerate(model_classes)}
    aligned = np.zeros((len(texts), len(target_classes)), dtype=float)
    for class_idx, label in enumerate(target_classes):
        if label in index:
            aligned[:, class_idx] = raw[:, index[label]]
    return aligned


def predict_probabilities(artifact: dict[str, Any], texts: list[str]) -> tuple[list[str], np.ndarray]:
    artifact_type = artifact.get("artifact_type")
    classes = [str(label) for label in artifact["classes"]]

    if artifact_type == "sklearn_single_model":
        model = artifact["model"]
        return classes, aligned_probabilities(model, texts, classes)

    if artifact_type == "sklearn_probability_ensemble":
        weights = {str(name): float(weight) for name, weight in artifact["weights"].items()}
        probs = np.zeros((len(texts), len(classes)), dtype=float)
        total_weight = 0.0
        for name, model in artifact["models"].items():
            weight = weights.get(str(name), 0.0)
            if weight <= 0:
                continue
            probs += weight * aligned_probabilities(model, texts, classes)
            total_weight += weight
        if total_weight <= 0:
            raise ValueError("ensemble artifact has no positive model weights")
        return classes, probs / total_weight

    raise ValueError(f"unsupported artifact_type: {artifact_type}")


def make_payload(row_id: int, labels: list[str], probs: np.ndarray, top_n: int) -> dict[str, Any]:
    order = probs.argsort()[::-1][:top_n]
    top_k = [
        {
            "rank": rank,
            "hs_big_class": labels[int(idx)],
            "confidence": round(float(probs[int(idx)]), 6),
            "reason": "",
        }
        for rank, idx in enumerate(order, start=1)
    ]
    top1_conf = float(top_k[0]["confidence"]) if top_k else 0.0
    top2_conf = float(top_k[1]["confidence"]) if len(top_k) > 1 else 0.0
    margin = top1_conf - top2_conf
    return {
        "row_id": int(row_id),
        "top_k_predictions": top_k,
        "need_human_review": bool(top1_conf < 0.45 or margin < 0.08),
        "excluded_candidate": False,
        "risk_level": "待人工复核" if top1_conf < 0.45 or margin < 0.08 else "普通关注",
        "reason": f"artifact prediction: top1={top1_conf:.6f}, margin={margin:.6f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JSONL predictions using an exported joblib model artifact.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with row_id and text/llm_text/item_description.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    rows = load_jsonl(args.input)
    labels, probabilities = predict_probabilities(artifact, [row["text"] for row in rows])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row, probs in zip(rows, probabilities):
            file.write(json.dumps(make_payload(int(row["row_id"]), labels, probs, max(1, args.top_n)), ensure_ascii=False) + "\n")

    print(json.dumps({"rows": len(rows), "model": str(args.model), "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
