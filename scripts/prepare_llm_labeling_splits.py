from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import openpyxl


RANDOM_SEED = 20260510
TRAIN_RATIO = 0.5
MIN_CLASS_COUNT = 20
FEWSHOT_PER_CLASS = 3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
PROMPT_DIR = PROJECT_ROOT / "prompts"


ASCII_HS_TOKENS = [
    "HS CODE",
    "HS CODES",
    "HSCODE",
    "HSCODES",
    "H.S. CODE",
    "H.S.CODE",
    "HS NO",
    "HS:",
]

CN_HS_TOKENS = [
    "\u6d77\u5173\u7f16\u7801",  # 海关编码
    "\u5546\u54c1\u7f16\u7801",  # 商品编码
    "\u7a0e\u5219\u53f7",  # 税则号
    "\u7a0e\u53f7",  # 税号
]


def find_input_workbooks() -> tuple[Path, Path, Path]:
    profiles = []
    for path in PROJECT_ROOT.glob("*.xlsx"):
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        profiles.append((path, sheet.max_row, sheet.max_column))
        workbook.close()

    description_path = next(path for path, rows, cols in profiles if cols == 1 and rows > 1000)
    shcode_path = next(path for path, rows, cols in profiles if cols >= 5 and rows > 1000)
    exclusion_path = next(path for path, rows, cols in profiles if cols == 1 and rows < 100)
    return description_path, shcode_path, exclusion_path


def clean_code(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return text.split(".")[0]
    if re.fullmatch(r"\d+\.\d+", text):
        return text.split(".")[0]
    return re.sub(r"\D", "", text)


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\\n", " ").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_hs_leakage(value: object) -> str:
    text = normalize_text(value)
    text = re.sub(
        r"(?i)(H\.?\s*S\.?\s*(?:CODE|CODES|NO\.?)?|HSCODES?)\s*[:#：\-]?\s*"
        r"(?:\d[\d\s\-./]*){6,12}",
        " ",
        text,
    )
    for token in CN_HS_TOKENS:
        text = re.sub(re.escape(token) + r"\s*[:#：\-]?\s*(?:\d[\d\s\-./]*){6,12}", " ", text)
    text = re.sub(r"(?<![A-Za-z0-9])\d{6,10}(?![A-Za-z0-9])", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ;,，:：/\\|-")
    return text


def extract_context_hs_codes(value: object) -> list[str]:
    text = unicodedata.normalize("NFKC", str(value))
    upper_text = text.upper()
    token_ends: list[int] = []

    for token in ASCII_HS_TOKENS:
        start = 0
        while True:
            pos = upper_text.find(token, start)
            if pos < 0:
                break
            token_ends.append(pos + len(token))
            start = pos + len(token)

    for token in CN_HS_TOKENS:
        start = 0
        while True:
            pos = text.find(token, start)
            if pos < 0:
                break
            token_ends.append(pos + len(token))
            start = pos + len(token)

    codes: list[str] = []
    for end in token_ends:
        tail = text[end : end + 45]
        match = re.search(r"[^0-9]{0,30}((?:\d[\d\s\-./]*){6,12})", tail)
        if match:
            code = re.sub(r"\D", "", match.group(1))
            if 6 <= len(code) <= 12:
                codes.append(code)

    seen: set[str] = set()
    deduped: list[str] = []
    for code in codes:
        if code not in seen:
            seen.add(code)
            deduped.append(code)
    return deduped


def load_shcode_reference(path: Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    code_to_big: dict[str, str] = {}
    chapter_counter: defaultdict[str, Counter[str]] = defaultdict(Counter)
    all_classes: set[str] = set()

    for row in sheet.iter_rows(min_row=2, values_only=True):
        if len(row) < 4 or row[1] is None or row[3] is None:
            continue
        big_class = str(row[1]).strip()
        code = clean_code(row[3])
        if not big_class:
            continue
        all_classes.add(big_class)
        if len(code) >= 8:
            code_to_big[code[:8]] = big_class
            chapter_counter[code[:2]][big_class] += 1

    workbook.close()
    chapter_to_big = {
        chapter: counts.most_common(1)[0][0]
        for chapter, counts in chapter_counter.items()
        if counts
    }
    return code_to_big, chapter_to_big, sorted(all_classes)


def map_code_to_big_class(
    code: str,
    code_to_big: dict[str, str],
    chapter_to_big: dict[str, str],
) -> tuple[str | None, str]:
    if len(code) >= 8 and code[:8] in code_to_big:
        return code_to_big[code[:8]], "exact8"
    if len(code) >= 2 and code[:2] in chapter_to_big:
        return chapter_to_big[code[:2]], "chapter"
    return None, "unmapped"


def read_descriptions(
    path: Path,
    code_to_big: dict[str, str],
    chapter_to_big: dict[str, str],
) -> list[dict[str, object]]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    records: list[dict[str, object]] = []

    for row_id, row in enumerate(sheet.iter_rows(min_row=2, max_col=1, values_only=True), start=2):
        raw = row[0]
        if raw is None or not str(raw).strip():
            continue

        codes = extract_context_hs_codes(raw)
        mapped_labels: list[str] = []
        mapping_methods: list[str] = []
        for code in codes:
            label, method = map_code_to_big_class(code, code_to_big, chapter_to_big)
            if label is not None:
                mapped_labels.append(label)
                mapping_methods.append(method)

        unique_labels = sorted(set(mapped_labels))
        if not codes:
            label_status = "no_hs_code"
            silver_label = ""
            direct_label_source = ""
        elif not mapped_labels:
            label_status = "hs_code_unmapped"
            silver_label = ""
            direct_label_source = ""
        elif len(unique_labels) == 1:
            label_status = "single_big_class"
            silver_label = unique_labels[0]
            direct_label_source = "exact8" if "exact8" in mapping_methods else "chapter_fallback"
        else:
            label_status = "multi_big_class_conflict"
            silver_label = ""
            direct_label_source = ""

        records.append(
            {
                "row_id": row_id,
                "item_description": normalize_text(raw),
                "llm_text": remove_hs_leakage(raw),
                "extracted_hs_codes": ";".join(codes),
                "mapped_big_classes": " | ".join(unique_labels),
                "silver_label": silver_label,
                "label_status": label_status,
                "direct_label_source": direct_label_source,
            }
        )

    workbook.close()
    return records


def stratified_split(records: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(RANDOM_SEED)
    by_label: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_label[str(record["silver_label"])].append(record)

    train: list[dict[str, object]] = []
    test: list[dict[str, object]] = []
    for label in sorted(by_label):
        items = by_label[label]
        rng.shuffle(items)
        train_count = max(1, int(round(len(items) * TRAIN_RATIO)))
        if len(items) > 1:
            train_count = min(train_count, len(items) - 1)
        train.extend(items[:train_count])
        test.extend(items[train_count:])

    train.sort(key=lambda x: int(x["row_id"]))
    test.sort(key=lambda x: int(x["row_id"]))
    return train, test


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_jsonl(path: Path, rows: Iterable[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            payload = {field: row.get(field, "") for field in fields}
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def choose_fewshot_examples(train_records: list[dict[str, object]]) -> list[dict[str, object]]:
    rng = random.Random(RANDOM_SEED + 1)
    by_label: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for record in train_records:
        by_label[str(record["silver_label"])].append(record)

    examples: list[dict[str, object]] = []
    for label in sorted(by_label):
        items = by_label[label][:]
        rng.shuffle(items)
        examples.extend(items[: min(FEWSHOT_PER_CLASS, len(items))])

    examples.sort(key=lambda x: (str(x["silver_label"]), int(x["row_id"])))
    return examples


def load_exclusion_items(path: Path) -> list[str]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    items = [
        normalize_text(row[0])
        for row in sheet.iter_rows(values_only=True)
        if row and row[0] is not None and str(row[0]).strip()
    ]
    workbook.close()
    return items


def find_class_by_keyword(all_classes: list[str], keyword: str) -> str | None:
    return next((name for name in all_classes if keyword in name), None)


def build_top_k_predictions(label: str, all_classes: list[str]) -> list[dict[str, object]]:
    neighbor_keywords = {
        "光学": ["机器", "塑料"],
        "动、植物油": ["食品", "植物"],
        "化学工业": ["塑料", "矿产品"],
        "塑料": ["化学工业", "杂项"],
        "天然或养殖珍珠": ["艺术品", "特殊交易"],
        "木及木制品": ["木浆", "植物"],
        "木浆": ["木及木制品", "杂项"],
        "机器": ["光学", "贱金属"],
        "杂项": ["塑料", "机器"],
        "植物": ["食品", "动、植物油"],
        "武器": ["贱金属", "机器"],
        "活动物": ["食品", "植物"],
        "特殊交易": ["艺术品", "天然或养殖珍珠"],
        "生皮": ["鞋、帽", "纺织"],
        "石料": ["矿产品", "贱金属"],
        "矿产品": ["化学工业", "石料"],
        "纺织": ["鞋、帽", "生皮"],
        "艺术品": ["天然或养殖珍珠", "特殊交易"],
        "贱金属": ["机器", "车辆"],
        "车辆": ["机器", "贱金属"],
        "鞋、帽": ["纺织", "生皮"],
        "食品": ["植物", "活动物"],
    }

    matched_key = next((key for key in neighbor_keywords if key in label), None)
    neighbors: list[str] = []
    if matched_key:
        for keyword in neighbor_keywords[matched_key]:
            candidate = find_class_by_keyword(all_classes, keyword)
            if candidate and candidate != label and candidate not in neighbors:
                neighbors.append(candidate)

    for candidate in all_classes:
        if candidate != label and candidate not in neighbors:
            neighbors.append(candidate)

    candidates = [label] + neighbors
    confidences = [0.85, 0.1, 0.05]
    reasons = [
        "银标签训练示例，top1 类别来自 HS Code 映射；实际标注时不能依赖 HS Code。",
        "语义边界相近时的备选大类，正式标注需按当前文本判断。",
        "低置信度备选大类，用于体现 Top3 候选而非最终结论。",
    ]
    return [
        {
            "rank": rank,
            "hs_big_class": candidate,
            "confidence": confidences[rank - 1],
            "reason": reasons[rank - 1],
        }
        for rank, candidate in enumerate(candidates[:3], start=1)
    ]


def build_prompt(all_classes: list[str], fewshot: list[dict[str, object]], exclusion_items: list[str]) -> str:
    class_block = "\n".join(f"{idx + 1}. {name}" for idx, name in enumerate(all_classes))
    exclusion_block = "\n".join(f"- {item}" for item in exclusion_items[1:])
    fewshot_block = "\n".join(
        json.dumps(
            {
                "row_id": record["row_id"],
                "text": record["llm_text"],
                "top_k_predictions": build_top_k_predictions(str(record["silver_label"]), all_classes),
                "need_human_review": False,
                "excluded_candidate": False,
                "risk_level": "普通关注",
                "reason": "银标签训练示例，类别来自 HS Code 映射；实际标注时不能依赖 HS Code。",
            },
            ensure_ascii=False,
        )
        for record in fewshot
    )

    return f"""# LLM 货物描述分类标注 Prompt

## 角色

你是航运保险场景下的货品描述分类标注员。你的任务是根据货物自由文本描述，给出最可能的 Top3 海关货品大类候选，并给出是否需要人工复核、是否疑似除外标的或高风险货物。

## 重要限制

1. 只能从下面给定的海关大类中选择 `top_k_predictions[].hs_big_class`，不要创造新类别。
2. 输入文本已经尽量移除了 HS Code。即使看到残留数字，也不要直接根据数字猜测类别，只根据货品语义判断。
3. 如果一条描述包含多个明显不同货物、信息不足、只有箱号/合同号/包装信息，或你无法在给定大类中稳定判断，请把 `need_human_review` 设为 `true`。
4. 每条记录默认输出 3 个候选，放在 `top_k_predictions` 数组中，按 `confidence` 从高到低排序；`rank` 必须为 1、2、3。
5. `confidence` 使用 0 到 1 的小数。只有货物语义明确、类别边界清楚时才给高置信度；top1/top2 差距小、top2/top3 差距小或货物语义混合时，应把 `need_human_review` 设为 `true`。
6. `excluded_candidate` 只表示疑似命中保险除外或高关注规则，不等于最终拒保结论。
7. 输出必须是 JSONL，每条输入输出一行 JSON，不要输出 Markdown 表格，不要输出额外解释。

## 可选海关大类

{class_block}

## 保险除外/高关注线索

以下内容用于判断 `excluded_candidate` 和 `risk_level`。如果疑似命中，通常应提高风险等级或要求人工复核：

{exclusion_block}

## 输出字段

每条记录输出以下字段：

```json
{{"row_id": 123, "top_k_predictions": [{{"rank": 1, "hs_big_class": "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件", "confidence": 0.78, "reason": "描述包含 touch panel/display，语义上最接近电气设备或其零件。"}}, {{"rank": 2, "hs_big_class": "光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件", "confidence": 0.14, "reason": "若描述重点是显示或检测仪器，可作为备选。"}}, {{"rank": 3, "hs_big_class": "塑料及其制品；橡胶及其制品", "confidence": 0.08, "reason": "若文本实际指塑料外壳或附件，可作为低置信备选。"}}], "need_human_review": false, "excluded_candidate": false, "risk_level": "普通关注", "reason": "top1 明显高于备选，且未见除外或高关注线索。"}}
```

字段要求：

- `row_id`: 原样返回输入中的 row_id。
- `top_k_predictions`: 长度为 3 的数组；每个元素包含 `rank`、`hs_big_class`、`confidence`、`reason`。
- `top_k_predictions[].rank`: 只能是 1、2、3，且顺序与置信度从高到低一致。
- `top_k_predictions[].hs_big_class`: 从可选海关大类中选择；若完全无法判断，top1 可填 `"待人工复核"`，同时 `need_human_review` 必须为 `true`。
- `top_k_predictions[].confidence`: 0 到 1；三个候选按从高到低排列。
- `top_k_predictions[].reason`: 一句话说明该候选的语义依据。
- `need_human_review`: 布尔值。
- `excluded_candidate`: 布尔值。
- `risk_level`: 只能是 `"普通关注"`、`"高关注"`、`"疑似除外/拒保"`、`"待人工复核"` 之一。
- `reason`: 一句话说明整体判断依据，特别说明 top1/top2 差距小、top2/top3 差距小或语义混合时为什么需要人工复核。

## 少量标注示例

下面是从训练银标签中抽取的示例。它们用于帮助你理解大类边界，但正式标注时仍需依据当前输入文本判断。

```jsonl
{fewshot_block}
```

## 待标注输入

我会给你一批 JSONL 输入，每行格式如下：

```json
{{"row_id": 2, "text": "WORKED SLATE ONEU2133570/CNDC19297/20GP/64PACKAGES/26550.000KGS/20.000CBM"}}
```

请只返回对应的 JSONL 输出。
"""


def write_readme(summary: dict[str, object], output_dir: Path) -> None:
    text = f"""# LLM 标注实验拆分说明

本目录由 `scripts/prepare_llm_labeling_splits.py` 生成。

## 拆分口径

- 原始有效货物描述：{summary["total_records"]} 条
- 可映射为单一海关大类的银标签样本：{summary["single_label_records"]} 条
- 剔除少于 {MIN_CLASS_COUNT} 条的类别后，进入训练/测试拆分：{summary["eligible_records"]} 条，{summary["eligible_classes"]} 个大类
- 训练银标签：{summary["train_records"]} 条
- 隐藏测试银标签：{summary["test_records"]} 条
- 待 LLM 标注全集输入：{summary["annotation_input_records"]} 条
- 只需 LLM 补标/复核的输入：{summary["needs_llm_input_records"]} 条

## 文件说明

- `silver_labeled_train.csv`：给 LLM few-shot / 检索示例 / 微调使用的训练银标签。
- `silver_labeled_test_gold.csv`：隐藏测试集，包含银标签答案，用于最后算准确率；不要直接发给 LLM。
- `silver_labeled_test_input.jsonl`：隐藏测试集的无标签输入，发给 LLM 做离线验证。
- `to_annotate_all_input.jsonl`：全量待 LLM 标注输入，包含全部原始记录，但不含标签。
- `to_annotate_needs_llm_input.jsonl`：仅包含无 HS Code、跨大类冲突、HS Code 无法映射的记录，更适合正式补标。
- `fewshot_examples.jsonl`：每个大类最多 {FEWSHOT_PER_CLASS} 条 Top3 示例，可直接贴进 prompt 或用于检索；示例 top1 为银标签。
- `class_list.json`：可选海关大类列表。
- `split_summary.json`：本次拆分统计。

## 评价建议

先让 LLM 标注 `silver_labeled_test_input.jsonl`，再把输出与 `silver_labeled_test_gold.csv` 的 `silver_label` 比较。报告中应称为“相对于 HS Code 银标签的一致率”，不要称为人工真实准确率。

LLM 输出应为 JSONL；每行包含 `row_id`、`top_k_predictions`、`need_human_review`、`excluded_candidate`、`risk_level`、`reason`。`top_k_predictions` 默认给 3 个候选，按 `confidence` 从高到低排序。top1/top2 或 top2/top3 置信度差距小、语义混合、多货品混合时，应标记 `need_human_review: true`。

如果把 LLM 输出保存为 `outputs/llm_labeling_splits/llm_test_output.jsonl`，可运行：

```powershell
python scripts/evaluate_llm_labeling.py outputs/llm_labeling_splits/llm_test_output.jsonl
```

如果本机 `python` 命令不可用，可使用当前 Codex bundled Python：

```powershell
& "C:\\Users\\MLTZ\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe" scripts\\evaluate_llm_labeling.py outputs\\llm_labeling_splits\\llm_test_output.jsonl
```

它会输出 `top1_accuracy`、`top2_accuracy`、`top3_accuracy`、`top1_macro_f1`、`top1_weighted_f1`、`coverage_answered_class`、复核/弃权与非法标签统计、`top1_top2_margin` / `top2_top3_margin` 均值和中位数，以及 top-k 主要混淆类别。旧版只有 `hs_big_class` 的单一预测输出仍可评估为 top1。
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)

    description_path, shcode_path, exclusion_path = find_input_workbooks()
    code_to_big, chapter_to_big, all_classes = load_shcode_reference(shcode_path)
    records = read_descriptions(description_path, code_to_big, chapter_to_big)

    single_label_records = [record for record in records if record["label_status"] == "single_big_class"]
    class_counts = Counter(str(record["silver_label"]) for record in single_label_records)
    eligible_labels = {label for label, count in class_counts.items() if count >= MIN_CLASS_COUNT}
    eligible_records = [record for record in single_label_records if record["silver_label"] in eligible_labels]

    train_records, test_records = stratified_split(eligible_records)
    fewshot_examples = choose_fewshot_examples(train_records)

    annotation_inputs = [
        {
            "row_id": record["row_id"],
            "text": record["llm_text"],
            "label_status": record["label_status"],
        }
        for record in records
    ]
    needs_llm_inputs = [
        {
            "row_id": record["row_id"],
            "text": record["llm_text"],
            "label_status": record["label_status"],
        }
        for record in records
        if record["label_status"] != "single_big_class"
    ]

    common_fields = [
        "row_id",
        "item_description",
        "llm_text",
        "extracted_hs_codes",
        "mapped_big_classes",
        "silver_label",
        "label_status",
        "direct_label_source",
    ]
    input_fields = ["row_id", "text"]

    write_csv(OUTPUT_DIR / "silver_labeled_train.csv", train_records, common_fields)
    write_csv(OUTPUT_DIR / "silver_labeled_test_gold.csv", test_records, common_fields)
    write_jsonl(
        OUTPUT_DIR / "silver_labeled_test_input.jsonl",
        ({"row_id": record["row_id"], "text": record["llm_text"]} for record in test_records),
        input_fields,
    )
    write_jsonl(
        OUTPUT_DIR / "to_annotate_all_input.jsonl",
        annotation_inputs,
        input_fields,
    )
    write_jsonl(
        OUTPUT_DIR / "to_annotate_needs_llm_input.jsonl",
        needs_llm_inputs,
        input_fields,
    )
    write_jsonl(
        OUTPUT_DIR / "fewshot_examples.jsonl",
        (
            {
                "row_id": record["row_id"],
                "text": record["llm_text"],
                "top_k_predictions": build_top_k_predictions(str(record["silver_label"]), all_classes),
                "need_human_review": False,
                "excluded_candidate": False,
                "risk_level": "普通关注",
                "reason": "银标签训练示例，类别来自 HS Code 映射；实际标注时不能依赖 HS Code。",
            }
            for record in fewshot_examples
        ),
        ["row_id", "text", "top_k_predictions", "need_human_review", "excluded_candidate", "risk_level", "reason"],
    )

    class_list_payload = [{"id": idx + 1, "hs_big_class": label} for idx, label in enumerate(all_classes)]
    (OUTPUT_DIR / "class_list.json").write_text(
        json.dumps(class_list_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    exclusion_items = load_exclusion_items(exclusion_path)
    prompt_text = build_prompt(all_classes, fewshot_examples, exclusion_items)
    (PROMPT_DIR / "llm_labeling_prompt.md").write_text(prompt_text, encoding="utf-8")

    summary = {
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO,
        "min_class_count": MIN_CLASS_COUNT,
        "total_records": len(records),
        "single_label_records": len(single_label_records),
        "eligible_records": len(eligible_records),
        "eligible_classes": len(eligible_labels),
        "train_records": len(train_records),
        "test_records": len(test_records),
        "annotation_input_records": len(annotation_inputs),
        "needs_llm_input_records": len(needs_llm_inputs),
        "label_status_counts": Counter(str(record["label_status"]) for record in records),
        "eligible_class_counts": Counter(str(record["silver_label"]) for record in eligible_records),
        "input_files": {
            "description": description_path.name,
            "shcode": shcode_path.name,
            "exclusion": exclusion_path.name,
        },
    }
    (OUTPUT_DIR / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=dict),
        encoding="utf-8",
    )
    write_readme(summary, OUTPUT_DIR)

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=dict))


if __name__ == "__main__":
    main()
