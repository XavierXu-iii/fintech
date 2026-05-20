from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "llm_labeling_splits"
DEFAULT_API_KEY_FILE = PROJECT_ROOT / "api_mimo.txt"
DEFAULT_INPUT = SPLIT_DIR / "to_annotate_needs_llm_input.jsonl"
DEFAULT_OUTPUT = SPLIT_DIR / "mimo_labeled_needs_llm_output.jsonl"
DEFAULT_ERRORS = SPLIT_DIR / "mimo_labeled_needs_llm_errors.jsonl"
DEFAULT_CLASS_LIST = SPLIT_DIR / "class_list.json"
MIMO_CHAT_URL = "https://token-plan-sgp.xiaomimimo.com/v1/chat/completions"


RISK_RULES = """
保险除外/高关注线索：
- 活动物及动物产品、血制品、冷冻品、疫苗
- 艺术品、玉制品、收藏品及古物、金银、珠宝、钻石、现金及有价证券
- 易腐易蛀/易变质品，如果仁、花生、大豆、豆粕、谷物、鱼粉、菜籽饼、海货、鲜活货等
- 易燃易爆品，如烟花爆竹等
- 进口精密仪器及设备、芯片制造设备、液晶显示器制造设备、印刷设备、手机制造设备、芯片/集成块等
- 军火、军品、原木、鱼粉、水泥、原糖、精制糖、原煤、黄麻等麻类
- 车辆、航空器、船舶及有关运输设备
- 超大超重件，如港机设备、滚装货、龙门吊
- 玻璃、玻璃制品、陶瓷、石材及其它易碎品
- 二手货物
"""


def load_api_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {path}")
    return key


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if "row_id" not in payload or "text" not in payload:
                raise ValueError(f"{path} line {line_no} must contain row_id and text")
            rows.append(payload)
    return rows


def load_done_ids(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                done.add(int(payload["row_id"]))
            except Exception:
                continue
    return done


def load_class_labels(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    labels: list[str] = []
    for item in data:
        if isinstance(item, dict) and item.get("hs_big_class"):
            labels.append(str(item["hs_big_class"]).strip())
        elif isinstance(item, str) and item.strip():
            labels.append(item.strip())
    if not labels:
        raise ValueError(f"No labels found in {path}")
    return labels


def build_system_prompt(labels: list[str], top_n: int) -> str:
    label_lines = "\n".join(f"{idx}. {label}" for idx, label in enumerate(labels, start=1))
    return f"""你是航运保险场景下的货品描述分类标注员。
任务：根据货物自由文本描述，给出最可能的 Top{top_n} 海关货品大类候选，并判断是否需要人工复核、是否疑似除外标的或高关注货物。

规则：
1. 只能从“可选海关大类”中选择 hs_big_class，不要创造新类别。
2. 输入文本可能含有箱号、合同号、数量、重量、包装、残留编码；除非文本明确是货品语义，否则不要据此猜类别。
3. 如果文本含多个明显不同货物、信息不足、只有物流编号，或类别边界不稳定，need_human_review=true。
4. top_k_predictions 必须有 {top_n} 个候选，rank 从 1 到 {top_n}，confidence 为 0 到 1，按置信度从高到低。
5. excluded_candidate 只表示疑似高关注/除外线索，不等于最终拒保。
6. risk_level 只能是：普通关注、高关注、疑似除外/拒保、待人工复核。
7. 不要解释推理；所有 reason 字段固定输出空字符串 ""。
8. 只输出 JSONL：每条输入输出一行 JSON，不要 Markdown，不要额外解释。

可选海关大类：
{label_lines}

{RISK_RULES}

输出 JSON 格式：
{{"row_id": 123, "top_k_predictions": [{{"rank": 1, "hs_big_class": "...", "confidence": 0.7, "reason": ""}}], "need_human_review": false, "excluded_candidate": false, "risk_level": "普通关注", "reason": ""}}
"""


def build_user_prompt(rows: list[dict[str, Any]]) -> str:
    lines = [json.dumps({"row_id": int(row["row_id"]), "text": str(row["text"])}, ensure_ascii=False) for row in rows]
    return "请逐行标注以下 JSONL 输入，输出同样行数的 JSONL：\n" + "\n".join(lines)


def call_mimo(
    api_key: str,
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    enable_thinking: bool,
) -> str:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "max_completion_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "stream": False,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        method="POST",
        headers={
            "api-key": api_key,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    try:
        return str(payload["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected API response shape: {json.dumps(payload, ensure_ascii=False)[:1000]}") from exc


def exception_text(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace")[:1000]
        except Exception:
            body = ""
        return f"HTTP {exc.code}: {body or exc.reason}"
    return str(exc)


def resolve_max_tokens(max_tokens: int, batch_size: int, top_n: int) -> int:
    if max_tokens > 0:
        return max_tokens
    per_row = 420 if top_n <= 3 else 620
    return min(16000, max(1200, 700 + batch_size * per_row))


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:jsonl|json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("```") or line.endswith("```"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)

    if rows:
        return rows

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return rows
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return rows


def normalize_label(label: str, labels: set[str]) -> str:
    label = label.strip()
    if label in labels or label == "待人工复核":
        return label

    aliases = {
        "橡胶及其制品": "塑料及其制品；橡胶及其制品",
        "橡胶制品": "塑料及其制品；橡胶及其制品",
        "塑料制品": "塑料及其制品；橡胶及其制品",
        "电子设备": "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件",
        "电气设备": "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件",
        "机械器具": "机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件",
        "仪器及设备": "光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件",
        "精密仪器": "光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件",
        "纸及纸板": "木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板",
        "纸制品": "木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板",
        "木制品": "木及木制品；木炭；软木及软木制品；稻草、秸秆、针茅或其他编结材料制品；篮筐及柳条编结品",
        "陶瓷产品": "石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品",
        "玻璃及其制品": "石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品",
        "石材制品": "石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品",
        "动物产品": "活动物;动物产品",
        "贵金属及其制品": "天然或养殖珍珠、宝石或半宝石、贵金属、包贵金属及其制品；仿首饰；硬币",
        "宝石或半宝石": "天然或养殖珍珠、宝石或半宝石、贵金属、包贵金属及其制品；仿首饰；硬币",
        "鞋帽": "鞋、帽、伞、杖、鞭及其零件；已加工的羽毛及其制品；人造花；人发制品",
        "皮革制品": "生皮、皮革、毛皮及其制品；鞍具及挽具；旅游用品、手提包及类似容器；动物肠线",
        "动植物油脂": "动、植物油、脂及其分解产品；精致的食用油脂；动、植物蜡",
    }
    for alias, target in aliases.items():
        if label == alias or alias in label:
            if target in labels:
                return target

    if len(label) >= 4:
        matches = [allowed for allowed in labels if label in allowed]
        if len(matches) == 1:
            return matches[0]
        matches = [allowed for allowed in labels if allowed in label]
        if len(matches) == 1:
            return matches[0]

    return label


def validate_row(row: dict[str, Any], labels: set[str], top_n: int) -> dict[str, Any]:
    out = dict(row)
    out["row_id"] = int(out["row_id"])
    topk = out.get("top_k_predictions")
    if not isinstance(topk, list):
        raise ValueError("missing top_k_predictions")
    if len(topk) < top_n:
        raise ValueError(f"top_k_predictions has {len(topk)} rows, expected {top_n}")

    normalized = []
    had_invalid_label = False
    for idx, item in enumerate(topk[:top_n], start=1):
        if not isinstance(item, dict):
            raise ValueError("top_k_predictions item is not an object")
        label = normalize_label(str(item.get("hs_big_class", "")).strip(), labels)
        if label not in labels and label != "待人工复核":
            had_invalid_label = True
            label = "待人工复核"
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        normalized.append(
            {
                "rank": idx,
                "hs_big_class": label,
                "confidence": round(max(0.0, min(1.0, confidence)), 6),
                "reason": str(item.get("reason", "")).strip()[:300],
            }
        )
    out["top_k_predictions"] = normalized
    out["need_human_review"] = bool(out.get("need_human_review", False)) or had_invalid_label
    out["excluded_candidate"] = bool(out.get("excluded_candidate", False))
    risk = str(out.get("risk_level", "")).strip()
    if risk not in {"普通关注", "高关注", "疑似除外/拒保", "待人工复核"}:
        risk = "待人工复核" if out["need_human_review"] else "普通关注"
    out["risk_level"] = risk
    out["reason"] = str(out.get("reason", "")).strip()[:500]
    return out


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def batches(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [rows[idx : idx + batch_size] for idx in range(0, len(rows), batch_size)]


def label_batch_once(
    *,
    batch: list[dict[str, Any]],
    api_key: str,
    endpoint: str,
    model: str,
    system_prompt: str,
    label_set: set[str],
    top_n: int,
    max_tokens: int,
    temperature: float,
    timeout: int,
    enable_thinking: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_ids = {int(row["row_id"]) for row in batch}
    content = call_mimo(
        api_key=api_key,
        endpoint=endpoint,
        model=model,
        system_prompt=system_prompt,
        user_prompt=build_user_prompt(batch),
        max_tokens=resolve_max_tokens(max_tokens, len(batch), top_n),
        temperature=temperature,
        timeout=timeout,
        enable_thinking=enable_thinking,
    )
    raw_rows = extract_json_objects(content)
    by_id: dict[int, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    for raw in raw_rows:
        try:
            valid = validate_row(raw, label_set, top_n)
        except Exception as exc:
            errors.append({"error": f"validation_error: {exc}", "raw": raw, "batch_ids": sorted(expected_ids)})
            continue
        if valid["row_id"] in expected_ids:
            by_id[valid["row_id"]] = valid

    missing = expected_ids - set(by_id)
    if missing:
        raise ValueError(
            f"API returned {len(by_id)}/{len(expected_ids)} valid rows; "
            f"missing={sorted(missing)}; content={content[:1200]}"
        )
    return [by_id[int(row["row_id"])] for row in batch], errors


def process_batch(
    *,
    batch_no: str,
    batch: list[dict[str, Any]],
    api_key: str,
    endpoint: str,
    model: str,
    system_prompt: str,
    label_set: set[str],
    top_n: int,
    max_tokens: int,
    temperature: float,
    timeout: int,
    enable_thinking: bool,
    retries: int,
    sleep: float,
    split_on_fail: bool,
) -> dict[str, Any]:
    last_error = ""
    for attempt in range(1, retries + 2):
        try:
            rows, errors = label_batch_once(
                batch=batch,
                api_key=api_key,
                endpoint=endpoint,
                model=model,
                system_prompt=system_prompt,
                label_set=label_set,
                top_n=top_n,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                enable_thinking=enable_thinking,
            )
            return {
                "batch_no": batch_no,
                "rows": rows,
                "errors": errors,
                "processed": len(rows),
                "failed": 0,
                "attempts": attempt,
            }
        except Exception as exc:
            last_error = exception_text(exc)
            if attempt <= retries:
                time.sleep(max(0.0, sleep) * attempt + random.random() * 0.25)

    if split_on_fail and len(batch) > 1:
        mid = len(batch) // 2
        left = process_batch(
            batch_no=f"{batch_no}a",
            batch=batch[:mid],
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            system_prompt=system_prompt,
            label_set=label_set,
            top_n=top_n,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            enable_thinking=enable_thinking,
            retries=retries,
            sleep=sleep,
            split_on_fail=split_on_fail,
        )
        right = process_batch(
            batch_no=f"{batch_no}b",
            batch=batch[mid:],
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            system_prompt=system_prompt,
            label_set=label_set,
            top_n=top_n,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            enable_thinking=enable_thinking,
            retries=retries,
            sleep=sleep,
            split_on_fail=split_on_fail,
        )
        return {
            "batch_no": batch_no,
            "rows": left["rows"] + right["rows"],
            "errors": [{"batch_ids": [int(row["row_id"]) for row in batch], "error": f"split_after_error: {last_error}"}]
            + left["errors"]
            + right["errors"],
            "processed": int(left["processed"]) + int(right["processed"]),
            "failed": int(left["failed"]) + int(right["failed"]),
            "attempts": max(int(left["attempts"]), int(right["attempts"])),
        }

    return {
        "batch_no": batch_no,
        "rows": [],
        "errors": [{"batch_ids": [int(row["row_id"]) for row in batch], "error": last_error}],
        "processed": 0,
        "failed": len(batch),
        "attempts": retries + 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Label cargo descriptions with MiMo API.")
    parser.add_argument("--api-key-file", type=Path, default=DEFAULT_API_KEY_FILE)
    parser.add_argument("--endpoint", default=MIMO_CHAT_URL)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS)
    parser.add_argument("--class-list", type=Path, default=DEFAULT_CLASS_LIST)
    parser.add_argument("--model", default="mimo-v2-pro")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=0, help="0 means dynamic by batch size.")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--no-split-on-fail", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api_key = load_api_key(args.api_key_file)
    labels = load_class_labels(args.class_list)
    label_set = set(labels)
    system_prompt = build_system_prompt(labels, max(1, args.top_n))

    all_rows = load_jsonl(args.input)
    done_ids = load_done_ids(args.output)
    pending = [row for row in all_rows if int(row["row_id"]) not in done_ids]
    if args.shuffle:
        random.Random(20260513).shuffle(pending)
    if args.max_rows > 0:
        pending = pending[: args.max_rows]

    print(
        json.dumps(
            {
                "input_rows": len(all_rows),
                "already_done": len(done_ids),
                "pending_this_run": len(pending),
                "output": str(args.output),
                "errors": str(args.errors),
                "endpoint": args.endpoint,
                "model": args.model,
                "batch_size": args.batch_size,
                "workers": args.workers,
                "top_n": args.top_n,
                "max_tokens": args.max_tokens,
                "retries": args.retries,
                "split_on_fail": not args.no_split_on_fail,
                "enable_thinking": args.enable_thinking,
                "dry_run": args.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.dry_run or not pending:
        return

    processed = 0
    failed = 0
    batch_list = batches(pending, max(1, args.batch_size))
    workers = max(1, args.workers)

    def submit_batch(batch_no: int, batch: list[dict[str, Any]]) -> dict[str, Any]:
        return process_batch(
            batch_no=str(batch_no),
            batch=batch,
            api_key=api_key,
            endpoint=args.endpoint,
            model=args.model,
            system_prompt=system_prompt,
            label_set=label_set,
            top_n=max(1, args.top_n),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            enable_thinking=args.enable_thinking,
            retries=max(0, args.retries),
            sleep=args.sleep,
            split_on_fail=not args.no_split_on_fail,
        )

    if workers == 1:
        results_iter = (submit_batch(batch_no, batch) for batch_no, batch in enumerate(batch_list, start=1))
        for result in results_iter:
            if result["rows"]:
                append_jsonl(args.output, result["rows"])
            if result["errors"]:
                append_jsonl(args.errors, result["errors"])
            processed += int(result["processed"])
            failed += int(result["failed"])
            status = "ok" if result["failed"] == 0 else "partial" if result["processed"] else "failed"
            print(
                f"batch={result['batch_no']} {status} processed={processed} failed={failed} attempts={result['attempts']}",
                flush=True,
            )
            time.sleep(max(0.0, args.sleep))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_batch = {
                executor.submit(submit_batch, batch_no, batch): batch_no
                for batch_no, batch in enumerate(batch_list, start=1)
            }
            for future in concurrent.futures.as_completed(future_to_batch):
                result = future.result()
                if result["rows"]:
                    append_jsonl(args.output, result["rows"])
                if result["errors"]:
                    append_jsonl(args.errors, result["errors"])
                processed += int(result["processed"])
                failed += int(result["failed"])
                status = "ok" if result["failed"] == 0 else "partial" if result["processed"] else "failed"
                print(
                    f"batch={result['batch_no']} {status} processed={processed} failed={failed} attempts={result['attempts']}",
                    flush=True,
                )

    print(json.dumps({"processed": processed, "failed": failed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
