import json
import re
from typing import Any, Dict, List


def _strip_code_fences(text: str) -> str:
    if not text:
        return ""
    # ```json ... ``` or ``` ... ```
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)


def parse_qa_json(text: str) -> list[dict[str, str]]:
    """
    尝试把模型输出解析成 [{"question": "...", "answer": "..."}, ...]
    兼容：
    - 直接 JSON 数组
    - ```json code fence 包裹
    - 输出中夹杂少量说明文字（会尝试截取第一个 [...]）
    """
    cleaned = _strip_code_fences(text)
    if not cleaned:
        return []

    # 优先：直接解析
    try:
        data = json.loads(cleaned)
        normalized_qa = _normalize_qa_list(data)
        return normalized_qa
    except Exception as e:
        raise ValueError(f"JSON 解析失败！ 原因{e}")

def parse_qa_json_conclusion(text: str) -> tuple[None, list[Any]] | list[dict[str, str]]:
    """
    尝试把模型输出解析成 {"conclusion": "...","qa_pairs":[{"question": "...", "answer": "..."}, ...]}
    兼容：
    - 直接 JSON 数组
    - ```json code fence 包裹
    - 输出中夹杂少量说明文字（会尝试截取第一个 [...]）
    """
    cleaned = _strip_code_fences(text)
    if not cleaned:
        return None, []

    # 优先：直接解析
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            conclusion = data.get("conclusion").strip()
        else:
            conclusion = None
        qa_list = data.get("qa_pairs", [])
        normalized_qa = _normalize_qa_list(qa_list)
        return conclusion, normalized_qa
    except Exception as e:
        raise ValueError(f"JSON 解析失败！ 原因{e}")


def _normalize_qa_list(data: Any) -> List[Dict[str, str]]:
    if not isinstance(data, list):
        return []
    out: List[Dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        if not q or not a:
            continue
        out.append({"question": q, "answer": a})
    return out


