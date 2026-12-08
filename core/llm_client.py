"""
可选的大模型润色层。

定位非常窄：**只把已经算好的结论换一种说法**，不参与任何判定、不产生任何新数字。

因此有一道硬闸门：模型输出里出现的每个数字，都必须能在事实包里找到；
否则整段丢弃、退回模板文案。这条守则来自前几个项目的教训——让模型"顺手
总结一下"，它就会顺手补一个看起来合理的百分比。
"""

from __future__ import annotations

import json
import os
import re
from typing import Iterable, List, Optional

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

DEFAULT_BASE = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")


def _requests():
    """requests 冷导入约 550 ms，而润色是可选层，没配 key 时一辈子用不上。"""
    try:
        import requests
        return requests
    except Exception:  # noqa: BLE001
        return None


def available() -> bool:
    return bool(os.environ.get("LLM_API_KEY") and _requests() is not None)


SYSTEM_PROMPT = (
    "你是直播电商退货诊断报告的口播助手。你只会收到一份已经算好数字的事实包，"
    "你的任务是写 1-2 句中文口语化开场，把这些事实串起来。"
    "硬性要求：不得出现任何事实包里没有的数字，不得新增原因、不得推测原因、"
    "不得使用「显著」「大幅」这类无法量化的形容词，不得使用 emoji。"
    "只输出正文，不要标题、不要列表、不要解释你在做什么。"
)


def _numbers(text: str) -> List[str]:
    return _NUM_RE.findall(text or "")


def _allowed_numbers(facts: dict) -> set:
    blob = json.dumps(facts, ensure_ascii=False)
    out = set(_numbers(blob))
    # 允许这些由整数位截断产生的写法
    out |= {s.replace(".0", "") for s in out}
    return out


def polish(facts: dict, timeout: float = 12.0) -> Optional[dict]:
    """
    返回 {"text": ..., "accepted": bool, "reason": ...}
    未配置 key 或校验失败时返回 None / accepted=False，调用方直接用模板文案。
    """
    if not available():
        return None
    key = os.environ["LLM_API_KEY"]
    requests = _requests()
    payload = {
        "model": os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
        ],
        "temperature": 0.3,
        "max_tokens": 220,
    }
    try:
        r = requests.post(
            os.environ.get("LLM_BASE_URL", DEFAULT_BASE).rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload, timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:  # noqa: BLE001
        return {"text": "", "accepted": False, "reason": f"调用失败：{e.__class__.__name__}"}

    text = re.sub(r"[#*>`]", "", text).strip()
    if not text:
        return {"text": "", "accepted": False, "reason": "空输出"}

    allowed = _allowed_numbers(facts)
    bad = [n for n in _numbers(text) if n not in allowed and n.replace(".0", "") not in allowed]
    if bad:
        return {"text": text, "accepted": False,
                "reason": f"出现事实包外的数字 {bad}，已丢弃该段润色"}
    if len(text) > 260:
        return {"text": text, "accepted": False, "reason": "超出长度上限，已丢弃"}
    return {"text": text, "accepted": True, "reason": "通过数字校验"}
