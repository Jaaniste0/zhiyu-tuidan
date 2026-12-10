"""
可选的大模型润色层。

定位非常窄：**只把已经算好的结论换一种说法**，不参与任何判定、不产生任何新数字。

因此有两道硬闸门：
    1. 数字闸门——模型输出里出现的每个数字，都必须能在事实包里找到；
    2. 中文数词闸门——「四成」「百分之三十」这类写法绕过了正则里的阿拉伯数字，
       但同样是凭空造数，一并拦掉。
任一道不过，整段丢弃、退回模板文案，并在回执里说明原因。
这条守则来自前几个项目的教训——让模型「顺手总结一下」，它就会顺手补一个看起来
合理的百分比。宁可少一句润色，不可多一个假数字。

配置从环境变量或项目根目录的 .env 读取（.env 已在 .gitignore 里）：
    LLM_API_KEY   必填，没有就当润色层不存在
    LLM_BASE_URL  默认 https://api.deepseek.com
    LLM_MODEL     默认 deepseek-chat
    LLM_ON        设成 0 可强制关闭，用于演示「关掉大模型也照样能用」
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Iterable, List, Optional

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
# 「四成」「三倍」「百分之三十」——中文数词造的百分比，闸门要一并管
_CN_PCT_RE = re.compile(r"百分之[一二三四五六七八九十百半零两]+|[一二三四五六七八九十]{1,3}成")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_env() -> None:
    """
    读项目根目录的 .env。

    没有引 python-dotenv：整个项目只为了四个变量引入一个依赖不值当，
    而且这里只需要 KEY=VALUE 这一种最简形态。
    """
    path = os.path.join(_ROOT, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                # 环境变量优先，.env 只补空缺
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:  # noqa: BLE001
        pass


_load_env()

DEFAULT_BASE = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")


def _requests():
    """requests 冷导入约 550 ms，而润色是可选层，没配 key 时一辈子用不上。"""
    try:
        import requests
        return requests
    except Exception:  # noqa: BLE001
        return None


# 每条线程一个 Session：连接复用，省掉每次调用前的一次 TLS 握手。
# 实测一次往返里握手占 200-400 ms，而润色是每轮对话都要做的事——
# 省下来的时间直接体现在「润色补上」那一栏。用 threading.local 而不是
# 全局单例，是因为 requests.Session 不保证线程安全，而这个服务是多线程的。
_session_local = threading.local()


def _session():
    s = getattr(_session_local, "s", None)
    if s is None:
        requests = _requests()
        if requests is None:
            return None
        s = requests.Session()
        s.headers.update({"Connection": "keep-alive"})
        _session_local.s = s
    return s


def enabled() -> bool:
    """显式开关优先：LLM_ON=0 时，即使配了 key 也不调。"""
    if os.environ.get("LLM_ON", "1").strip() == "0":
        return False
    return available()


def available() -> bool:
    return bool(os.environ.get("LLM_API_KEY") and _requests() is not None)


def model_name() -> str:
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL)


SYSTEM_PROMPT = (
    "你是直播电商退货诊断报告的口播助手。你只会收到一份已经算好数字的事实包，"
    "你的任务是写 1-2 句中文口语化开场，把事实包里的结论串起来，让人可以直接念出来。"
    "硬性要求："
    "一、只能使用事实包里已经出现的数字，且必须原样照抄，不得四舍五入、不得换算单位、"
    "不得改写小数位；不得使用「四成」「三成」这类中文数词表示比例。"
    "二、不得做任何计数、累加、占比换算或其他派生计算——例如「其中 5 条提到……」"
    "这种分项数量，事实包里没有就一个也不许写。"
    "三、不得新增原因、不得推测原因、不得给建议，事实包里没有的因果关系一律不写。"
    "四、不得使用「显著」「大幅」「明显」这类无法量化的形容词。"
    "五、不得使用 emoji，不要标题、不要列表、不要解释你在做什么，只输出正文。"
)


def _numbers(text: str) -> List[str]:
    return _NUM_RE.findall(text or "")


def _allowed_numbers(facts: dict) -> set:
    blob = json.dumps(facts, ensure_ascii=False)
    out = set(_numbers(blob))
    # 允许这些由整数位截断产生的写法
    out |= {s.replace(".0", "") for s in out}
    return out


# --------------------------------------------------------------------- 事实包
def facts_from_blocks(blocks: Iterable[dict], q: str, intent: str,
                      period: str = "") -> dict:
    """
    把「已经算好并要展示给商家的那些结论」原样抽成事实包。

    刻意不额外查数据、不额外算指标——事实包里的每个数字，商家在这一轮回答里
    本来就能看见。于是数字闸门的含义非常直接：模型不许说出屏幕上没有的数字。
    """
    lines: List[str] = []
    for b in blocks or []:
        t, v = b.get("t"), b.get("v")
        if t in ("p", "h", "note") and isinstance(v, str):
            lines.append(v)
        elif t == "ul" and isinstance(v, list):
            lines.extend([str(x) for x in v])
        elif t == "kv" and isinstance(v, list):
            lines.extend([f"{k} {val}" for k, val in v])
        elif t == "chips" and isinstance(v, list):
            lines.extend([f"{c.get('k')} {c.get('v')}" for c in v])
        elif t == "quote" and isinstance(v, dict):
            lines.append(str(v.get("text") or ""))
        elif t == "table" and isinstance(v, dict):
            lines.append("表格表头：" + " / ".join(v.get("head") or []))
            for row in (v.get("rows") or [])[:8]:
                lines.append("表格行：" + " / ".join([str(c) for c in row]))
    lines = [ln.strip() for ln in lines if ln and ln.strip()]
    return {
        "这一轮的问题": q,
        "识别到的意图": intent,
        "统计周期": period or "当前周期",
        "已算好的结论": lines[:26],
    }


# --------------------------------------------------------------------- 调用
def polish(facts: dict, timeout: float = 8.0) -> Optional[dict]:
    """
    返回 {"text", "accepted", "reason", "ms", "model"}。
    未配置 key 时返回 None；校验不过时 accepted=False，调用方直接用模板文案。
    """
    if not available():
        return None
    import time as _t
    t0 = _t.time()
    key = os.environ["LLM_API_KEY"]
    sess = _session()
    if sess is None:
        return None
    model = model_name()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
        ],
        "temperature": 0.3,
        "max_tokens": 220,
        "stream": False,
    }

    def _done(text: str, accepted: bool, reason: str) -> dict:
        return {"text": text, "accepted": accepted, "reason": reason,
                "ms": int((_t.time() - t0) * 1000), "model": model}

    try:
        r = sess.post(
            os.environ.get("LLM_BASE_URL", DEFAULT_BASE).rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload, timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:  # noqa: BLE001
        return _done("", False, f"调用失败：{e.__class__.__name__}")

    text = re.sub(r"[#*>`]", "", text).strip()
    if not text:
        return _done("", False, "模型返回空输出")

    allowed = _allowed_numbers(facts)
    bad = [n for n in _numbers(text) if n not in allowed and n.replace(".0", "") not in allowed]
    if bad:
        return _done(text, False, f"出现事实包以外的数字 {bad}，整段丢弃")
    cn = _CN_PCT_RE.findall(text)
    if cn:
        return _done(text, False, f"用中文数词表示比例 {cn}，无法与事实包核对，整段丢弃")
    if len(text) > 260:
        return _done(text, False, "超出长度上限 260 字，整段丢弃")
    return _done(text, True, "数字与数词校验通过")


def raw_chat(system: str, user: str, timeout: float = 25.0,
             max_tokens: int = 1400, temperature: float = 0.2) -> Optional[str]:
    """原样返回模型输出，不做数字闸门。

    只给「补全行业知识」这类结构化任务用（core/industry/knowledge.py）：
    那边要的是 JSON，校验靠结构化 schema 而不是数字白名单。
    **对话回答的润色必须走 polish()**，不许从这里绕过去——
    少一道闸门，迟早会有一句带假数字的口播稿被念出来。
    """
    if not available():
        return None
    sess = _session()
    if sess is None:
        return None
    payload = {
        "model": model_name(),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    try:
        r = sess.post(
            os.environ.get("LLM_BASE_URL", DEFAULT_BASE).rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}",
                     "Content-Type": "application/json"},
            json=payload, timeout=timeout,
        )
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception:  # noqa: BLE001
        return None


def stat() -> dict:
    """给状态接口与启动日志用。只报是否存在，不回显 key 的任何片段。"""
    has_key = bool(os.environ.get("LLM_API_KEY"))
    return {
        "on": enabled(),
        "has_key": has_key,
        "model": model_name() if has_key else "",
        "base": os.environ.get("LLM_BASE_URL", DEFAULT_BASE) if has_key else "",
    }
