"""
多意图拆解：一句里问了三四件事时，拆成几个独立问题分别算，再拼成一份回复。

为什么需要
    真实商家不会按模板提问。一次输入里经常是这样的：
        「皮衣为什么退货高？能省多少钱？我现在该改哪里？」
        「尺码的差评原文给我看几条，另外顺手算一下降五个点能省多少」
    早先的实现只认一个意图：整句话进 _intent()，谁的分高听谁的，
    另外两个问题直接被吞掉——用户得再问两遍，而他不一定知道自己被吞了。

拆解的边界（这一步最容易做坏）
    切得太碎：把「尺码偏小，穿不下」拆成两个问题，各答一半，比不拆更差。
    所以不是「见标点就切」，而是：只在有明确多问信号的地方切，切完还要验。
        1. 强标点 —— ；。！？ 换行：几乎必然是两句话
        2. 连接词 —— 另外 / 顺便 / 还有 / 以及 / 同时：明确的多问信号
        3. 逗号   —— 只有两侧各自都能落进业务范围时才切
    切完用「意图是否真的不同」再筛一遍：同意图的子句合并回去。

指代继承
    「皮衣为什么退货高，能省多少钱」——第二个子句没提商品，
    但它说的是同一件皮衣。所以子句自身没解析出商品/原因时，继承前面最近的，
    否则第二个模块会去算全店，答案对但答非所问。
"""

from __future__ import annotations

import re
from typing import Callable, List

#: 最多拆几个。拆太多会让回复变成流水账，而且每个模块都要算一遍指标。
MAX_PARTS = 3

_SPLIT_STRONG = re.compile(r"[；;。！!？?\n]+")
_SPLIT_CONN = re.compile(
    r"(?:另外|顺便问一下|顺便问|顺便|还有|以及|同时|再帮我|然后帮我|"
    r"第二个问题|第二个|再问一下|再算一下|再看一下)")
_SPLIT_COMMA = re.compile(r"[，,]+")

#: 太短的片段不单独成问（「还有呢」这种）
_MIN_LEN = 4


def _clean(s: str) -> str:
    return (s or "").strip(" 　\t，,。.、；;：:！!？?").strip()


def split_clauses(q: str, has_signal: Callable[[str], bool]) -> List[str]:
    """把一句话切成若干子句。has_signal 判「这段是不是在问店里的业务」。

    返回长度 ≥ 2 才有拆分意义；否则调用方应当走原来的单意图路径。
    """
    text = (q or "").strip()
    if not text:
        return []

    # 第一刀：强标点
    rough = [_clean(x) for x in _SPLIT_STRONG.split(text)]

    # 第二刀：连接词。连接词两侧往往是两个完整的问题，
    # 即使中间没有标点（「能省多少钱还有该改哪里」）也该切开。
    stage2: List[str] = []
    for seg in rough:
        if not seg:
            continue
        stage2.extend(_clean(x) for x in _SPLIT_CONN.split(seg))

    # 第三刀：逗号。这一刀最危险，只切「两侧各自都是业务问题」的情况。
    # 「尺码偏小，穿不下」→ 右半边没有业务信号 → 不切，保持一句。
    stage3: List[str] = []
    for seg in stage2:
        if not seg:
            continue
        pieces = [_clean(x) for x in _SPLIT_COMMA.split(seg)]
        pieces = [x for x in pieces if x]
        if len(pieces) <= 1:
            stage3.append(seg)
            continue
        buf = pieces[0]
        for nxt in pieces[1:]:
            if has_signal(buf) and has_signal(nxt):
                stage3.append(buf)
                buf = nxt
            else:
                buf = f"{buf}，{nxt}"
        stage3.append(buf)

    out: List[str] = []
    for seg in stage3:
        seg = _clean(seg)
        if not seg:
            continue
        if len(seg) < _MIN_LEN or not has_signal(seg):
            # 太短的片段（「还有呢」）和没有业务信号的片段（「谢谢」）都不单独成问，
            # 但也不能直接丢——拼回上一句，用户原话不丢字。
            # 上一句还不存在时（整句第一段就是「你好」）才真的丢掉。
            if out:
                out[-1] = f"{out[-1]} {seg}"
            continue
        out.append(seg)
    return out


def merge_same(plan: List[dict]) -> List[dict]:
    """同 (意图, 商品, 原因) 的子句只保留一条——用户重复问同一件事不必答两遍。"""
    seen = set()
    out: List[dict] = []
    for item in plan:
        sku_id = (item.get("sku") or {}).get("sku_id") if isinstance(item.get("sku"), dict) else None
        sig = (item.get("intent"), sku_id, item.get("reason"))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(item)
    return out
