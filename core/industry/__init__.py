"""
行业层的入口：有哪些档案、当前用哪份、怎么切。

一条硬规则
    切档案只改「怎么解释数据」，绝不改「数据是多少」。
    classify() 的原因体系、advice 的动作、界面的用词都来自档案；
    但退货率、损耗、周期这些数字由 metrics 从原始表算，与档案无关。
    所以换行业之后，同一份数据的金额不会动，动的只有说法。

线程安全
    Flask 是多线程的，切档案发生在「装载数据集」这一步（process 级、低频），
    而读档案发生在每一次请求里。做法是：档案对象构造好之后不再修改，
    切换时用一次原子赋值把新对象挂到 _ACTIVE 上；读方拿到的要么是旧的完整体，
    要么是新的完整体，不会拿到改了一半的表。
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from core.industry.base import DEFAULT_LABELS, Profile, from_dict
from core.industry.builtin import BUILTIN, FALLBACK_KEY

_LOCK = threading.RLock()
_CACHE: Dict[str, Profile] = {}
_ACTIVE: Optional[Profile] = None


def get(key: str) -> Profile:
    """按 key 取档案。未知 key 退回通用档案，而不是抛错——
    线上不该因为一个拼错的行业名就让整个服务起不来。"""
    k = (key or "").strip().lower()
    with _LOCK:
        if k in _CACHE:
            return _CACHE[k]
        builder = BUILTIN.get(k)
        if builder is None:
            builder = BUILTIN[FALLBACK_KEY]
            k = FALLBACK_KEY
        p = builder()
        _CACHE[k] = p
        return p


def keys() -> List[str]:
    return list(BUILTIN.keys())


def active() -> Profile:
    global _ACTIVE
    if _ACTIVE is None:
        with _LOCK:
            if _ACTIVE is None:
                _ACTIVE = get("apparel")
    return _ACTIVE


def set_active(p: Profile) -> Profile:
    """挂上当前档案，并通知归因/建议两层换表。返回挂上的那份，便于调用方回执。"""
    global _ACTIVE
    p.validate()
    with _LOCK:
        _ACTIVE = p
    # 延迟导入：classifier 依赖 industry，这里是 industry 反过来通知它
    from core import advice, classifier
    classifier.use_profile(p)
    advice.use_profile(p)
    return p


def activate(key: str) -> Profile:
    return set_active(get(key))


def register(p: Profile) -> Profile:
    """登记一份外部来源的档案（模型补全 / 手工修正）。key 相同则覆盖缓存。"""
    with _LOCK:
        _CACHE[p.key] = p
    return p


def listing() -> List[dict]:
    """给前端/接口用：每份档案的瘦身描述。"""
    out = []
    for k in BUILTIN:
        p = get(k)
        out.append({"key": p.key, "name": p.name, "short": p.short, "desc": p.desc,
                    "labels": p.labels, "samples": p.samples,
                    "reasons": [{"code": c, "name": p.reasons[c]["name"],
                                 "tone": p.reasons[c]["tone"]} for c in p.reason_order]})
    return out


__all__ = ["Profile", "DEFAULT_LABELS", "from_dict", "get", "keys", "active",
           "set_active", "activate", "register", "listing"]
