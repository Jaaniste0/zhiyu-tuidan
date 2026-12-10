"""
行业自识别：从上传的表里判断「这家店在做什么生意」。

为什么不能问用户
    商家上传的是一张订单评价表，心里想的是「快告诉我问题在哪」，
    不是「先做一道行业选择题」。所以先自己判，判完把结论摆在界面上，
    判错了让用户一句话改掉——这比一上来就问到底做什么生意少一步。

三类信号（都只看「值」，不看列名）
    1. 商品名 / 类目名里出现的行业词：皮衣、奶茶、精华、路由器……
       这类信号最硬，因为它直接就是商品本身。
    2. 类目字段：服饰、餐饮、美妆——平台自己的分类体系，直接对得上。
    3. 评价正文里的行业词：用各档案自己的关键词表去扫一段样本。
       这类信号最软（「太甜」也可能出现在评价水果里），所以权重最低。

一个刻意的保守设计
    得分不够就承认识别不出，退回「通用零售服务」档案。
    通用档案只保留了任何生意都会有的原因（质量/描述/物流/时效/服务），
    宁可泛一点，也不要把奶茶的「太甜」硬套成服装的「色差」——
    后者商家看一眼就不信这套系统了。
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

import pandas as pd

from core import industry
from core.industry.base import Profile

#: 各信号权重。乘积而不是相加，是为了让「商品名全是奶茶」压过「评价里有几个甜字」
W_NAME = 3.0
W_CAT = 2.0
W_TEXT = 0.35
#: 低于这个分就认「识别不出」。值是拿四个行业的演示/真实表反复试出来的：
#: 真·奶茶表（商品名 12 个全中）得分 40+，而一张纯数字的账单表得分 0–3。
MIN_SCORE = 6.0
#: 扫描评价正文的样本量。两万行的表扫全量没必要，前 800 条足够代表行业词汇
TEXT_SAMPLE = 800


def _values(df: pd.DataFrame, cols: List[str], limit: int = 0) -> List[str]:
    out: List[str] = []
    for c in cols:
        if c not in df.columns:
            continue
        s = df[c].dropna().astype(str)
        if limit:
            s = s.head(limit)
        out.extend(x for x in s.tolist() if x and x != "nan")
    return out


def _count_hits(words: List[str], vocab: List[str]) -> int:
    """统计 vocab 里有多少个词出现在这些值里（同一个词只算一次）。"""
    if not words or not vocab:
        return 0
    blob = " ".join(dict.fromkeys(words))
    return sum(1 for w in vocab if w and w in blob)


def _text_score(texts: List[str], lexicon: Dict[str, Dict[str, float]]) -> float:
    """评价正文的行业词汇得分：按不同词的个数计，不按权重累加。

    用个数而不是权重，是因为各档案的权重表量纲不同（服装最高 3.0，餐饮也 3.0，
    但密度差很多），按个数统计更公平；再对重复出现做对数压缩，避免
    「一条评价里出现 8 次太甜」把整段文本算成 8 分。
    """
    if not texts:
        return 0.0
    blob = "\n".join(texts)
    if not blob:
        return 0.0
    hit = 0
    for table in lexicon.values():
        for w in table:
            if w and w in blob:
                hit += 1
    return hit


def score_all(df: pd.DataFrame, profiles: Optional[List[Profile]] = None) -> List[dict]:
    """给每份档案打分，返回按分数降序的列表。"""
    names = _values(df, ["product_name", "cat2", "cat1"], limit=400)
    cats = _values(df, ["cat1", "cat2"])
    texts = _values(df, ["review"], limit=TEXT_SAMPLE)

    rows = []
    for p in (profiles or [industry.get(k) for k in industry.keys()]):
        if p.key == "general":
            continue                      # 通用档案只做兜底，不参与竞争
        n_name = _count_hits(names, p.aliases)
        n_cat = _count_hits(cats, p.aliases + p.categories)
        t_raw = _text_score(texts, p.lexicon)
        t_score = math.log1p(t_raw) * 4.0      # 4 = 让「词汇覆盖 30 个」得分与「3 个商品名」相当
        score = W_NAME * n_name + W_CAT * n_cat + W_TEXT * t_score
        rows.append({
            "key": p.key, "name": p.name, "score": round(score, 1),
            "signals": {"product_name": n_name, "category": n_cat, "review_terms": int(t_raw)},
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def detect(df: pd.DataFrame) -> dict:
    """返回 {key, name, confidence, decided_by, scores, evidence, note}。

    confidence 是「相对得分占比」，不是校准过的概率——界面上展示成
    「识别为奶茶店 · 置信 82%」时，它表达的是「比第二名的可能性高多少」，
    这一点在回执里写清楚，不装成概率。
    """
    rows = score_all(df)
    if not rows:
        p = industry.get("general")
        return {"key": p.key, "name": p.name, "confidence": 0.0,
                "decided_by": "fallback", "scores": [],
                "note": "没有可用信号，退回通用档案"}

    top = rows[0]
    second = rows[1]["score"] if len(rows) > 1 else 0.0
    total = sum(r["score"] for r in rows) or 1.0

    if top["score"] < MIN_SCORE:
        p = industry.get("general")
        return {
            "key": p.key, "name": p.name, "confidence": 0.0, "decided_by": "fallback",
            "scores": rows,
            "note": f"最高分只有 {top['score']}（阈值 {MIN_SCORE}），识别不出细分行业，"
                    f"用通用档案",
        }

    # 领先程度：与第二名拉开越大越可信；只有一个候选时按分数饱和给 0.9
    lead = 1.0 if second <= 0 else (top["score"] - second) / max(top["score"], 1e-6)
    share = top["score"] / total
    conf = round(min(0.95, 0.5 * share + 0.5 * lead), 2)

    ev = []
    s = top["signals"]
    if s["product_name"]:
        ev.append(f"商品名命中 {s['product_name']} 个行业词")
    if s["category"]:
        ev.append(f"类目命中 {s['category']} 个行业词")
    if s["review_terms"]:
        ev.append(f"评价正文命中 {s['review_terms']} 个行业词")

    return {
        "key": top["key"], "name": top["name"],
        "confidence": conf, "decided_by": "auto",
        "scores": rows,
        "evidence": ev,
        "note": "置信度是「相对得分占比」而非校准概率；判错可直接换行业",
    }


def build_profile(key: str) -> Profile:
    return industry.get(key)


# ---------------------------------------------------------------- 从提问里读行业
#: 提问里出现几个行业名词才算「像是在问另一个行业」。
#: 定 1 而不是 2，是因为一句话里能出现两个行业名的概率极低，
#: 而「奶茶店差评率怎么样」只出现一个「奶茶」，就该提示。
MIN_TEXT_HITS = 1


def _unique_terms(p: Profile, others: List[Profile]) -> List[str]:
    """只属于这一门生意的关键词（别的档案词表里都没有）。

    为什么要这一层：问「差评里太甜最多」时句子里的行业名词只有一个「差评」，
    光靠别名判不出行业；而「太甜」只在餐饮的词表里出现，它本身就是强指向。
    反过来「物流」「服务」「质量」这些每个行业都有的词，一律不算——
    拿它们判行业，等于每句话都在命中所有档案。
    """
    mine = {w for table in p.lexicon.values() for w in table if w and len(w) >= 2}
    if not mine:
        return []
    used = set()
    for o in others:
        for table in o.lexicon.values():
            used |= {w for w in table if w}
    return sorted(mine - used)


def detect_text(text: str) -> Optional[dict]:
    """从一句提问里判断「用户在说的像是哪个行业」。

    和 score_all 的区别：那边看的是表（商品名/类目/评价），这里只有一句话。
    信号分两类：行业名词（别名/类目，最硬）与**专属关键词**（只有这门生意有的词，
    如「太甜」「掉毛」）。通用词（物流、服务、质量）刻意不算——它们每句都命中。

    返回 None 表示「这句话看不出行业」，或者「看不出的程度还不足以推翻当前档案」。
    调用方拿它做的是**提示**，不是自动换档：一句话就换掉商家整份数据的归因口径，
    风险远大于收益。要换由用户点一下。
    """
    q = (text or "").strip()
    if len(q) < 2:
        return None
    profiles = [industry.get(k) for k in industry.keys() if k != "general"]
    rows = []
    for p in profiles:
        vocab = list(dict.fromkeys(list(p.aliases) + list(p.categories)))
        hit_words = [w for w in vocab if w and w in q]
        others = [o for o in profiles if o.key != p.key]
        own_words = [w for w in _unique_terms(p, others) if w in q]
        if not hit_words and not own_words:
            continue
        # 长词优先：同时命中「咖啡」和「咖啡店」时，命中的字越多越说明说得具体。
        # 别名/类目按原样计分，专属词打七折——它比商品名软一档。
        strength = sum(min(4, len(w)) for w in hit_words) + \
            0.7 * sum(min(4, len(w)) for w in own_words)
        rows.append({"key": p.key, "name": p.name,
                     "words": list(dict.fromkeys(hit_words + own_words))[:6],
                     "hits": len(hit_words) + len(own_words),
                     "score": round(strength, 1)})
    if not rows:
        return None
    rows.sort(key=lambda r: (r["score"], r["hits"]), reverse=True)
    top = rows[0]
    if top["hits"] < MIN_TEXT_HITS:
        return None
    second = rows[1]["score"] if len(rows) > 1 else 0.0
    # 两个行业得分打平（「奶茶和皮衣哪个退货高」）时不提示——用户是在对比，不是问错
    if second and abs(top["score"] - second) < 1e-6:
        return None
    top["runner"] = rows[1]["name"] if len(rows) > 1 else ""
    return top
