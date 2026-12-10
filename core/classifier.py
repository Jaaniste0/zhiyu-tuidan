"""
退货原因归因引擎（确定性）。

设计原则（与另外三个项目保持同一套取舍）：
    判定不交给大模型。归因是「规则打分 + 结构化先验 + 图像特征」三路加权后
    取 argmax，同一个输入永远得到同一个输出，置信度可解释、可复算。
    大模型只在最后一步把已经算好的结论说成人话（core/llm_client.py 可选）。

三路信号
    text    : 差评原文关键词表，加权求和
    prior   : 平台粗口径退货原因（七天无理由 / 质量问题 / 描述不符 / 物流问题）给的对数先验
    image   : 差评图经 PIL 提取的色相/亮度/饱和度偏移，只在「色差」上有意义

输出
    label        细归因（9 类）
    subtype      子维度（如「版型偏小」「床品尺寸不符」），用于回答「为什么这款退货高」
    confidence   softmax 后的最大概率
    evidence     命中的关键词与权重，直接给到右侧回执栏
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from core import features
from core.fastmatch import Automaton

# --------------------------------------------------------------------- 归因表
# 这些名字（REASON_DEFS / REASON_ORDER / LEXICON / COARSE_PRIOR / SUBTYPE_KW）
# 原先在本模块里写死成服装那一套，现在由「行业档案」提供（core/industry/）。
# 之所以仍然保留同样的模块级名字，是因为 metrics、agent、learned、tools 都在读它们：
# 换档案时只要把这些名字重新指向新表，上层一行都不用改。
#
# 注意：这里存的是对档案内部 dict 的引用，没有任何一处会去改它们。
# 档案对象构造完就不再变；切换时整体换引用，读方要么看到旧的、要么看到新的。
PROFILE_KEY: str = ""
REASON_DEFS: Dict[str, dict] = {}
REASON_ORDER: List[str] = []
LEXICON: Dict[str, Dict[str, float]] = {}
COARSE_PRIOR: Dict[str, Dict[str, float]] = {}
SUBTYPE_KW: Dict[str, list] = {}
SUBTYPE_ALLOW: Dict[str, Dict[str, set]] = {}
FALLBACK_SUBTYPE: Dict[str, str] = {}

_LEX_AC: Optional[Automaton] = None
_SUBTYPE_AC: Optional[Automaton] = None
_SUBTYPE_ORDER: Dict[Tuple[str, str], int] = {}


def _build_lexicon_ac(lexicon: Dict[str, Dict[str, float]]) -> Automaton:
    pats: Dict[str, List[tuple]] = {}
    for reason, table in lexicon.items():
        for word, w in table.items():
            pats.setdefault(word, []).append((reason, word, w))
    return Automaton(pats)


def _build_subtype_ac(subtypes: Dict[str, list]):
    pats: Dict[str, List[tuple]] = {}
    order: Dict[Tuple[str, str], int] = {}
    for label, rules in subtypes.items():
        for idx, (name, table) in enumerate(rules):
            order[(label, name)] = idx
            for kw, w in table.items():
                pats.setdefault(kw, []).append((label, name, kw, w))
    return Automaton(pats), order


def use_profile(p) -> None:
    """切换到某份行业档案：换表 + 重建自动机 + 清归因缓存。

    自动机必须重建——它是按词表编译出来的，换词表不重建等于还在用旧词。
    缓存也必须清：缓存键里没有档案，留着就会把服装的判定答给奶茶店。
    """
    global PROFILE_KEY, REASON_DEFS, REASON_ORDER, LEXICON, COARSE_PRIOR
    global SUBTYPE_KW, SUBTYPE_ALLOW, FALLBACK_SUBTYPE
    global _LEX_AC, _SUBTYPE_AC, _SUBTYPE_ORDER

    lex_ac = _build_lexicon_ac(p.lexicon)
    sub_ac, sub_order = _build_subtype_ac(p.subtypes)

    # 先算完再整体赋值：中途抛出异常时，模块里的表还是完整可用的旧档案
    PROFILE_KEY = p.key
    REASON_DEFS = p.reasons
    REASON_ORDER = list(p.reason_order)
    LEXICON = p.lexicon
    COARSE_PRIOR = p.coarse_prior
    SUBTYPE_KW = p.subtypes
    SUBTYPE_ALLOW = p.subtype_allow
    FALLBACK_SUBTYPE = p.fallback_subtype
    _LEX_AC, _SUBTYPE_AC, _SUBTYPE_ORDER = lex_ac, sub_ac, sub_order
    _classify_cached.cache_clear()


_apply_initial = True

_TOKEN_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9]+")

# 规则把话说满的阈值。规则置信低于它才让学习层接手，依据见 tools/experiment.py：
# τ=0.75 时规则覆盖 70.2% 的样本且零误判，再抬高只降覆盖、不涨准确率。
RULE_GATE = 0.75
# 模型接手的两个前置条件：文本得有足够多训练时见过的片段，且模型自己也得有把握。
MODEL_MIN_COVERAGE = 0.20
MODEL_MIN_CONF = 0.25


def _learned():
    """延迟导入：core/learned.py 反过来要用本模块的词表与口径，模块级导入会成环。"""
    from core import learned
    return learned.get()


def _norm(text: str) -> str:
    return (text or "").strip().lower()


def text_scores(text: str) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """关键词加权求和。同一个词只计一次，避免重复堆叠刷分。"""
    scores: Dict[str, float] = {k: 0.0 for k in REASON_ORDER}
    hits: Dict[str, List[str]] = {k: [] for k in REASON_ORDER}
    t = _norm(text)
    if not t:
        return scores, hits
    seen = set()
    for reason, word, w in _LEX_AC.matches(t):
        key = (reason, word)
        if key in seen:
            continue
        seen.add(key)
        scores[reason] += w
        hits[reason].append(word)
    return scores, hits


def image_scores(features: Optional[dict]) -> Dict[str, float]:
    """
    多模态之图像通道。差评图经 PIL 提取：
        hue_shift    买家图与商详主图的平均色相偏移（度，0-180）
        bright_shift 平均亮度差（0-255，负值表示实物更暗）
        sat_shift    平均饱和度差（-1..1）
    只有「色差」能被图像直接支持，其余原因此通道恒为 0，不做牵强归因。
    """
    out = {k: 0.0 for k in REASON_ORDER}
    if not features or "COLOR" not in out:
        # 档案里没有「色差」这类原因（比如餐饮），图像通道不参与打分
        return out
    hue = abs(float(features.get("hue_shift", 0) or 0))
    bright = abs(float(features.get("bright_shift", 0) or 0))
    sat = abs(float(features.get("sat_shift", 0) or 0))
    # 人眼可分辨的色相阈值约 8 度；亮度差 18 以上肉眼即可感知
    score = 0.0
    if hue >= 8:
        score += min(3.0, 0.28 * (hue - 6))
    if bright >= 18:
        score += min(1.6, 0.05 * (bright - 12))
    if sat >= 0.10:
        score += min(1.2, 6.0 * (sat - 0.08))
    out["COLOR"] = round(score, 3)
    return out


def classify(text: str, coarse_reason: str = "", image_features: Optional[dict] = None,
             temperature: float = 1.1, cat1: str = "", use_model: bool = True) -> dict:
    """单条差评归因。返回 label / subtype / confidence / 三路分数 / 证据。

    两段式：规则先答，答不确定时交给学习层。
        规则的强项是可解释——每一个判定都能指到具体哪几个词。
        它的短板在「一句里塞了两个抱怨」时暴露：各原因权重相加取最大，
        后一句套话的权重常常压过主诉。实测 77 条判错样本几乎全是这一类。
        所以这里不是「模型替换规则」，而是：规则有把握就听规则（覆盖 70%），
        没把握才让模型接手（约 30%），模型也含糊就还是退回规则。
    """
    ts, hits = text_scores(text)
    ims = image_scores(image_features)
    prior = COARSE_PRIOR.get(coarse_reason or "", {})

    total: Dict[str, float] = {}
    for r in REASON_ORDER:
        total[r] = ts[r] + ims[r] + prior.get(r, 0.0)

    peak = max(total.values())
    if peak <= 0:
        # 文本、图像、粗标签全无信号：显式落到「其他」，并把置信度压低。
        # 每份档案都应当有 OTHER；万一某份外部档案没有，退到最后一个原因，
        # 而不是抛 KeyError 把整批装载打断。
        none_code = "OTHER" if "OTHER" in REASON_DEFS else REASON_ORDER[-1]
        return {
            "label": none_code, "name": REASON_DEFS[none_code]["name"], "subtype": "信号不足",
            "confidence": 0.34, "scores": total, "evidence": [], "channels": {"text": 0, "prior": 0, "image": 0},
            "note": "三路信号均未命中，归入其他并标记低置信",
            "decided_by": "rule", "model_terms": [], "mixed_with": [],
        }

    # softmax
    exps = {r: math.exp((v - peak) / max(temperature, 0.05)) for r, v in total.items()}
    z = sum(exps.values())
    probs = {r: exps[r] / z for r in exps}

    label = max(probs, key=probs.get)
    subtype = _pick_subtype(label, text, cat1)

    # 次优原因与最优差距过小 → 判定为混因，置信度如实反映。
    # 注意「混因」描述的是**这句话本身**同时指向多个原因，是文本属性，
    # 与最终由规则还是模型拍板无关，所以它一律按规则三路分数算，
    # 不跟着模型置信度走——否则同一份数据的混因条数会随模型有无而跳变。
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    mixed = len(ranked) > 1 and ranked[1][1] >= ranked[0][1] * 0.72
    # 置信度是「规则命中强度归一化」，不是概率校准值；上限 0.95，避免呈现虚假确定性
    conf = round(min(probs[label], 0.95), 3)
    if mixed:
        conf = round(min(conf, 0.72), 3)
    mixed_with = [r for r, p in ranked[1:3] if p >= ranked[0][1] * 0.60] if mixed else []

    decided_by = "rule"
    model_terms: List[str] = []

    # ---------------- 规则没把握：请模型接手 ----------------
    if use_model and conf < RULE_GATE:
        mdl = _learned()
        if mdl is not None:
            # 文本只分析一遍：桶频次、片段、词表命中三样东西在这里一次算齐，
            # 再分发给覆盖率判断、特征拼装和证据挑选，避免同一句话拆三遍。
            counts, by_bucket = features.analyze(text)
            ctx = {"counts": counts, "by_bucket": by_bucket, "ts": ts, "hits": hits}
            if mdl.coverage(ctx) >= MODEL_MIN_COVERAGE:
                mp = mdl.predict(text, coarse_reason, cat1, ctx=ctx)
                if mp["confidence"] >= MODEL_MIN_CONF:
                    label = mp["label"]
                    conf = mp["confidence"]
                    probs = mp["probs"]
                    subtype = _pick_subtype(label, text, cat1)
                    decided_by = "model"
                    model_terms = mp["terms"]

    evidence = [{"word": w, "weight": LEXICON[label][w], "src": "rule"}
                for w in hits.get(label, [])[:6]]
    # 模型判的那些条，把「靠哪些片段判的」也放进证据，前端和导出都能看到依据
    evidence += [{"word": g, "weight": None, "src": "model"} for g in model_terms]

    return {
        "label": label,
        "name": REASON_DEFS[label]["name"],
        "subtype": subtype,
        "confidence": conf,
        "scores": {r: round(v, 2) for r, v in total.items()},
        "probs": {r: round(v, 3) for r, v in probs.items()},
        "evidence": evidence,
        "channels": {
            "text": round(ts[label], 2),
            "prior": round(prior.get(label, 0.0), 2),
            "image": round(ims[label], 2),
        },
        "decided_by": decided_by,
        "model_terms": model_terms,
        "mixed_with": mixed_with,
    }


def _pick_subtype(label: str, text: str, cat1: str = "") -> str:
    rules = SUBTYPE_KW.get(label) or []
    if not rules:
        return FALLBACK_SUBTYPE.get(label, "未细分")
    allow = (SUBTYPE_ALLOW.get(cat1) or {}).get(label)
    t = _norm(text)
    if not t:
        return FALLBACK_SUBTYPE.get(label, "未细分")
    acc: Dict[str, float] = {}
    seen = set()
    for lb, name, kw, w in _SUBTYPE_AC.matches(t):
        if lb != label:
            continue
        key = (lb, name, kw)
        if key in seen:
            continue
        seen.add(key)
        acc[name] = acc.get(name, 0.0) + w
    if not acc:
        return FALLBACK_SUBTYPE.get(label, "未细分")
    pool = [(n, s) for n, s in acc.items() if not allow or n in allow]
    if not pool:
        return FALLBACK_SUBTYPE.get(label, "未细分")
    # 分数优先，同分按词表声明顺序取首个（与逐词遍历的原始行为一致）
    best, best_score = pool[0]
    for name, score in pool[1:]:
        if score > best_score or (score == best_score
                                  and _SUBTYPE_ORDER.get((label, name), 99)
                                  < _SUBTYPE_ORDER.get((label, best), 99)):
            best, best_score = name, score
    return best if best_score > 0 else FALLBACK_SUBTYPE.get(label, "未细分")


@lru_cache(maxsize=1 << 16)
def _classify_cached(text: str, coarse: str, cat1: str):
    """
    批量装载用的缓存版本。演示集与真实导出里同句式差评大量重复，
    缓存命中率通常在六成以上，缓存体一律返回不可变结构，避免调用方互相污染。
    """
    r = classify(text, coarse, None, cat1=cat1)
    return (
        r["label"], r["name"], r["subtype"], r["confidence"],
        tuple((e["word"], e["weight"], e["src"]) for e in r["evidence"]),
        (r["channels"]["text"], r["channels"]["prior"], r["channels"]["image"]),
        tuple(r["mixed_with"]),
        r["decided_by"], tuple(r["model_terms"]),
    )


def classify_many(reviews: Sequence[str], coarses: Sequence[str],
                  cat1s: Sequence[str]) -> Dict[str, list]:
    """
    批量归因，返回可直接挂到 DataFrame 上的列字典。
    相比逐行 iterrows + classify，省掉 Series 构造与重复文本的重复计算。
    """
    labels, names, subtypes, confs, evid, chans, mixed, by = (
        [], [], [], [], [], [], [], [])
    for rv, co, c1 in zip(reviews, coarses, cat1s):
        lb, nm, st, cf, ev, ch, mx, db, mt = _classify_cached(
            rv or "", co or "", c1 or ""
        )
        labels.append(lb)
        names.append(nm)
        subtypes.append(st)
        confs.append(cf)
        evid.append([{"word": w, "weight": wt, "src": s} for w, wt, s in ev])
        chans.append({"text": ch[0], "prior": ch[1], "image": ch[2],
                      "decided_by": db, "model_terms": list(mt)})
        mixed.append(list(mx))
        by.append(db)
    return {
        "归因": labels,
        "归因名称": names,
        "归因子类": subtypes,
        "置信度": confs,
        "归因证据": evid,
        "归因通道": chans,
        "混因": mixed,
        "归因依据": by,
    }


def classify_rows(rows: Iterable[dict]) -> List[dict]:
    out = []
    for r in rows:
        res = classify(r.get("评价内容", ""), r.get("退货原因", ""), r.get("image_features"),
                       cat1=r.get("一级类目", ""))
        merged = dict(r)
        merged.update({
            "归因": res["label"],
            "归因名称": res["name"],
            "归因子类": res["subtype"],
            "置信度": res["confidence"],
            "归因证据": res["evidence"],
            "归因通道": res["channels"],
            "混因": res["mixed_with"],
            "归因依据": res["decided_by"],
        })
        out.append(merged)
    return out


# 模块加载时先挂上默认档案（服装）。这样只用 classifier 的脚本、tools 与测试
# 不必先经过 industry 层，行为与改造前完全一致。
from core.industry import active as _active_industry  # noqa: E402

use_profile(_active_industry())


if __name__ == "__main__":
    for t, c in [
        ("平时穿 M 号，这件 M 穿上胳膊抬不起来，明显偏小一码", "七天无理由退货"),
        ("直播间打光下是奶白色，收到偏灰，色差太大", "描述不符"),
        ("毛毯一抖全是浮毛，黑裤子沾一层", "质量问题"),
        ("快递箱破了，皮衣肩部蹭掉一块皮", "物流问题"),
    ]:
        r = classify(t, c)
        print(f"{r['name']:<10} conf={r['confidence']:<5} subtype={r['subtype']:<8} {t[:24]}")
