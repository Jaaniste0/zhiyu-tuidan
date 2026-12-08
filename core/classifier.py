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

# --------------------------------------------------------------------- 原因定义
REASON_DEFS: Dict[str, dict] = {
    "SIZE": {
        "name": "尺码预期偏差",
        "short": "尺码",
        "tone": "amber",
        "desc": "实际版型/尺寸与直播口头表述或详情页尺码表的预期不一致",
    },
    "COLOR": {
        "name": "色差预期",
        "short": "色差",
        "tone": "violet",
        "desc": "直播间布光与屏幕显色造成实物颜色预期偏差",
    },
    "SHED": {
        "name": "掉毛/浮毛争议",
        "short": "掉毛",
        "tone": "rose",
        "desc": "毛绒类商品浮毛脱落超出买家可接受范围",
    },
    "MATERIAL": {
        "name": "材质手感不符",
        "short": "材质",
        "tone": "teal",
        "desc": "克重、成分、手感与宣传描述不符",
    },
    "LOGISTICS": {
        "name": "物流破损",
        "short": "物流",
        "tone": "slate",
        "desc": "运输环节造成外箱/包装破损并波及商品本体",
    },
    "CRAFT": {
        "name": "做工瑕疵",
        "short": "做工",
        "tone": "orange",
        "desc": "走线、五金、包边等生产端瑕疵",
    },
    "DELAY": {
        "name": "发货延迟",
        "short": "延迟",
        "tone": "blue",
        "desc": "超出承诺时效发货，买家等不及或错过使用场景",
    },
    "MISSING": {
        "name": "漏发/配件缺失",
        "short": "漏发",
        "tone": "green",
        "desc": "主件或承诺赠品、配件未随包发出",
    },
    "OTHER": {
        "name": "其他/主观不满意",
        "short": "其他",
        "tone": "gray",
        "desc": "无明确商品质量指向的退货",
    },
}

REASON_ORDER = ["SIZE", "COLOR", "SHED", "MATERIAL", "LOGISTICS", "CRAFT", "DELAY", "MISSING", "OTHER"]

# --------------------------------------------------------------------- 关键词表
# 词 -> 权重。权重差来自误报率：越专属的词给越高分。
LEXICON: Dict[str, Dict[str, float]] = {
    "SIZE": {
        "偏小": 2.6, "偏大": 2.4, "小一码": 2.6, "大一码": 2.6, "尺码": 2.0,
        "码数": 1.8, "号码": 1.2, "尺码表": 2.2, "均码": 1.6, "版型": 2.0,
        "胸围": 1.8, "肩宽": 1.8, "袖长": 1.6, "腰围": 1.6, "穿不进": 2.4,
        "穿不上": 2.2, "紧": 1.2, "紧绷": 1.8, "太紧": 2.2, "套不进": 2.2,
        "塞不进": 2.0, "盖不住": 1.8, "尺寸不对": 2.4, "尺寸": 1.4,
        "四角": 1.2, "床": 1.0, "被子": 1.2, "偏瘦": 1.6, "偏肥": 1.4,
        "换大一码": 2.6, "拍大一码": 2.4, "短两": 1.8, "短了": 1.6,
    },
    "COLOR": {
        "色差": 3.0, "偏灰": 2.2, "偏黄": 2.2, "偏红": 2.2, "偏暗": 2.0,
        "发黄": 2.0, "发灰": 2.0, "两个色": 2.6, "不是一个色": 2.6,
        "颜色": 1.8, "色号": 2.0, "打光": 2.4, "直播间是": 1.8,
        "实物比": 1.8, "实物颜色": 2.6, "屏幕": 1.6, "土黄": 2.2,
        "雾霾蓝": 1.8, "焦糖": 1.4, "奶白": 1.2, "米白": 1.2, "脏粉": 1.8,
        "深两个": 2.4, "显色": 1.6, "不是这个颜色": 2.6,
    },
    "SHED": {
        "掉毛": 3.0, "浮毛": 2.8, "绒毛": 2.0, "起毛": 1.8, "一手毛": 2.8,
        "全是毛": 2.6, "沾": 1.4, "毛领": 1.6, "颗粒绒": 1.6, "掉得": 2.2,
        "满地": 1.8, "粘毛": 2.2, "脱落": 1.6, "绒毛掉": 2.8, "过敏": 1.8,
        "扫都扫不干净": 2.2, "一抖": 2.2, "一抓一把": 2.8,
    },
    "MATERIAL": {
        "手感": 2.6, "材质": 2.4, "化纤": 2.4, "成分": 2.2, "纯羊毛": 2.2,
        "不是全棉": 2.6, "全棉": 1.6, "起球": 2.2, "薄很多": 2.4, "太薄": 2.2,
        "透光": 2.0, "发硬": 2.2, "发涩": 2.2, "味道": 1.8, "塑料味": 2.4,
        "胶味": 2.4, "头层皮": 1.8, "克重": 2.2, "跟说的": 1.8, "不像": 1.4,
    },
    "LOGISTICS": {
        "破损": 3.0, "压扁": 2.6, "压痕": 2.4, "箱子破": 2.8, "包装破": 2.6,
        "包装袋破": 2.8, "外箱": 2.2, "折断": 2.4, "瘪": 2.2, "暴力": 2.4,
        "快递": 1.6, "物流": 1.8, "泡过": 2.4, "霉点": 2.2, "蹭掉": 2.4,
        "变形": 1.8, "折痕": 1.8, "污渍": 2.0, "沾了灰": 2.2, "划痕": 2.2,
    },
    "CRAFT": {
        "线头": 2.6, "走线": 2.6, "开线": 2.6, "脱线": 2.6, "跳线": 2.6,
        "拉链": 2.4, "卡住": 1.8, "扣子": 2.0, "歪": 1.8, "小洞": 2.4,
        "包边": 2.2, "散开": 2.0, "五金": 2.0, "缝": 1.8, "做工": 2.2,
        "瑕疵": 2.2, "破了": 1.6,
    },
    "DELAY": {
        "没发货": 3.0, "不发货": 3.0, "十天": 2.2, "才发": 2.4, "压了": 2.0,
        "催了": 2.2, "承诺": 1.8, "时效": 2.0, "赶不上": 2.2, "预售": 1.8,
        "很慢": 2.2, "一周才": 2.4, "迟迟": 2.2,
    },
    "MISSING": {
        "漏发": 3.0, "少发": 2.8, "没发": 2.4, "只发了": 2.8, "只发了一只": 3.0,
        "缺": 1.6, "赠品": 2.0, "配件": 1.8, "枕套": 1.4, "没给": 2.2,
        "缺失": 2.2, "少一件": 2.6,
    },
    "OTHER": {
        "不满意": 1.6, "不喜欢": 2.0, "用不上": 2.2, "就是想退": 2.4,
        "没什么问题": 1.8, "花色": 1.4, "后悔": 2.0,
    },
}

# 平台粗口径退货原因 -> 各细因的额外先验（对数域加项）
COARSE_PRIOR: Dict[str, Dict[str, float]] = {
    "七天无理由退货": {"SIZE": 0.9, "COLOR": 0.5, "OTHER": 1.1, "SHED": 0.1},
    "描述不符": {"COLOR": 1.0, "MATERIAL": 0.9, "SIZE": 0.4, "SHED": 0.4},
    "质量问题": {"CRAFT": 1.0, "SHED": 0.8, "MATERIAL": 0.6, "LOGISTICS": 0.5},
    "物流问题": {"LOGISTICS": 1.3, "DELAY": 1.0},
    "其他": {"OTHER": 1.0, "MISSING": 0.5},
    "不喜欢/效果不好": {"OTHER": 1.3, "COLOR": 0.4, "MATERIAL": 0.3},
}

# --------------------------------------------------------------------- 子维度
# 子类只在「类目允许集」里选：家纺不存在「版型偏小」，服饰不存在「床品尺寸不符」。
# 权重比主因表更细，因为这些词本身就是人写评价时的落点。
SUBTYPE_KW = {
    "SIZE": [
        ("版型偏小", {"偏小": 3, "小一码": 3, "小一号": 3, "小了一圈": 3, "穿不进": 3, "穿不进去": 3,
                  "穿不上": 2, "太紧": 2, "紧": 1, "拍大一码": 3, "换大一码": 3, "胸围": 2,
                  "胳膊": 2, "偏瘦": 2, "收太狠": 2, "短马": 1}),
        ("版型偏大", {"偏大": 3, "大一码": 3, "大一圈": 3, "太肥": 3, "袖子能盖": 3, "像 xl": 3}),
        ("床品尺寸不符", {"床": 2, "被套": 3, "四角": 3, "盖不住": 3, "套不进": 3, "塞不进": 3,
                     "枕套": 2, "加大款": 3, "尺寸明显不对": 3, "被子": 2, "短了两厘米": 3,
                     "对不上": 2, "通用尺寸": 2}),
        ("标注尺码不规范", {"均码": 3, "尺码表": 3, "标注": 3, "标的是": 2}),
    ],
    "COLOR": [
        ("直播打光色差", {"打光": 3, "直播间": 2, "直播里": 2, "屏幕": 2, "挂在那里": 2, "主播穿": 3,
                    "差太多": 2, "完全两个色": 2, "两个颜色": 2}),
        ("实物偏深", {"偏深": 3, "深两个": 3, "偏暗": 3, "发灰": 3, "偏灰": 2, "土黄": 3,
                  "发黄": 3, "偏红": 3, "脏粉": 3, "发闷": 2}),
        ("实物偏浅", {"偏浅": 3, "发白": 3, "浅了": 3}),
    ],
    "SHED": [
        ("浮毛脱落", {"浮毛": 3, "一手毛": 3, "一抖": 3, "全是毛": 3, "绒毛一直掉": 2,
                  "沾一层": 2, "一抓一把": 3}),
        ("清洗后掉毛", {"洗": 3, "下水": 3, "脱水": 3}),
        ("售后承诺未兑现", {"抗掉毛": 3, "广告写": 2, "说是": 2}),
    ],
    "LOGISTICS": [
        ("外箱破损", {"外箱": 3, "箱子破": 3, "盒子瘪": 3, "压扁": 3, "快递箱破": 3}),
        ("内包装破损", {"包装袋破": 3, "包装破": 2, "内包装": 3, "大口子": 3}),
        ("受潮/污染", {"泡过": 3, "霉点": 3, "污渍": 3, "沾了灰": 2, "压痕": 2}),
    ],
    "CRAFT": [
        ("走线/缝合", {"走线": 3, "线头": 3, "开线": 3, "脱线": 3, "跳线": 3, "包边": 3,
                  "散开": 2, "小洞": 2}),
        ("五金/配件", {"拉链": 3, "扣子": 3, "五金": 3, "卡住": 3}),
    ],
    "MATERIAL": [
        ("成分与宣传不符", {"化纤": 3, "纯羊毛": 3, "成分": 3, "头层皮": 3, "全棉": 3,
                    "起球": 2, "手感": 2, "发硬": 2, "发涩": 2}),
        ("克重/厚度不足", {"薄": 3, "透光": 3, "克重": 3, "厚实": 3}),
        ("气味异常", {"味道": 4, "塑料味": 5, "胶味": 5}),
    ],
    "DELAY": [
        ("超时发货", {"没发货": 3, "才发": 3, "迟迟": 3, "一周才": 3, "十天": 3, "催了": 3,
                  "赶不上": 2}),
        ("预售超期", {"预售": 3, "压了": 3, "承诺": 2}),
    ],
    "MISSING": [
        ("主件漏发", {"只发了": 3, "只发了一只": 3, "少一件": 3, "被套": 2}),
        ("赠品/配件漏发", {"赠品": 3, "配件": 3, "防尘袋": 3, "毛球修剪器": 3, "枕套": 2,
                     "手套": 2, "毛领": 2}),
    ],
    "OTHER": [("主观不满意", {"不满意": 3, "不喜欢": 3, "用不上": 3, "后悔": 3})],
}

# 类目 -> 允许的子类集合；未列出的类目不限制
SUBTYPE_ALLOW = {
    "家纺": {"SIZE": {"床品尺寸不符", "标注尺码不规范"}},
    "服饰": {"SIZE": {"版型偏小", "版型偏大", "标注尺码不规范"}},
}

FALLBACK_SUBTYPE = {
    "SIZE": "尺寸预期不符", "COLOR": "颜色预期不符", "SHED": "浮毛脱落",
    "MATERIAL": "材质不符", "LOGISTICS": "包装破损", "CRAFT": "做工瑕疵",
    "DELAY": "发货慢", "MISSING": "漏发", "OTHER": "主观不满意",
}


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


# --------------------------------------------------------------------- 匹配器
# 词表 → 自动机，模块导入时建一次。单条文本的匹配复杂度从
# O(词表 × 文本长度) 降到 O(文本长度)，装载 7,380 条数据的差距是一个数量级。
def _build_lexicon_ac() -> Automaton:
    pats: Dict[str, List[tuple]] = {}
    for reason, table in LEXICON.items():
        for word, w in table.items():
            pats.setdefault(word, []).append((reason, word, w))
    return Automaton(pats)


def _build_subtype_ac():
    pats: Dict[str, List[tuple]] = {}
    order: Dict[Tuple[str, str], int] = {}
    for label, rules in SUBTYPE_KW.items():
        for idx, (name, table) in enumerate(rules):
            order[(label, name)] = idx
            for kw, w in table.items():
                pats.setdefault(kw, []).append((label, name, kw, w))
    return Automaton(pats), order


_LEX_AC = _build_lexicon_ac()
_SUBTYPE_AC, _SUBTYPE_ORDER = _build_subtype_ac()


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
    if not features:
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
        # 文本、图像、粗标签全无信号：显式落到「其他」，并把置信度压低
        return {
            "label": "OTHER", "name": REASON_DEFS["OTHER"]["name"], "subtype": "信号不足",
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


if __name__ == "__main__":
    for t, c in [
        ("平时穿 M 号，这件 M 穿上胳膊抬不起来，明显偏小一码", "七天无理由退货"),
        ("直播间打光下是奶白色，收到偏灰，色差太大", "描述不符"),
        ("毛毯一抖全是浮毛，黑裤子沾一层", "质量问题"),
        ("快递箱破了，皮衣肩部蹭掉一块皮", "物流问题"),
    ]:
        r = classify(t, c)
        print(f"{r['name']:<10} conf={r['confidence']:<5} subtype={r['subtype']:<8} {t[:24]}")
