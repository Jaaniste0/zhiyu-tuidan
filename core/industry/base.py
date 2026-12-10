"""
行业档案：一个行业「怎么归因、怎么整改、怎么称呼」的全部配置。

为什么要抽出这一层
    这个系统最初只服务海宁的服装直播商户：原因表里有「尺码预期偏差」
    「掉毛/浮毛争议」，整改建议里写的是「口播偏小一码」。这套东西对奶茶店
    是废的——奶茶没有尺码，问题在「太甜」「冰块化太快」「珍珠夹生」。
    但底层要回答的问题一模一样：
        钱从哪漏（问题率 × 单笔损耗） → 漏在哪（问题原因） → 怎么补（整改动作）
    所以把「行业知识」和「算法骨架」分开：骨架（装载、归因、检索、财务、对话）
    一行不改，行业知识整包换掉。

一份档案里有什么
    reasons / lexicon / subtypes   归因要用的原因体系与关键词权重
    advice                         每个原因对应的整改动作、话术、成本、责任人
    labels                         界面用词（服装叫「退货率」，茶饮叫「差评率」）
    aliases / categories           自动识别行业时的信号词
    domain_kw                      判「这句话是不是在问本店的事」的业务词
    samples                        推荐问法，按行业给

边界（这一层不做什么）
    不做计算。档案只决定「怎么解释数据」，不决定「数据是多少」。
    所以换成模型/联网补全的档案时，数字不会变，变的只有说法与建议。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: 每种理由都要有配色，前端条形图按它上色
TONE_POOL = ("amber", "violet", "rose", "teal", "slate", "orange", "blue", "green", "gray")

#: 界面用词的默认值（通用零售口径）。档案里没写的键用这里的。
DEFAULT_LABELS: Dict[str, str] = {
    "problem": "退货",              # 这件不好的事叫什么：退货 / 差评 / 退款
    "problem_rate": "退货率",        # 比率的名字
    "problem_orders": "退货订单",     # 出问题的单
    "order": "订单",
    "item": "商品",                 # 被卖的东西：商品 / 菜品 / 品项
    "item_unit": "SKU",
    "reason": "退货原因",
    "loss": "单笔损耗",              # 一笔问题单平均亏多少
    "store": "店铺",
    "carrier": "承运商",             # 把东西送到客户手上的那一方：快递 / 骑手
    # 成本四桶（财务测算的固定结构，换行业只换名字）
    "cost_ship": "退回运费",
    "cost_pack": "包装耗材",
    "cost_depr": "二次销售折价",
    "cost_cs": "客服处理",
}

#: 一份档案必须齐的键，缺了直接报错——半份档案比没有档案更危险
REQUIRED_KEYS = ("key", "name", "reason_order", "reasons", "lexicon", "advice")


@dataclass
class Profile:
    key: str
    name: str
    short: str = ""
    desc: str = ""

    # ---- 归因体系 ----
    reason_order: List[str] = field(default_factory=list)
    reasons: Dict[str, dict] = field(default_factory=dict)
    lexicon: Dict[str, Dict[str, float]] = field(default_factory=dict)
    coarse_prior: Dict[str, Dict[str, float]] = field(default_factory=dict)
    subtypes: Dict[str, List[Tuple[str, Dict[str, float]]]] = field(default_factory=dict)
    subtype_allow: Dict[str, Dict[str, set]] = field(default_factory=dict)
    fallback_subtype: Dict[str, str] = field(default_factory=dict)

    # ---- 整改建议 ----
    advice: Dict[str, dict] = field(default_factory=dict)

    # ---- 说法 ----
    labels: Dict[str, str] = field(default_factory=dict)

    # ---- 识别信号 ----
    aliases: List[str] = field(default_factory=list)      # 商品名里常见的词
    categories: List[str] = field(default_factory=list)   # 类目词
    domain_kw: List[str] = field(default_factory=list)    # 对话范围判定词
    samples: List[str] = field(default_factory=list)      # 推荐问法

    # ---- 成本与实验 ----
    cost_defaults: Dict[str, float] = field(default_factory=dict)
    ab_reason: Optional[str] = None                        # 有对照实验的原因码，没有就 None

    # ---- 来源与附加 ----
    source: str = "builtin"      # builtin | model | web | manual
    note: str = ""               # 来源说明，原样显示在回执栏

    # ------------------------------------------------------------------ 便捷
    def label(self, k: str) -> str:
        return self.labels.get(k) or DEFAULT_LABELS.get(k, k)

    def reason_name(self, code: str) -> str:
        return (self.reasons.get(code) or {}).get("name", code)

    def validate(self) -> "Profile":
        """结构化校验。宁可在这里抛错，也不要让半份档案流到归因里——
        缺一条原因定义，界面上就会出现一个只有代码没有名字的空行。"""
        for k in REQUIRED_KEYS:
            v = getattr(self, k, None)
            if not v:
                raise ValueError(f"行业档案缺字段：{k}")
        if not self.reason_order:
            raise ValueError("reason_order 不能为空")
        missing = [c for c in self.reason_order if c not in self.reasons]
        if missing:
            raise ValueError(f"reasons 里缺这些原因的说明：{'、'.join(missing)}")
        for c in self.reason_order:
            r = self.reasons[c]
            if not r.get("name"):
                raise ValueError(f"原因 {c} 缺 name")
            r.setdefault("short", r["name"][:2])
            r.setdefault("desc", "")
        # 配色补齐（档案里不写也行）
        for i, c in enumerate(self.reason_order):
            self.reasons[c].setdefault("tone", TONE_POOL[i % len(TONE_POOL)])
        # 每个原因至少给一句整改，否则「该改哪里」会答空
        for c in self.reason_order:
            if c not in self.advice:
                self.advice[c] = {
                    "title": f"{self.reasons[c]['name']}：先看清具体场景再定动作",
                    "why": "这个行业档案里还没写这一类原因的整改动作，先按低置信处理。",
                    "actions": [{"act": "抽检 30 条原话，确认具体场景",
                                 "script": "用回执栏的证据抽样逐条看，再补这条建议。",
                                 "where": "回执栏 · 证据"}],
                    "cost": "人工 2 小时", "owner": "运营",
                }
        self.labels = {**DEFAULT_LABELS, **(self.labels or {})}
        self.short = self.short or self.name
        return self

    # -------------------------------------------------------------- 序列化
    def to_dict(self) -> dict:
        return {
            "key": self.key, "name": self.name, "short": self.short,
            "desc": self.desc, "source": self.source, "note": self.note,
            "reason_order": list(self.reason_order),
            "reasons": self.reasons,
            "labels": self.labels,
            "aliases": self.aliases, "categories": self.categories,
            "domain_kw": self.domain_kw, "samples": self.samples,
            "cost_defaults": self.cost_defaults, "ab_reason": self.ab_reason,
            "counts": {
                "reasons": len(self.reason_order),
                "keywords": sum(len(v) for v in self.lexicon.values()),
                "subtypes": sum(len(v) for v in self.subtypes.values()),
                "actions": sum(len(a.get("actions") or []) for a in self.advice.values()),
            },
        }

    def public(self) -> dict:
        """给前端的瘦版：不含词表与建议全文，只给显示要用的。"""
        return {
            "key": self.key, "name": self.name, "short": self.short,
            "desc": self.desc, "source": self.source, "note": self.note,
            "labels": self.labels,
            "reasons": [{"code": c, "name": self.reasons[c]["name"],
                         "short": self.reasons[c]["short"],
                         "tone": self.reasons[c]["tone"],
                         "desc": self.reasons[c].get("desc", "")}
                        for c in self.reason_order],
            "samples": self.samples,
            "ab_reason": self.ab_reason,
            "counts": self.to_dict()["counts"],
        }


_SAFE_CODE = re.compile(r"^[A-Z][A-Z0-9_]{1,15}$")


def from_dict(d: dict, base: Optional[Profile] = None) -> Profile:
    """把外部来源（模型返回的 JSON、缓存文件）还原成档案。

    base 给定时只做「增量补全」：外部只能往已有档案上加词、加建议，
    不能把服装的原因体系整个换掉——换掉就等于换了一门生意，
    那是换档案该干的事，而不是补全该干的事。
    """
    src = Profile(
        key=str(d.get("key") or (base.key if base else "")).strip(),
        name=str(d.get("name") or (base.name if base else "")).strip(),
        short=str(d.get("short") or "").strip(),
        desc=str(d.get("desc") or "").strip(),
        source=str(d.get("source") or "model"),
        note=str(d.get("note") or ""),
        labels=dict(d.get("labels") or {}),
        aliases=list(d.get("aliases") or []),
        categories=list(d.get("categories") or []),
        domain_kw=list(d.get("domain_kw") or []),
        samples=list(d.get("samples") or []),
        cost_defaults=dict(d.get("cost_defaults") or {}),
        ab_reason=d.get("ab_reason"),
    )

    if base is None:
        src.reason_order = [str(c).upper() for c in (d.get("reason_order") or [])]
        src.reasons = {str(c).upper(): dict(v) for c, v in (d.get("reasons") or {}).items()}
        src.lexicon = {str(c).upper(): {str(k): float(w) for k, w in (v or {}).items()}
                       for c, v in (d.get("lexicon") or {}).items()}
        src.coarse_prior = {str(k): {str(c).upper(): float(w) for c, w in (v or {}).items()}
                            for k, v in (d.get("coarse_prior") or {}).items()}
        src.advice = {str(c).upper(): dict(v) for c, v in (d.get("advice") or {}).items()}
        for c, rows in (d.get("subtypes") or {}).items():
            src.subtypes[str(c).upper()] = [(str(n), {str(k): float(w) for k, w in (t or {}).items()})
                                            for n, t in rows]
        src.fallback_subtype = {str(k).upper(): str(v)
                                for k, v in (d.get("fallback_subtype") or {}).items()}
        return src

    src.reason_order = list(base.reason_order)
    src.reasons = {c: dict(v) for c, v in base.reasons.items()}
    src.lexicon = {c: dict(v) for c, v in base.lexicon.items()}
    src.coarse_prior = {k: dict(v) for k, v in base.coarse_prior.items()}
    src.subtypes = {c: [(n, dict(t)) for n, t in rows] for c, rows in base.subtypes.items()}
    src.subtype_allow = {k: {c: set(v) for c, v in m.items()}
                         for k, m in base.subtype_allow.items()}
    src.fallback_subtype = dict(base.fallback_subtype)
    src.advice = {c: {**v, "actions": list(v.get("actions") or [])}
                  for c, v in base.advice.items()}

    # 补全只带「新增内容」，其余元数据必须从 base 继承。
    # 早期版本这里漏了：一次模型补全之后，档案的 short/desc/ab_reason/
    # cost_defaults 全被空值覆盖——最直接的后果是 ab_reason 变成 None，
    # A/B 实验面板凭空消失，而数据里明明有 W7A/W7B 两组。
    src.short = src.short or base.short
    src.desc = src.desc or base.desc
    src.samples = list(base.samples) or src.samples
    src.cost_defaults = dict(base.cost_defaults)
    src.ab_reason = src.ab_reason or base.ab_reason
    src.labels = {**base.labels, **(src.labels or {})}
    src.aliases = list(dict.fromkeys(list(base.aliases) + src.aliases))
    src.categories = list(dict.fromkeys(list(base.categories) + src.categories))
    src.domain_kw = list(dict.fromkeys(list(base.domain_kw) + src.domain_kw))

    # 增量：只加不换
    for c, words in (d.get("lexicon") or {}).items():
        c = str(c).upper()
        if c not in src.lexicon:
            continue                     # 不在本行业原因体系里的词，丢掉
        for w, weight in (words or {}).items():
            w = str(w).strip()
            if 1 <= len(w) <= 8 and src.lexicon[c].get(w, 0) < float(weight):
                src.lexicon[c][w] = float(weight)
    for c, extra in (d.get("advice") or {}).items():
        c = str(c).upper()
        if c not in src.advice:
            continue
        for a in (extra.get("actions") or [])[:4]:
            if isinstance(a, dict) and a.get("act"):
                src.advice[c]["actions"].append(a)
    for w in (d.get("aliases") or [])[:40]:
        if isinstance(w, str) and 1 <= len(w) <= 8:
            src.aliases.append(w)
    for q in (d.get("samples") or [])[:6]:
        if isinstance(q, str) and 4 <= len(q) <= 40:
            src.samples.append(q)
    return src
