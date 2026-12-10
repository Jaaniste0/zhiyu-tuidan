"""
指标与财务模型。

一条原则贯穿全文件：**所有给商家看的数字都必须由公式算出来，且公式要在界面上摊开**。
没有「约」「大概」这种兜底词，也没有为了让结论好看而反推的参数。

退货损耗的口径（单笔）
    单笔损耗 = 退回运费 + 包装耗材 + 二次销售折价 + 客服处理工时
    * 退回运费：按品类重量档实测均值
    * 包装耗材：一次性，退货后不能复用
    * 二次销售折价：拆封退回按清仓/二手处理，服饰折价率高于家纺
    * 客服处理：退货沟通+审核的人工折算
    不含「毛利损失」——退货本身未成交，不构成本已实现的毛利；
    也不含「流量成本沉没」，那部分难以归因到单笔退货，放进来会让结论失真。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from core import classifier, industry

COST_FIELDS = [
    ("ship_cost", "cost_ship", "#5b7f95"),
    ("pack_cost", "cost_pack", "#c69a5b"),
    ("depr_cost", "cost_depr", "#9b6b8f"),
    ("cs_cost", "cost_cs", "#6f8f6a"),
]


def _L(key: str) -> str:
    """取当前行业的界面用词（退货率 / 差评率，退回运费 / 配送费…）。

    每次调用都读当前档案而不是在导入时算死：换行业是运行期动作，
    把名词固化成常量，切过去之后财务口径的说明还是服装那套。
    """
    return industry.active().label(key)


def cost_fields() -> List[tuple]:
    """(字段, 中文名, 颜色)。中文名随行业变，所以是函数而不是常量。"""
    return [(f, _L(k), c) for f, k, c in COST_FIELDS]


def finance_doc() -> dict:
    p, rate, loss = _L("problem"), _L("problem_rate"), _L("loss")
    return {
        "formula": [
            f"单笔{loss} = {_L('cost_ship')} + {_L('cost_pack')} + {_L('cost_depr')} + {_L('cost_cs')}",
            f"月损耗 = 月订单数 × {rate} × 单笔{loss}",
            f"{rate}下降 X 个点 → 月减少{p}单数 = 月订单数 × X / 100",
            f"月节省 = 月减少{p}单数 × 单笔{loss}（按成本项分别计算）",
            "月净收益 = 月节省 − 月投入分摊",
            "回本周期(月) = 一次性投入 ÷ (月节省 − 月运营投入)",
        ],
        "excluded": ["毛利损失（未成交不构成本已实现毛利）", "流量成本沉没（无法归因到单笔）",
                     "品牌口碑折损（定性，不入账）"],
    }


#: 兼容旧调用点（tools/tests 里有直接引用它的）。内容与 apparel 一致，
#: 真正要展示时用 finance_doc()，它会跟着当前行业走。
FINANCE_DOC = {
    "formula": [
        "单笔退货损耗 = 退回运费 + 包装耗材 + 二次销售折价 + 客服处理",
        "月损耗 = 月订单数 × 退货率 × 单笔退货损耗",
        "退货率下降 X 个点 → 月减少退货单数 = 月订单数 × X / 100",
        "月节省 = 月减少退货单数 × 单笔退货损耗（按成本项分别计算）",
        "月净收益 = 月节省 − 月投入分摊",
        "回本周期(月) = 一次性投入 ÷ (月节省 − 月运营投入)",
    ],
    "excluded": ["毛利损失（未成交不构成本已实现毛利）", "流量成本沉没（无法归因到单笔）",
                 "品牌口碑折损（定性，不入账）"],
}

# 默认投入假设：新话术拍摄 + 主播培训 + 详情页尺码表重做
DEFAULT_INVEST = {
    "onetime": 3800.0,      # 一次性：拍摄 3 条尺码说明短视频 + 模特复测
    "monthly": 800.0,       # 月度：主播话术复盘会 + 详情页维护
}


def _return_df(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["is_return"]]


def cost_profile(ret: pd.DataFrame) -> Dict[str, float]:
    """单笔退货损耗的成本结构（对给定退货子集求均值）。"""
    if ret.empty:
        return {"ship_cost": 0.0, "pack_cost": 0.0, "depr_cost": 0.0, "cs_cost": 0.0, "total": 0.0}
    out = {f: round(float(ret[f].mean()), 2) for f, _, _ in COST_FIELDS}
    out["total"] = round(sum(out.values()), 2)
    return out


def kpi(df: pd.DataFrame, period: Optional[str] = None, compare_to: Optional[str] = None) -> dict:
    scope = df if not period else df[df["period"] == period]
    ret = _return_df(scope)
    orders = int(len(scope))
    returns = int(len(ret))
    rate = round(returns / orders * 100, 2) if orders else 0.0
    loss = round(float(ret["单均损耗"].sum()), 2)
    aov = round(float(scope["amount"].mean()), 2) if orders else 0.0

    out = {
        "period": period or "全量",
        "orders": orders,
        "returns": returns,
        "return_rate": rate,
        "loss": loss,
        "loss_per_return": round(loss / returns, 2) if returns else 0.0,
        "aov": aov,
        "cost_profile": cost_profile(ret),
        "products": int(scope["sku_id"].nunique()),
    }

    if compare_to:
        base = df[df["period"] == compare_to]
        b_ret = _return_df(base)
        b_rate = round(len(b_ret) / len(base) * 100, 2) if len(base) else 0.0
        out["compare"] = {
            "period": compare_to,
            "return_rate": b_rate,
            "delta_pt": round(rate - b_rate, 2),
            "orders": int(len(base)),
            "returns": int(len(b_ret)),
        }
    return out


def attribution(df: pd.DataFrame, period: Optional[str] = None, by: str = "归因") -> List[dict]:
    scope = df if not period else df[df["period"] == period]
    ret = _return_df(scope)
    if ret.empty:
        return []
    total = len(ret)
    rows = []
    for label, g in ret.groupby(by):
        if not label:
            continue
        code = label
        rows.append({
            "code": code,
            "name": classifier.REASON_DEFS.get(code, {}).get("name", label),
            "short": classifier.REASON_DEFS.get(code, {}).get("short", label),
            "count": int(len(g)),
            "share": round(len(g) / total * 100, 2),
            "loss": round(float(g["单均损耗"].sum()), 2),
            "avg_conf": round(float(g["置信度"].mean()), 3),
        })
    rows.sort(key=lambda r: r["count"], reverse=True)
    return rows


def subtype_split(df: pd.DataFrame, period: Optional[str] = None, label: Optional[str] = None) -> List[dict]:
    scope = df if not period else df[df["period"] == period]
    ret = _return_df(scope)
    if label:
        ret = ret[ret["归因"] == label]
    if ret.empty:
        return []
    total = len(ret)
    out = []
    for (lab, sub), g in ret.groupby(["归因", "归因子类"]):
        if not lab:
            continue
        out.append({
            "label": lab,
            "name": classifier.REASON_DEFS.get(lab, {}).get("name", lab),
            "subtype": sub,
            "count": int(len(g)),
            "share_in_label": round(len(g) / max(1, (ret["归因"] == lab).sum()) * 100, 2),
            "share_total": round(len(g) / total * 100, 2),
        })
    out.sort(key=lambda r: r["count"], reverse=True)
    return out


def compare_periods(df: pd.DataFrame, a: str, b: str) -> dict:
    """a 为较早周期，b 为较晚周期。返回逐原因份额变化与主因迁移判定。"""
    sa = attribution(df, a)
    sb = attribution(df, b)
    ma = {r["code"]: r for r in sa}
    mb = {r["code"]: r for r in sb}
    codes = [c for c in classifier.REASON_ORDER if c in ma or c in mb]
    rows = []
    for c in codes:
        pa = ma.get(c, {}).get("share", 0.0)
        pb = mb.get(c, {}).get("share", 0.0)
        rows.append({
            "code": c,
            "name": classifier.REASON_DEFS[c]["name"],
            "a_share": pa,
            "b_share": pb,
            "delta_pt": round(pb - pa, 2),
        })
    top_a = max(sa, key=lambda r: r["count"])["code"] if sa else None
    top_b = max(sb, key=lambda r: r["count"])["code"] if sb else None
    biggest_drop = min(rows, key=lambda r: r["delta_pt"]) if rows else None
    biggest_rise = max(rows, key=lambda r: r["delta_pt"]) if rows else None
    return {
        "from": a, "to": b,
        "rows": rows,
        "top_from": {"code": top_a, "name": classifier.REASON_DEFS.get(top_a, {}).get("name", "")},
        "top_to": {"code": top_b, "name": classifier.REASON_DEFS.get(top_b, {}).get("name", "")},
        "shifted": bool(top_a and top_b and top_a != top_b),
        "biggest_rise": biggest_rise,
        "biggest_drop": biggest_drop,
        "kpi_from": kpi(df, a),
        "kpi_to": kpi(df, b),
    }


def ab_result(df: pd.DataFrame) -> Optional[dict]:
    """对照实验实测：两组的「实验原因」问题率与置信区间（Wilson）。

    「实验针对哪个原因」由行业档案的 ab_reason 决定——服装是尺码，茶饮是
    出餐慢，也可能是 None（这个行业没做实验）。写死尺码的话，切到奶茶店
    以后这一整块会算出一个恒为 0 的数字，看起来像「实验失败」，实际是张冠李戴。
    """
    a = df[(df["period"] == "W7A")]
    b = df[(df["period"] == "W7B")]
    if a.empty or b.empty:
        return None

    prof = industry.active()
    code = prof.ab_reason
    if not code or code not in prof.reason_order:
        return None

    def rate_of(g: pd.DataFrame):
        n = len(g)
        k = int(((g["is_return"]) & (g["归因"] == code)).sum())
        p = k / n if n else 0.0
        lo, hi = _wilson(k, n)
        return {"n": n, "k": k, "rate": round(p * 100, 2),
                "ci": [round(lo * 100, 2), round(hi * 100, 2)]}

    ra, rb = rate_of(a), rate_of(b)
    return {
        "a": ra, "b": rb,
        "delta_pt": round(rb["rate"] - ra["rate"], 2),
        "reason_code": code,
        "reason_name": prof.reason_name(code),
        "label": f"A/B 试运行（W7A vs W7B）· {prof.reason_name(code)}",
        "hypothesis": f"针对「{prof.reason_name(code)}」的整改动作上线后，"
                      f"该类{prof.label('problem_rate')}应低于原方案",
    }


def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def finance_model(df: pd.DataFrame, period: str, delta_pt: float,
                  monthly_orders: Optional[float] = None, aov: Optional[float] = None,
                  onetime: float = DEFAULT_INVEST["onetime"],
                  monthly: float = DEFAULT_INVEST["monthly"]) -> dict:
    """
    退货率下降 delta_pt 个点带来的月度成本节省与净收益。
    所有输入都能在界面上改，改完立刻重算——这是「财务闭环」要的东西。
    """
    base = kpi(df, period)
    rate0 = base["return_rate"]
    prof = base["cost_profile"]
    M = float(monthly_orders or base["orders"] * 2)   # 两周数据折算月度
    aov = float(aov or base["aov"])

    target = max(0.0, rate0 - float(delta_pt))
    saved_orders = M * float(delta_pt) / 100.0

    comp = {}
    for f, name, _ in cost_fields():
        comp[f] = round(saved_orders * prof[f], 2)
    monthly_saving = round(sum(comp.values()), 2)

    monthly_net = round(monthly_saving - monthly, 2)
    month1_net = round(monthly_saving - monthly - onetime, 2)
    roi = round(monthly_net / monthly * 100, 1) if monthly else None
    payback = round(onetime / (monthly_saving - monthly), 1) if monthly_saving > monthly else None

    # 净利率视角：节省直接落到净利（成本项已在销售费用里扣过），故按 GMV 折算净利率提升
    gmv = M * aov
    net_margin_gain = round(monthly_saving / gmv * 100, 2) if gmv else 0.0

    return {
        "period": period,
        "baseline_rate": rate0,
        "target_rate": round(target, 2),
        "delta_pt": round(float(delta_pt), 2),
        "monthly_orders": round(M, 0),
        "aov": round(aov, 2),
        "gmv": round(gmv, 2),
        "unit_cost": prof,
        "saved_returns": round(saved_orders, 1),
        "saving_detail": comp,
        "monthly_saving": monthly_saving,
        "invest_onetime": round(onetime, 2),
        "invest_monthly": round(monthly, 2),
        "monthly_net": monthly_net,
        "first_month_net": month1_net,
        "roi": roi,
        "payback_months": payback,
        "net_margin_gain_pt": net_margin_gain,
        "formula": finance_doc()["formula"],
        "excluded": finance_doc()["excluded"],
    }


def sensitivity(df: pd.DataFrame, period: str, points=(1, 2, 3, 4, 5, 6, 8),
                monthly_orders: Optional[float] = None, aov: Optional[float] = None) -> List[dict]:
    out = []
    for p in points:
        m = finance_model(df, period, p, monthly_orders=monthly_orders, aov=aov)
        out.append({
            "delta_pt": m["delta_pt"],
            "target_rate": m["target_rate"],
            "saved_returns": m["saved_returns"],
            "monthly_saving": m["monthly_saving"],
            "monthly_net": m["monthly_net"],
            "payback": m["payback_months"],
            "roi": m["roi"],
            "detail": m["saving_detail"],
        })
    return out


def business_verdict(fin: dict, ab: Optional[dict]) -> dict:
    """把财务结果翻成一句能进报告书的判断，判定规则写死在代码里。"""
    saving = fin["monthly_saving"]
    payback = fin["payback_months"]
    if saving <= 0:
        return {"level": "不具备", "score": 0,
                "text": "当期节省为 0，投入无法回收，不建议推。", "checks": []}
    checks = [
        {"item": "月节省 ≥ 单月运营投入的 2 倍", "pass": saving >= fin["invest_monthly"] * 2,
         "detail": f"{saving:,.0f} 元 vs {fin['invest_monthly'] * 2:,.0f} 元"},
        {"item": "回本周期 ≤ 3 个月", "pass": bool(payback and payback <= 3),
         "detail": f"{payback} 个月" if payback else "无法回本"},
        {"item": "净利率提升 ≥ 0.3 个百分点", "pass": fin["net_margin_gain_pt"] >= 0.3,
         "detail": f"{fin['net_margin_gain_pt']} pt"},
        {"item": "有 A/B 实测支持（非纯推测）", "pass": bool(ab and ab["delta_pt"] < 0),
         "detail": f"A/B 实测 {ab['delta_pt']} pt" if ab else "无实测"},
    ]
    passed = sum(1 for c in checks if c["pass"])
    level = "强" if passed >= 4 else ("成立" if passed >= 3 else "偏弱")
    text = {
        "强": f"四项校验全部或接近全部通过，{_L('problem_rate')}下降带来的成本节省足以覆盖改造投入，"
              "属于可以直接进预算的商业价值。",
        "成立": f"四项校验通过 {passed} 项，投入可回收且净利率有提升，建议先小批量跑两周再放量。",
        "偏弱": f"四项校验仅通过 {passed} 项，节省规模偏小或回本偏慢，建议先做话术改造这类零成本动作。",
    }[level] if passed < 4 else (f"四项校验全部通过，{_L('problem_rate')}下降带来的成本节省"
                                 f"远超改造投入，商业价值明确。")
    if passed >= 4:
        level = "强"
    return {"level": level, "score": passed, "text": text, "checks": checks}
