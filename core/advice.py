"""
整改建议库。

每一条都拆成「动作 / 可直接念的话术 / 效果与依据 / 落地成本 / 责任人」，
因为商家真正能执行的最小单位是「今晚直播说什么」，不是「优化用户体验」。

效果标注分三级，界面上必须能一眼看出区别：
    measured  本店做过对照实验，给点估计 + 95% 区间
    external  本店没做过，但有外部公开案例或国标口径可核对，标「待本店验证」
    assumed   既没实测也没有可核对的外部参照，明确标「待验证」
这一条是刻意的保守设计：不给商家一个看起来精确、其实编出来的数字。
"""

from __future__ import annotations

from typing import Dict, List, Optional

# 建议库由行业档案提供（core/industry/builtin/*.py 的 ADVICE）。
# 这里只保留「怎么取、怎么排序、怎么标注效果」的逻辑——那部分与行业无关。
PROFILE_KEY: str = ""
ADVICE: Dict[str, dict] = {}


def use_profile(p) -> None:
    """换档案时整块换建议库。"""
    global PROFILE_KEY, ADVICE
    PROFILE_KEY = p.key
    ADVICE = p.advice


DEFAULT_EFFECT = {"value": None, "basis": "assumed", "note": "未做对照实验，效果待验证"}


def for_reason(code: str, ab: Optional[dict] = None, subtype_top: Optional[dict] = None) -> dict:
    base = dict(ADVICE.get(code) or ADVICE.get("OTHER") or next(iter(ADVICE.values())))
    base["code"] = code

    # 下面两个「实测」结论是服装店那份数据跑出来的，只能在服装档案下引用。
    # 换到餐饮还挂一个「换承运商降 34 个百分点」，等于把别人的实测当自己的，
    # 这类数字一旦被追问出处就站不住，所以按档案严格门控。
    if PROFILE_KEY == "apparel" and code == "SIZE" and ab and ab.get("a", {}).get("n", 0) >= 100:
        d = ab["delta_pt"]
        lo = round(ab["b"]["ci"][0] - ab["a"]["ci"][1], 1)
        hi = round(ab["b"]["ci"][1] - ab["a"]["ci"][0], 1)
        base["effect"] = {
            "value": d,
            "unit": "个百分点（该原因退货单 / 总订单）",
            "basis": "measured",
            "n": f"A 组 {ab['a']['n']} 单 / B 组 {ab['b']['n']} 单",
            "ci": [lo, hi],
            "note": f"第 7 周 A/B 实测：{ab['a']['rate']}% → {ab['b']['rate']}%，"
                    f"下降 {abs(d)} 个百分点，95% 区间 {lo} ~ {hi}",
        }
    elif PROFILE_KEY == "apparel" and code == "LOGISTICS":
        base["effect"] = {
            "value": -34.1, "unit": "个百分点（该原因占退货总数比例）",
            "basis": "measured", "n": "本店第 1-2 周 vs 第 3-4 周",
            "ci": None,
            "note": "换承运商 + 珍珠棉加固后，物流破损占比 37.8% → 3.7%（历史观测，非随机对照）",
        }
    else:
        # 有外部可核对参照的建议（如色差）保留自己的 effect，不被默认值盖掉；
        # 其余仍走「待验证」。
        own = (ADVICE.get(code) or {}).get("effect") or {}
        base["effect"] = dict(own) if own.get("basis") == "external" else dict(DEFAULT_EFFECT)

    if subtype_top:
        base["subtype_focus"] = subtype_top
    return base


def rank_by_impact(attr_rows: List[dict], limit: int = 4) -> List[dict]:
    """按「占比 × 单笔损耗」排优先级——省钱最多的先做，而不是占比最大的先做。"""
    for r in attr_rows:
        r["impact"] = round(r["share"] / 100 * r["loss"], 1)
    out = sorted(attr_rows, key=lambda r: r["impact"], reverse=True)[:limit]
    total = sum(r["impact"] for r in attr_rows) or 1
    for r in out:
        r["impact_share"] = round(r["impact"] / total * 100, 1)
    return out


# 与 classifier 一样：模块加载时先挂默认档案，单独用 advice 的脚本/测试无需初始化
from core.industry import active as _active_industry  # noqa: E402

use_profile(_active_industry())
