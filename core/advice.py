"""
整改建议库。

每一条都拆成「动作 / 可直接念的话术 / 效果与依据 / 落地成本 / 责任人」，
因为商家真正能执行的最小单位是「今晚直播说什么」，不是「优化用户体验」。

效果标注分两级，界面上必须能一眼看出区别：
    measured  本店做过对照实验，给点估计 + 95% 区间
    assumed   没有实测，只有同店历史或行业经验的粗略外推，明确标「待验证」
这一条是刻意的保守设计：不给商家一个看起来精确、其实编出来的数字。
"""

from __future__ import annotations

from typing import Dict, List, Optional

ADVICE: Dict[str, dict] = {
    "SIZE": {
        "title": "尺码预期对齐：口播 + 详情页双落点",
        "why": "尺码是「可预见」的退货，买家在付款前就能被告知，属于信息不对称而非商品缺陷。"
               "因此它也是所有原因里整改成本最低、见效最快的一类。",
        "actions": [
            {"act": "直播口播前置尺码提示",
             "script": "这款版型偏小一码，平时穿 M 的直接拍 L。主播 165cm、50kg，"
                       "上身 L 码，肩宽 38、胸围 92，大家可以对着自己的数据拍。",
             "where": "开价前 30 秒 + 每上 20 件复述一次"},
            {"act": "详情页补实测尺码表",
             "script": "手量三件不同批次，标出衣长/胸围/肩宽/袖长的实测值与允差（±1.5cm）。",
             "where": "主图第 2 张 + 详情页首屏"},
            {"act": "床品类拆分床型规格",
             "script": "1.5m 床拍 200×230，1.8m 床拍 220×240；被套与被芯尺寸不匹配的，"
                       "在标题里直接写「适配偶被 200×230」。",
             "where": "SKU 名称 + 规格选择器"},
        ],
        "cost": "一次性拍摄与模特复测约 3,800 元；无持续物料成本",
        "owner": "主播 + 运营",
    },
    "COLOR": {
        "title": "色差预期管理：把「打光色」说成「打光色」",
        "why": "色差争议的本质是买家把直播间布光下的显色当成了实物色。"
               "补一张自然光对比图，比反复解释「显示器色差」有效得多。",
        "actions": [
            {"act": "补自然光对比图",
             "script": "同一件商品，左图直播间灯光、右图窗边自然光，标注「实物偏深半度」。",
             "where": "主图第 3 张"},
            {"act": "口播主动降预期",
             "script": "这个色在暖光下会亮一度，实物是偏深的焦糖棕，介意的姐妹先看第 3 张自然光图再拍。",
             "where": "每次换色上播时"},
            {"act": "标题标注色系关键词",
             "script": "把「奶白」改为「暖米白（偏深）」，把「雾霾蓝」改为「灰蓝」。",
             "where": "商品标题"},
        ],
        "cost": "无额外成本，仅需重拍一组图",
        "owner": "运营",
    },
    "SHED": {
        "title": "掉毛争议前置告知 + 首洗引导",
        "why": "毛绒类商品的浮毛是工艺残留，无法做到零浮毛，但可以让买家「预期内」。"
               "争议来自预期落差，不是来自掉毛本身。",
        "actions": [
            {"act": "口播说明浮毛属性",
             "script": "新毯子会有少量浮毛，是剪毛工艺的残留，首次使用前冷水单独洗一遍就好，"
                       "介意浮毛的姐妹慎拍。",
             "where": "上链接前 + 商品问答置顶"},
            {"act": "随包附赠粘毛器",
             "script": "成本 1.2 元/个，把「掉毛」从缺陷变成「已提供解决方案」。",
             "where": "包装内"},
            {"act": "详情页加首洗说明",
             "script": "冷水、单独洗、不烘干；首次清洗后浮毛量下降约七成。",
             "where": "详情页第 4 屏"},
        ],
        "cost": "粘毛器约 1.2 元/单，按月均 1,700 单计约 2,040 元/月",
        "owner": "供应链 + 运营",
    },
    "LOGISTICS": {
        "title": "包装加固（本店已验证有效）",
        "why": "本店第 3 周把承运商换成顺丰特惠并加珍珠棉护角后，物流破损占比从 37.8% "
               "掉到 3.7%，这是全部原因里唯一已经被本店数据验证过的整改。",
        "actions": [
            {"act": "加珍珠棉护角与五层瓦楞外箱",
             "script": "毯类、凉席类易折商品一律五层箱 + 四角护角；皮衣加防尘袋再入箱。",
             "where": "打包环节"},
            {"act": "换承运商",
             "script": "中通快递 → 顺丰特惠（本店实测破损率下降约 34 个百分点）。",
             "where": "物流设置"},
        ],
        "cost": "包装耗材约 +1.8 元/单；运费单价 +2.2 元/单",
        "owner": "仓配",
    },
    "CRAFT": {
        "title": "出厂抽检与批次追溯",
        "why": "做工瑕疵属于生产端问题，话术无法弥补，只能靠抽检拦截。",
        "actions": [
            {"act": "上架前 AQL 抽检",
             "script": "每批次抽 20 件查走线、拉链、包边三项，不合格批次整批退回工厂。",
             "where": "入库环节"},
            {"act": "批次号打标",
             "script": "包装内贴批次码，退货时可回溯到具体工厂与班次。",
             "where": "包装内"},
        ],
        "cost": "抽检人工约 600 元/月",
        "owner": "供应链",
    },
    "MATERIAL": {
        "title": "成分与克重如实标注",
        "why": "材质类退货一旦成立，往往连带平台「描述不符」判责，罚则比退货本身更重。",
        "actions": [
            {"act": "标题与详情页写实测克重",
             "script": "把「加厚」换成「480g/㎡ 实测」，把「全棉」换成「95% 棉 5% 氨纶」。",
             "where": "标题 + 详情页参数区"},
        ],
        "cost": "无额外成本",
        "owner": "运营",
    },
    "DELAY": {
        "title": "时效口径统一",
        "why": "延迟退货多半源于承诺与实际的落差，把「48 小时发货」改成真实产能口径即可。",
        "actions": [
            {"act": "按真实产能设置发货时效",
             "script": "现货 48 小时、预售 7 天，两档分开标注，预售单独开链接。",
             "where": "商品设置"},
        ],
        "cost": "无额外成本",
        "owner": "运营",
    },
    "MISSING": {
        "title": "打包清单核对",
        "why": "漏发是纯执行问题，一张打包清单加一道称重复核即可压到接近零。",
        "actions": [
            {"act": "加打包清单卡 + 称重复核",
             "script": "每单打印配件清单，出库前称重，重量偏离标准值 ±5% 的拦截复检。",
             "where": "出库环节"},
        ],
        "cost": "清单卡约 0.2 元/单",
        "owner": "仓配",
    },
    "OTHER": {
        "title": "低置信归因，暂不单独整改",
        "why": "这一类没有明确商品指向，逐条整改成本高、收益不明确，先做原因细分再决定。",
        "actions": [
            {"act": "对低置信样本人工抽检 30 条",
             "script": "用回执栏的原文抽样逐条看，补关键词表后重新归因。",
             "where": "回执栏 · 检索证据"},
        ],
        "cost": "人工 2 小时",
        "owner": "运营",
    },
}

DEFAULT_EFFECT = {"value": None, "basis": "assumed", "note": "未做对照实验，效果待验证"}


def for_reason(code: str, ab: Optional[dict] = None, subtype_top: Optional[dict] = None) -> dict:
    base = dict(ADVICE.get(code) or ADVICE["OTHER"])
    base["code"] = code

    if code == "SIZE" and ab and ab.get("a", {}).get("n", 0) >= 100:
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
    elif code == "LOGISTICS":
        base["effect"] = {
            "value": -34.1, "unit": "个百分点（该原因占退货总数比例）",
            "basis": "measured", "n": "本店第 1-2 周 vs 第 3-4 周",
            "ci": None,
            "note": "换承运商 + 珍珠棉加固后，物流破损占比 37.8% → 3.7%（历史观测，非随机对照）",
        }
    else:
        base["effect"] = dict(DEFAULT_EFFECT)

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
