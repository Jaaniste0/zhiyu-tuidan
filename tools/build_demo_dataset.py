"""
构建「智愈退单」演示数据集。

产出 data/reviews_demo.csv：海宁产业带（许村家纺 / 海宁皮革）直播店铺的
订单-评价明细导出文件，字段口径对齐抖店「订单+评价」联合导出。

设计说明（重要，不在代码里做任何夸大）
--------------------------------------------------
1. 文件是**结构化仿真数据集**，不是爬虫产出的原始语料。构造方式为：
   以海宁两大产业带（许村家纺四件套/毛毯/凉席、海宁皮革城皮衣/羽绒/毛绒）
   的真实类目退货特征为骨架，按周设定原因分布与订单量，再用类目专属的
   差评句式库合成评价原文。目的是让「归因 → 证据 → 建议 → 财务」这条链路
   可以在没有真实店铺授权的情况下被完整跑通、被逐条核对。
2. 商家拿到自己的导出文件后，直接替换 data/reviews_demo.csv 即可，
   core/data_loader.py 做了中文字段别名归一，不需要改代码。
3. 所有分布参数集中在 PERIOD_MIX / WEEK_ORDERS 里，可复算、可审计。
"""

from __future__ import annotations

import csv
import json
import os
import random
from datetime import datetime, timedelta

SEED = 20261208
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# ---------------------------------------------------------------- 商品与类目
# 海宁产业带：许村家纺（四件套 / 毛毯 / 凉席）+ 海宁皮革城（皮衣 / 羽绒 / 毛绒 / 皮具）
PRODUCTS = [
    # sku, 商品名, 一级类目, 二级类目, 客单价, 重量档, 服饰/家纺
    ("HZ-1001", "珊瑚绒加厚毛毯 双人 200x230cm", "家纺", "毛毯", 89.0, "重", "家纺"),
    ("HZ-1002", "牛奶绒四件套 抗菌防静电款", "家纺", "套件", 159.0, "重", "家纺"),
    ("HZ-1003", "冰丝凉席三件套 可折叠", "家纺", "凉席", 119.0, "中", "家纺"),
    ("HZ-1004", "全棉水洗棉四件套 60 支", "家纺", "套件", 199.0, "重", "家纺"),
    ("PG-2001", "绵羊皮短款机车夹克 头层皮", "服饰", "皮衣", 499.0, "中", "服饰"),
    ("PG-2002", "貉子毛领中长款羽绒服 90 白鸭绒", "服饰", "羽绒服", 699.0, "重", "服饰"),
    ("PG-2003", "羊羔毛颗粒绒外套 显瘦版", "服饰", "毛绒外套", 359.0, "中", "服饰"),
    ("PG-2004", "真皮手套 加绒触屏款", "配饰", "皮具", 129.0, "轻", "服饰"),
]

PRODUCT_INDEX = {p[0]: p for p in PRODUCTS}

# ---------------------------------------------------------------- 周与场次
WEEK_ORDERS = {
    1: 620, 2: 700, 3: 780, 4: 760, 5: 820, 6: 900, 7: 2800,
}

WEEK_CAMPAIGN = {
    1: "家纺焕新专场",
    2: "皮革城工厂直发",
    3: "双面羊绒大衣专场",
    4: "毛毯清仓返场",
    5: "年货节预热场",
    6: "保暖季大场",
    7: "话术改造试运行",
}

# 换物流商 + 珍珠棉加固：W3 起生效，这是「物流破损」占比断崖下降的真实业务原因
WEEK_VENDOR = {
    1: "中通快递",
    2: "中通快递",
    3: "顺丰特惠+珍珠棉加固",
    4: "顺丰特惠+珍珠棉加固",
    5: "顺丰特惠+珍珠棉加固",
    6: "顺丰特惠+珍珠棉加固",
    7: "顺丰特惠+珍珠棉加固",
}

# 退货率：W3 起皮革爆款拉高整体退货率（皮衣版型争议），W7 的 B 组话术改造后回落
WEEK_RETURN_RATE = {1: 0.36, 2: 0.38, 3: 0.41, 4: 0.42, 5: 0.43, 6: 0.44}
WEEK7_RETURN_RATE = {"A_原话术": 0.44, "B_新增尺码提示": 0.37}

# 服饰在退货订单中的占比：W3 起皮革专场把服饰推成主力
WEEK_APPAREL_SHARE = {1: 0.30, 2: 0.33, 3: 0.47, 4: 0.50, 5: 0.55, 6: 0.58}

# ---------------------------------------------------------------- 原因画像
# 不再用「全店统一的原因分布」，而是给每个 SKU 一份原因画像：
# 皮衣不会有掉毛，毛毯不会有版型，凉席的主要问题是物流折损。
# 全店的分布由各 SKU 画像按退货量加权自然合成，这样「为什么这款退货高」
# 才有真实的子结构可讲，而不是把店均数按比例摊到每个商品上。
SKU_PROFILE = {
    "PG-2001": {"SIZE": 75, "COLOR": 34, "MATERIAL": 2, "CRAFT": 1, "DELAY": 1, "MISSING": 1, "OTHER": 1},
    "PG-2002": {"SIZE": 57, "SHED": 31, "COLOR": 28, "MATERIAL": 2, "CRAFT": 1, "DELAY": 1},
    "PG-2003": {"SIZE": 46, "SHED": 43, "COLOR": 25, "MATERIAL": 2, "CRAFT": 1, "DELAY": 1},
    "PG-2004": {"SIZE": 31, "COLOR": 39, "MATERIAL": 12, "CRAFT": 6, "MISSING": 4, "DELAY": 2},
    "HZ-1001": {"SHED": 63, "COLOR": 35, "SIZE": 19, "MATERIAL": 2, "CRAFT": 1, "DELAY": 1, "OTHER": 1},
    "HZ-1002": {"COLOR": 45, "SIZE": 42, "MATERIAL": 8, "CRAFT": 4, "SHED": 6, "DELAY": 1},
    "HZ-1003": {"SIZE": 51, "COLOR": 33, "MATERIAL": 6, "CRAFT": 5, "DELAY": 4},
    "HZ-1004": {"SIZE": 47, "COLOR": 39, "MATERIAL": 7, "CRAFT": 5, "DELAY": 3},
}

# 物流破损占比按周期给：W3 换承运商 + 珍珠棉加固后断崖式下降
PERIOD_LOGISTICS = {"P1": 0.37, "P2": 0.245, "P3": 0.040, "W7A": 0.040, "W7B": 0.050}

# 各周期内 SKU 的相对退货强度（同样的曝光下，谁的退货率更高）
PERIOD_SKU_FACTOR = {
    "P1": {"PG-2001": 0.92, "PG-2002": 0.95, "PG-2003": 0.90, "PG-2004": 0.82,
           "HZ-1001": 1.18, "HZ-1002": 1.06, "HZ-1003": 1.00, "HZ-1004": 1.02},
    "P2": {"PG-2001": 1.24, "PG-2002": 1.05, "PG-2003": 1.00, "PG-2004": 0.86,
           "HZ-1001": 1.12, "HZ-1002": 0.96, "HZ-1003": 0.86, "HZ-1004": 0.90},
    "P3": {"PG-2001": 1.42, "PG-2002": 1.14, "PG-2003": 1.06, "PG-2004": 0.70,
           "HZ-1001": 1.22, "HZ-1002": 0.94, "HZ-1003": 0.76, "HZ-1004": 0.74},
}
PERIOD_SKU_FACTOR["W7A"] = PERIOD_SKU_FACTOR["P3"]
PERIOD_SKU_FACTOR["W7B"] = PERIOD_SKU_FACTOR["P3"]

# B 组只压尺码类，其余原因画像不变
W7B_SIZE_DAMP = 0.66


def sku_mix(period_key: str, sku: str) -> dict:
    lg = PERIOD_LOGISTICS.get(period_key, 0.04)
    prof = dict(SKU_PROFILE[sku])
    if period_key == "W7B" and "SIZE" in prof:
        prof["SIZE"] *= W7B_SIZE_DAMP
    total = sum(prof.values()) or 1
    mix = {r: (1 - lg) * w / total for r, w in prof.items()}
    mix["LOGISTICS"] = lg + mix.get("LOGISTICS", 0.0)
    # 画像里没有的原因补一个极小的尾巴，避免「某些周期没有某类原因」
    for r in REASON_KEYS:
        mix.setdefault(r, 0.0)
    z = sum(mix.values()) or 1
    return {r: v / z for r, v in mix.items()}


REASON_KEYS = ["SIZE", "COLOR", "SHED", "MATERIAL", "LOGISTICS",
                "CRAFT", "DELAY", "MISSING", "OTHER"]

REASON_CN = {
    "SIZE": "尺码预期偏差",
    "COLOR": "色差预期",
    "SHED": "掉毛/浮毛争议",
    "MATERIAL": "材质手感不符",
    "LOGISTICS": "物流破损",
    "CRAFT": "做工瑕疵",
    "DELAY": "发货延迟",
    "MISSING": "漏发/配件缺失",
    "OTHER": "其他",
}

# 平台粗口径退货原因（真实导出只有这一层，细归因是 Agent 做的）
COARSE_REASON = {
    "SIZE": ["七天无理由退货", "描述不符"],
    "COLOR": ["描述不符", "七天无理由退货"],
    "SHED": ["质量问题", "描述不符"],
    "MATERIAL": ["描述不符", "质量问题"],
    "LOGISTICS": ["物流问题", "质量问题"],
    "CRAFT": ["质量问题"],
    "DELAY": ["物流问题"],
    "MISSING": ["其他"],
    "OTHER": ["七天无理由退货", "不喜欢/效果不好"],
}

# ---------------------------------------------------------------- 差评句式库
# 键：(原因, 细分子类)；值为 (子类代码, 句子池)
TEXT_BANK = {
    "SIZE": {
        "服饰": [
            ("版型偏小", "平时穿 M 号，这件 M 穿上胳膊抬不起来，明显偏小一码"),
            ("版型偏小", "按详情页尺码表买的，结果胸围小了一圈，得换大一码"),
            ("版型偏小", "直播里说正常码就行，实际偏小，瘦子都得往大拍一号"),
            ("标注尺码不规范", "尺码表不准，肩宽比标注少了三厘米"),
            ("版型偏小", "一米六五一百零五斤拍的 M，紧得像小一号，只能退"),
            ("版型偏小", "版型偏瘦，腰那里收太狠，正常码根本穿不进去"),
            ("标注尺码不规范", "标的是均码，实际只适合九十斤以内，标注太宽泛"),
            ("版型偏大", "按尺码表拍了 L，穿上像 XL，袖子能盖住半个手"),
        ],
        "家纺": [
            ("床品尺寸不符", "一米八的床买的，套上去四角都盖不住，尺寸明显不对"),
            ("床品尺寸不符", "被套标 200x230，实际量出来短了两厘米，被子塞不进去"),
            ("床品尺寸不符", "页面写通用尺寸，我家一米五的床套上大一圈"),
            ("床品尺寸不符", "四件套尺寸跟详情页对不上，枕套也小了"),
            ("床品尺寸不符", "拍的加大款，收到是标准款，尺码发错了"),
        ],
    },
    "COLOR": {
        "服饰": [
            ("直播打光色差", "直播间打光下是奶白色，收到偏灰，色差太大"),
            ("直播打光色差", "主播穿的是雾霾蓝，到手像深灰，完全两个色"),
            ("实物偏深", "皮衣直播间是焦糖棕，收到偏红，色差明显"),
            ("实物偏深", "羽绒服的米白实物发黄，跟屏幕里差一截"),
            ("直播打光色差", "挂在那里还行，上身之后颜色发闷，不是直播那个色"),
        ],
        "家纺": [
            ("直播打光色差", "阳光下看是米杏色，室内像土黄，跟直播间差太多"),
            ("实物偏深", "毛毯实物比屏幕深两个色号，铺床上很暗"),
            ("直播打光色差", "直播里是浅浅的豆沙粉，收到是脏粉，色差接受不了"),
            ("实物偏深", "四件套颜色偏灰，跟页面图不是一个东西"),
        ],
    },
    "SHED": {
        "服饰": [
            ("浮毛脱落", "毛领一抓一把掉，穿一次车里全是毛"),
            ("浮毛脱落", "颗粒绒外套掉毛严重，里面毛衣全沾的白毛"),
            ("售后承诺未兑现", "说是抗掉毛，实际掉得比去年买的还厉害"),
            ("浮毛脱落", "袖口蹭一下就是一手毛，没法穿出门"),
        ],
        "家纺": [
            ("浮毛脱落", "毛毯一抖全是浮毛，黑裤子沾一层"),
            ("清洗后掉毛", "洗了一次掉毛更厉害，脱水后满地绒毛"),
            ("浮毛脱落", "铺了一晚，床单上全是细毛，扫都扫不干净"),
            ("清洗后掉毛", "广告写不掉毛，实际第一次下水就掉一大把"),
            ("浮毛脱落", "绒毛一直掉，孩子过敏了，只能退"),
        ],
    },
    "MATERIAL": {
        "服饰": [
            ("成分与宣传不符", "摸着像化纤，跟说的纯羊毛完全不是一回事"),
            ("成分与宣传不符", "皮衣手感发硬，不像直播里那么软"),
            ("克重/厚度不足", "绒很薄，没有直播间那种厚实感"),
            ("成分与宣传不符", "说是头层皮，闻着一股胶味，手感也不对"),
        ],
        "家纺": [
            ("成分与宣传不符", "说是全棉，洗一次就起球，手感发涩"),
            ("克重/厚度不足", "毯子比直播里薄很多，透光"),
            ("气味异常", "凉席一股塑料味，不是说的冰丝"),
        ],
    },
    "LOGISTICS": {
        "服饰": [
            ("外箱破损", "快递箱破了，皮衣肩部蹭掉一块皮"),
            ("外箱破损", "物流太暴力，盒子瘪了，衣服有折痕还有异味"),
            ("内包装破损", "包装袋破了个大口子，衣服直接露在外面"),
        ],
        "家纺": [
            ("受潮/污染", "外包装压扁了，毯子有一道压痕，还有污渍"),
            ("内包装破损", "收到时包装袋破了，四件套沾了灰"),
            ("外箱破损", "外箱变形，凉席边角折断"),
            ("受潮/污染", "四件套包装被雨水泡过，有霉点"),
        ],
    },
    "CRAFT": {
        "服饰": [
            ("走线/缝合", "走线歪了，袖口那里线头一堆"),
            ("五金/配件", "拉链卡住拉不动，试了三次"),
            ("走线/缝合", "皮衣内衬脱线，穿一天就开线"),
            ("五金/配件", "扣子钉得歪，一颗已经掉了"),
        ],
        "家纺": [
            ("走线/缝合", "四件套有一处明显跳线，还有个小洞"),
            ("走线/缝合", "毛毯包边没缝住，一角散开了"),
            ("五金/配件", "枕套拉链是坏的，拉不上"),
        ],
    },
    "DELAY": {
        "服饰": [
            ("超时发货", "下单十天还没发货，直播说 48 小时发"),
            ("超时发货", "承诺三天到，结果一周才发"),
        ],
        "家纺": [
            ("预售超期", "预售写的七天，实际压了半个月"),
            ("超时发货", "催了三次客服才发货，赶不上用"),
        ],
    },
    "MISSING": {
        "服饰": [
            ("主件漏发", "两只手套只发了一只"),
            ("赠品/配件漏发", "说的防尘袋没发，毛领也没给"),
        ],
        "家纺": [
            ("主件漏发", "买四件套只发了被套，枕套不见了"),
            ("赠品/配件漏发", "赠品毛球修剪器没发"),
        ],
    },
    "OTHER": {
        "服饰": [("主观不满意", "整体不满意，就是想退"), ("主观不满意", "买回来发现用不上")],
        "家纺": [("主观不满意", "收到没什么问题，就是不喜欢这个花色")],
    },
}

# 混因差评：一条评价里同时出现两个原因，用来检验多标签打分与置信度
MIXED_SUFFIX = [
    "，颜色也不太对",
    "，码也拿不准",
    "，包装还压坏了",
    "，掉毛也厉害",
    "，做工也糙",
]

VENDOR_BY_WEEK_CACHE: dict = {}


def _pick_product(rng: random.Random, apparel: bool):
    pool = [p for p in PRODUCTS if p[6] == ("服饰" if apparel else "家纺")]
    return rng.choice(pool)


def _pick_product_for_reason(rng: random.Random, reason: str, apparel_share: float):
    """原因与类目有物理耦合：掉毛只可能出现在毛绒/毛毯，尺码在两类目都存在。"""
    if reason in ("SHED",):
        pool = [p for p in PRODUCTS if p[3] in ("毛毯", "毛绒外套", "羽绒服", "皮衣")]
        return rng.choice(pool)
    if reason in ("LOGISTICS", "DELAY", "MISSING", "CRAFT", "OTHER"):
        return _pick_product(rng, rng.random() < apparel_share)
    return _pick_product(rng, rng.random() < apparel_share)


# 场景前缀：让同一条句式在不同买家笔下不完全一样，评论文本不至于每屏都重样
PREFIXES = [
    "东西收到了，", "第一次在这家买，", "回购的第三件了，", "给老人买的，",
    "直播间抢的，", "等了一周才到，", "和同事一人一件，", "冲着主播推荐下单的，",
    "看评价都说好才买的，", "北方冬天用的，",
]
SUFFIXES = [
    "，客服倒是回复挺快的", "，申请退货倒是顺利", "，就是有点失望",
    "，希望商家改进", "，已经退回去了", "，不打算再买了",
]


def _make_text(rng: random.Random, reason: str, cat: str):
    pool = TEXT_BANK[reason][cat]
    subtype, base = rng.choice(pool)
    text = base
    if rng.random() < 0.22:
        text += rng.choice(MIXED_SUFFIX)
    if rng.random() < 0.42:
        text = rng.choice(PREFIXES) + text
    if rng.random() < 0.38:
        text += rng.choice(SUFFIXES)
    return subtype, text


def _costs(rng: random.Random, price: float, weight: str, apparel: bool):
    """单笔退货的直接成本拆解。口径见 core/metrics.py 的 FINANCE_DOC。"""
    base_ship = {"轻": 6.0, "中": 9.0, "重": 13.0}[weight]
    return_ship = round(base_ship + rng.uniform(-1.2, 2.6), 1)
    packaging = round(rng.uniform(1.8, 4.6), 1)
    # 二次销售折价：拆封后按清仓/二手处理，服饰折价率高于家纺
    rate = rng.uniform(0.05, 0.13) if apparel else rng.uniform(0.03, 0.09)
    depreciation = round(price * rate, 1)
    cs_cost = round(rng.uniform(3.5, 7.5), 1)
    return return_ship, packaging, depreciation, cs_cost


def _allocate(freq: dict, n: int):
    """按频率把 n 个名额整数化分配（最大余数法），保证分布与设定一致、可复算。"""
    if n <= 0:
        return []
    keys = list(freq.keys())
    raw = {k: freq[k] * n for k in keys}
    base = {k: int(raw[k]) for k in keys}
    rest = n - sum(base.values())
    order = sorted(keys, key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:rest]:
        base[k] += 1
    out = []
    for k in keys:
        out.extend([k] * base[k])
    return out


def build():
    rng = random.Random(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "reviews_demo.csv")

    headers = [
        "订单编号", "下单时间", "商品ID", "商品名称", "一级类目", "二级类目",
        "成交金额", "购买数量", "是否退货", "退货原因", "评价内容", "评分",
        "是否带图", "物流商", "直播场次", "退货物流成本", "包装成本",
        "二次销售折价", "客服处理成本", "数据周期", "实验分组",
    ]

    rows, gt = [], []
    start = datetime(2026, 10, 20, 19, 0, 0)
    order_seq = 0

    for week in range(1, 8):
        n_orders = WEEK_ORDERS[week]
        campaign = WEEK_CAMPAIGN[week]
        vendor = WEEK_VENDOR[week]
        apparel_share = WEEK_APPAREL_SHARE.get(week, 0.55)
        groups = ["A_原话术", "B_新增尺码提示"] if week == 7 else [None]

        # 一、先定每一单的商品与时间（与是否退货无关，避免选择偏差）
        orders = []
        for i in range(n_orders):
            prod = _pick_product(rng, rng.random() < apparel_share)
            day = (week - 1) * 7 + rng.randint(0, 6)
            ts = start + timedelta(days=day, hours=rng.randint(0, 6), minutes=rng.randint(0, 59))
            orders.append({
                "prod": prod, "ts": ts,
                "group": groups[i % len(groups)] if len(groups) > 1 else None,
            })

        is_ret = [False] * n_orders
        reason_of = {}

        # 二、退货配额：组 → SKU 两级分配，最后按 SKU 画像分原因
        for g in groups:
            idx_g = [i for i, o in enumerate(orders) if o["group"] == g]
            if week == 7:
                rate = WEEK7_RETURN_RATE[g]
                pk = "W7A" if g == "A_原话术" else "W7B"
            else:
                rate = WEEK_RETURN_RATE[week]
                pk = "P1" if week <= 2 else ("P2" if week <= 4 else "P3")

            n_ret = int(round(len(idx_g) * rate))
            by_sku = {}
            for i in idx_g:
                by_sku.setdefault(orders[i]["prod"][0], []).append(i)

            raw = {sku: len(v) * PERIOD_SKU_FACTOR[pk].get(sku, 1.0) for sku, v in by_sku.items()}
            tot = sum(raw.values()) or 1.0
            quota, frac, acc = {}, [], 0
            for sku, w in raw.items():
                exact = n_ret * w / tot
                quota[sku] = int(exact)
                acc += int(exact)
                frac.append((exact - int(exact), sku))
            for _, sku in sorted(frac, reverse=True)[:max(0, n_ret - acc)]:
                quota[sku] = quota.get(sku, 0) + 1

            for sku, cand in by_sku.items():
                n = min(quota.get(sku, 0), len(cand))
                if n <= 0:
                    continue
                picked = rng.sample(cand, n)
                alloc = _allocate(sku_mix(pk, sku), n)
                rng.shuffle(alloc)
                for i, rsn in zip(picked, alloc):
                    is_ret[i] = True
                    reason_of[i] = rsn

        # 三、落表
        for i, o in enumerate(orders):
            order_seq += 1
            sku, name, cat1, cat2, price, weight, kind = o["prod"]
            group = o["group"]
            if week <= 6:
                period_key = "P1" if week <= 2 else ("P2" if week <= 4 else "P3")
            else:
                period_key = "W7A" if group == "A_原话术" else "W7B"
            apparel = kind == "服饰"
            qty = 1 if rng.random() < 0.9 else 2
            amount = round(price * qty * rng.uniform(0.88, 1.0), 2)
            oid = f"DD{202610000 + order_seq}"

            if is_ret[i]:
                reason = reason_of[i]
                subtype, text = _make_text(rng, reason, "服饰" if apparel else "家纺")
                coarse = rng.choice(COARSE_REASON[reason])
                rating = rng.choice([1, 1, 1, 2, 2, 3])
                has_img = rng.random() < (0.74 if reason in ("COLOR", "CRAFT", "LOGISTICS") else 0.38)
                rs, pc, dp, cs = _costs(rng, amount, weight, apparel)
                gt.append([oid, reason, subtype])
                rows.append([
                    oid, o["ts"].strftime("%Y-%m-%d %H:%M:%S"), sku, name, cat1, cat2,
                    f"{amount:.2f}", qty, "是", coarse, text, rating,
                    "是" if has_img else "否", vendor, campaign,
                    f"{rs:.1f}", f"{pc:.1f}", f"{dp:.1f}", f"{cs:.1f}",
                    period_key, group or "-",
                ])
            else:
                rating = rng.choices([5, 4, 3, 0], weights=[0.52, 0.24, 0.10, 0.14], k=1)[0]
                text = "" if rating == 0 else ("挺好的，跟直播差不多" if rating >= 4 else "还行吧")
                rows.append([
                    oid, o["ts"].strftime("%Y-%m-%d %H:%M:%S"), sku, name, cat1, cat2,
                    f"{amount:.2f}", qty, "否", "", text, rating,
                    "否", vendor, campaign, "0", "0", "0", "0", period_key, group or "-",
                ])

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    gt_path = os.path.join(DATA_DIR, "_ground_truth.csv")
    with open(gt_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["订单编号", "真值归因", "真值子类"])
        w.writerows(gt)

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "rows": len(rows),
        "returns": len(gt),
        "weeks": 7,
        "note": "结构化仿真数据集：骨架取自海宁许村家纺与海宁皮革城类目的退货特征，"
                "差评原文由类目专属句式库合成，用于离线演示归因链路。",
        "periods": {"P1": "第 1-2 周", "P2": "第 3-4 周", "P3": "第 5-6 周（当前）",
                    "W7A": "第 7 周 A 组 原话术", "W7B": "第 7 周 B 组 新增尺码提示"},
        "columns": headers,
    }
    with open(os.path.join(DATA_DIR, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[build] wrote {out_path} rows={len(rows)} returns={len(gt)}")
    return out_path


if __name__ == "__main__":
    build()
