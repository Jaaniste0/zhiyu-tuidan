# -*- coding: utf-8 -*-
"""
构建「奶茶店」演示数据集，用来证明这套系统不是只会做服装退货。

产出：
    data/reviews_demo_food.csv        商家侧导出表（外卖平台口径）
    data/_ground_truth_food.csv       逐条真值，只在评测里用，运行时不参与

为什么需要第二份演示集
    服装那份的说服力有天花板：评委看到「尺码 / 色差 / 掉毛」会自然认为
    这是一套服装专用工具。奶茶店的表里根本没有「退货」这个概念——东西卖出
    就喝了，没有退回来的物流，问题表现为「差评 + 赔付 + 复购流失」。
    如果系统能在同一套算法上算出「差评率 / 太甜 / 出餐慢 / 洒漏」，
    才说明它真的是「找问题 → 改问题 → 提利润」的通用骨架，不是行业工具。

故事线（数据是可复算的，不是随口编的）
    W1–W2  只有一个出品台，午高峰出餐慢，WAIT（出餐/配送慢）是最大头
    W3     上双人出品位 + 珍珠预煮保温 → WAIT 从 33% 掉到 20%
    W3     同时上「0 糖气泡茶」，点单页默认全糖 → TASTE（口味/甜度）开始爬
    W4–W6  TASTE 反超成第一，问题从「等太久」换成「太甜」
    这条迁移和服装那份（物流破损 → 尺码预期）是同一种结构：**总量没大变，
    问题性质变了**。系统的价值就在能自己看出来这件事。

字段口径
    列名故意用外卖平台的叫法（是否差评 / 差评原因 / 配送费 / 重做报废成本），
    与服装那份（是否退货 / 退货原因 / 退货物流成本）不同——用来验证
    core/ingest/schema.py 的别名词归一确实在干活，而不是靠固定表头吃饭。
"""

from __future__ import annotations

import csv
import os
import random
from datetime import datetime, timedelta

SEED = 20261210
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

# ---------------------------------------------------------------- 商品
# sku, 品名, 一级类目, 二级类目, 售价, 单杯成本
PRODUCTS = [
    ("MT-1001", "珍珠奶茶 大杯", "餐饮", "奶茶", 16.0, 5.2),
    ("MT-1002", "芝士葡萄 大杯", "餐饮", "果茶", 22.0, 7.8),
    ("MT-1003", "生椰拿铁 中杯", "餐饮", "咖啡", 19.0, 6.4),
    ("MT-1004", "芋泥波波奶茶 大杯", "餐饮", "奶茶", 20.0, 7.0),
    ("MT-1005", "鸭屎香柠檬茶 大杯", "餐饮", "果茶", 18.0, 5.6),
    ("MT-1006", "杨枝甘露 大杯", "餐饮", "果茶", 24.0, 8.6),
    ("MT-1007", "多肉葡萄冰沙 大杯", "餐饮", "冰沙", 23.0, 8.0),
    ("MT-1008", "黑糖珍珠鲜奶 中杯", "餐饮", "奶茶", 18.0, 6.0),
    ("SN-2001", "现炸鸡排", "餐饮", "小食", 15.0, 5.0),
    ("SN-2002", "芋圆双皮奶", "餐饮", "甜品", 16.0, 5.4),
]

# 各 SKU 的销量权重（奶茶店典型的长尾：前三个占一半）
PRODUCT_WEIGHT = [18, 14, 13, 11, 10, 9, 8, 7, 6, 4]

# ---------------------------------------------------------------- 周与活动
WEEK_ORDERS = {1: 520, 2: 560, 3: 610, 4: 640, 5: 690, 6: 740}
WEEK_BAD_RATE = {1: 0.112, 2: 0.106, 3: 0.093, 4: 0.088, 5: 0.097, 6: 0.103}

WEEK_CAMPAIGN = {
    1: "开业第二周",
    2: "开学季团购",
    3: "0 糖气泡茶上新",
    4: "双人出品位改造",
    5: "会员日",
    6: "周年庆",
}

# 各周差评原因结构。改这里就等于改故事线，所有数字重算。
WEEK_MIX = {
    1: {"TASTE": 0.20, "TEMP": 0.10, "WAIT": 0.34, "SPILL": 0.12,
        "TOPPING": 0.09, "PORTION": 0.06, "FRESH": 0.02, "SERVICE": 0.04, "OTHER": 0.03},
    2: {"TASTE": 0.22, "TEMP": 0.10, "WAIT": 0.33, "SPILL": 0.11,
        "TOPPING": 0.09, "PORTION": 0.06, "FRESH": 0.02, "SERVICE": 0.04, "OTHER": 0.03},
    3: {"TASTE": 0.28, "TEMP": 0.11, "WAIT": 0.20, "SPILL": 0.13,
        "TOPPING": 0.09, "PORTION": 0.07, "FRESH": 0.02, "SERVICE": 0.05, "OTHER": 0.05},
    4: {"TASTE": 0.33, "TEMP": 0.12, "WAIT": 0.17, "SPILL": 0.12,
        "TOPPING": 0.08, "PORTION": 0.07, "FRESH": 0.02, "SERVICE": 0.05, "OTHER": 0.04},
    5: {"TASTE": 0.38, "TEMP": 0.12, "WAIT": 0.15, "SPILL": 0.11,
        "TOPPING": 0.08, "PORTION": 0.06, "FRESH": 0.02, "SERVICE": 0.04, "OTHER": 0.04},
    6: {"TASTE": 0.41, "TEMP": 0.13, "WAIT": 0.14, "SPILL": 0.10,
        "TOPPING": 0.07, "PORTION": 0.06, "FRESH": 0.02, "SERVICE": 0.04, "OTHER": 0.03},
}

# 平台粗口径。故意跟细因不一一对应，模拟真实平台只有四五档粗原因
COARSE = {
    "TASTE": "口味问题",
    "TEMP": "描述不符",
    "WAIT": "配送问题",
    "SPILL": "包装破损",
    "TOPPING": "少送/漏送",
    "PORTION": "描述不符",
    "FRESH": "食品安全",
    "SERVICE": "服务态度",
    "OTHER": "其他",
}

# 配送方。W3 起换「自配送+保温箱」，这是出餐/配送类差评下降的业务原因
WEEK_VENDOR = {1: "美团专送", 2: "美团专送", 3: "美团专送", 4: "自配送+保温箱",
               5: "自配送+保温箱", 6: "自配送+保温箱"}

# ---------------------------------------------------------------- 评价句式库
# 每条都带足够强的行业词，让词表归因能落地；不是随机拼字。
# 结构是 (句子, 子维度名)。子维度名直接抄 core/industry/builtin/food.py 的
# SUBTYPES——这样真值文件能同时评「主因」和「子维度」两层，不用另造一套词。
BAD_REVIEWS = {
    "TASTE": [
        ("三分糖还是太甜了，齁得慌，喝两口就放下了", "过甜"),
        ("备注写的是无糖，结果还是很甜，甜度根本没看备注", "过甜"),
        ("这杯完全没味道，像兑水一样，寡淡得不行", "过淡/没味道"),
        ("茶味太淡了，水味很重，喝起来像涮杯水", "过淡/没味道"),
        ("跟以前喝的味道不一样了，变了味，奶味也淡", "风味与以往不一致"),
        ("味道不对，点了少糖比全糖还甜，是不是做错了", "风味与以往不一致"),
        ("太苦了，茶底苦涩，喝一口就受不了", "苦涩/香精味"),
        ("一股香精味，不像鲜奶做的，难喝", "苦涩/香精味"),
        ("偏甜，下次不敢点标准糖了", "过甜"),
        ("全糖齁甜，半糖也甜，甜度能不能有个准", "过甜"),
    ],
    "TEMP": [
        ("点的是去冰，送来还是半杯冰，冰块太多", "去冰未去"),
        ("去冰未去，杯子里冰块还有一大把", "去冰未去"),
        ("要常温给了冰的，太冰了，喝不了", "去冰未去"),
        ("少冰结果一半都是冰，化了以后整杯都是水", "冰块融化"),
        ("冰块充数，喝两口就没了，去冰根本没用", "冰量过多"),
        ("热饮送来是温的，一点都不热，冷掉了", "热饮变凉"),
        ("点了热饮，到手是凉的，温度完全不对", "热饮变凉"),
    ],
    "WAIT": [
        ("等太久了，出餐慢，午休就半小时全耗在这", "出餐慢"),
        ("排队排了半小时，就为一杯奶茶", "出餐慢"),
        ("出餐真的太慢，前面就三个人等了二十分钟", "出餐慢"),
        ("下单一个小时还没到，配送太慢", "配送超时"),
        ("催了三次单都没人理，超时很久才送到", "配送超时"),
        ("骑手送了很久，等到的时候冰都化了", "配送超时"),
        ("预计 20 分钟，实际快一小时，迟到太久", "配送超时"),
    ],
    "SPILL": [
        ("杯子没盖好，洒了一袋子，包装全是黏的", "杯盖脱落"),
        ("杯盖脱落，洒了一桌，体验太差", "杯盖脱落"),
        ("封口没封严，路上漏液，袋子都破了", "封口不严"),
        ("封膜破了个口子，漏了一半，外包装全是水", "封口不严"),
        ("盖子扣不紧，倒的时候洒了半杯在包里", "封口不严"),
        ("杯子变形压扁了，一打开就漏", "杯体破损"),
    ],
    "TOPPING": [
        ("珍珠夹生，咬不动，硬的像小石头", "珍珠夹生"),
        ("芋圆没熟，咬开还是硬的", "珍珠夹生"),
        ("波霸是坨的，粘牙，明显放久了", "珍珠夹生"),
        ("点了加珍珠结果没给，小料漏加了", "小料漏加"),
        ("加了双份珍珠，实际跟没加一样，忘加了吧", "小料漏加"),
        ("小料少得可怜，配料就杯底一点点", "小料量少"),
    ],
    "PORTION": [
        ("分量太少，半杯都是冰，杯子还小", "杯量偏少"),
        ("大杯跟中杯一样，杯量明显不满", "杯量偏少"),
        ("偷工减料，杯中杯，量少得可怜", "杯量偏少"),
        ("不够喝，两口就没了，杯量对不上价格", "杯量偏少"),
        ("跟图片差距太大了，缩水严重", "与图片差距"),
        ("照片上满满一杯，到手半杯，差距太明显", "与图片差距"),
    ],
    "FRESH": [
        ("喝了一口发现发酸，感觉变质了", "变质发酸"),
        ("奶盖发酸，肯定是过期了", "变质发酸"),
        ("珍珠有异味，像是隔夜的料", "变质发酸"),
        ("杯子里有一根头发，太恶心了", "异物"),
        ("杯底有黑色异物，不敢再喝", "异物"),
        ("喝完拉肚子，怀疑不新鲜", "变质发酸"),
    ],
    "SERVICE": [
        ("店员态度特别差，爱答不理", "门店态度"),
        ("店员甩脸子，问一句就不耐烦", "门店态度"),
        ("门店态度差，说话很凶", "门店态度"),
        ("打电话过去客服一直推脱，不给退", "售后推脱"),
        ("投诉了没人理，服务太差", "售后推脱"),
    ],
    "OTHER": [
        ("点错单了，下的不是我想要的那杯", "主观/点错单"),
        ("不想要了，重复下单麻烦退一下", "主观/点错单"),
        ("太贵了，不值这个价", "主观/点错单"),
        ("不会再买了，换个牌子", "主观/点错单"),
        ("随便点的，喝不惯这个味", "主观/点错单"),
    ],
}

GOOD_REVIEWS = [
    "挺好喝的，甜度刚好", "味道不错，出餐也快", "包装完整，没有洒",
    "珍珠很有嚼劲，好评", "回购很多次了，稳定", "冰量刚好，很解暑",
    "服务态度好，会再来", "送来还是冰的，速度很快", "分量足，性价比高",
    "茶底香，奶味浓", "",
]

# 各原因的单笔损耗构成（元）。差评单才有，正常单全 0。
COST_BY_REASON = {
    #            配送费  包装  重做/报废  客服
    "TASTE":    (4.6, 1.8, 7.2, 1.5),
    "TEMP":     (4.6, 1.8, 7.6, 1.4),
    "WAIT":     (4.6, 1.8, 0.0, 2.6),   # 慢不等于要重做，主要是补偿券与客服
    "SPILL":    (5.2, 2.1, 8.4, 1.8),
    "TOPPING":  (4.6, 1.8, 7.8, 1.6),
    "PORTION":  (4.6, 1.8, 6.4, 1.3),
    "FRESH":    (4.6, 1.8, 12.0, 3.2),
    "SERVICE":  (0.0, 0.0, 3.0, 2.4),
    "OTHER":    (2.0, 1.2, 2.0, 1.6),
}


def _pick(rng: random.Random, weights: dict) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def _jitter(rng: random.Random, base: float, lo: float, hi: float) -> float:
    return round(max(0.0, base + rng.uniform(lo, hi)), 2)


def build() -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    rows: list[dict] = []
    truth: list[dict] = []
    seq = 0
    start = datetime(2026, 3, 2, 10, 0, 0)      # W1 周一

    skus = [p[0] for p in PRODUCTS]
    pidx = {p[0]: p for p in PRODUCTS}

    for wk, n_orders in WEEK_ORDERS.items():
        n_bad = int(round(n_orders * WEEK_BAD_RATE[wk]))
        # 差评单先定位，再打散到整周，避免「差评集中在某一天」的假象
        bad_slots = set(rng.sample(range(n_orders), k=n_bad))
        for i in range(n_orders):
            seq += 1
            sku = rng.choices(skus, weights=PRODUCT_WEIGHT, k=1)[0]
            _, name, cat1, cat2, price, _cost = pidx[sku]
            is_bad = i in bad_slots
            reason = _pick(rng, WEEK_MIX[wk]) if is_bad else ""

            if is_bad:
                review, subtype = rng.choice(BAD_REVIEWS[reason])
                cands = [reason]
                if rng.random() < 0.22:      # 一部分差评会顺带抱怨第二件事
                    pool = {k: 1 for k in ("TEMP", "PORTION", "SPILL", "WAIT") if k != reason}
                    second = _pick(rng, pool)
                    # 不能抽到同一句模板，否则会造出「…去冰根本没用，…去冰根本没用」
                    extra, _ = rng.choice([x for x in BAD_REVIEWS[second] if x[0] != review])
                    review = review + "，" + extra
                    cands.append(second)
                    subtype = ""             # 混因句没有唯一子维度，不参与子维度评分
                rating = rng.choices([1, 2, 3], weights=[62, 30, 8], k=1)[0]
                ship, pack, depr, cs = COST_BY_REASON[reason]
                ship = _jitter(rng, ship, -0.6, 0.8) if ship else 0.0
                pack = _jitter(rng, pack, -0.3, 0.4) if pack else 0.0
                depr = _jitter(rng, depr, -1.5, 1.8) if depr else 0.0
                cs = _jitter(rng, cs, -0.4, 0.6) if cs else 0.0
                has_img = "是" if rng.random() < 0.31 else "否"
            else:
                cands = []
                review = rng.choice(GOOD_REVIEWS)
                rating = rng.choices([4, 5, 3], weights=[34, 62, 4], k=1)[0]
                ship = pack = depr = cs = 0.0
                has_img = "是" if rng.random() < 0.08 else "否"

            ts = start + timedelta(days=(wk - 1) * 7 + i % 7,
                                   hours=rng.randint(0, 12), minutes=rng.randint(0, 59))
            order_id = f"MT2026{seq:05d}"
            rows.append({
                "订单编号": order_id,
                "下单时间": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "商品ID": sku,
                "商品名称": name,
                "一级类目": cat1,
                "二级类目": cat2,
                "成交金额": f"{price + rng.choice([0, 0, 0, 2, 3]):.2f}",
                "购买数量": 1 if rng.random() < 0.78 else 2,
                "是否差评": "是" if is_bad else "否",
                "差评原因": COARSE[reason] if is_bad else "",
                "评价内容": review,
                "评分": rating,
                "是否带图": has_img,
                "物流商": WEEK_VENDOR[wk],
                "门店活动": WEEK_CAMPAIGN[wk],
                "配送费": f"{ship:.2f}",
                "包装成本": f"{pack:.2f}",
                "重做报废成本": f"{depr:.2f}",
                "客服处理成本": f"{cs:.2f}",
                "数据周期": f"W{wk}",
            })
            if is_bad:
                # 真值给的是「可接受的答案集合」而不是唯一答案：真实差评里
                # 两成以上会顺带抱怨第二件事（「太甜了，而且送来都是冰」），
                # 强行标一个唯一答案，评测就会把「答对了另一件」算成答错。
                truth.append({"订单编号": order_id, "真值归因": reason,
                              "真值候选": "|".join(cands), "真值子类": subtype})
    return rows, truth


def main() -> None:
    rows, truth = build()
    out = os.path.join(DATA_DIR, "reviews_demo_food.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    gt = os.path.join(DATA_DIR, "_ground_truth_food.csv")
    with open(gt, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["订单编号", "真值归因", "真值候选", "真值子类"])
        w.writeheader()
        w.writerows(truth)

    n_bad = len(truth)
    print(f"rows={len(rows)}  bad={n_bad}  bad_rate={n_bad / len(rows) * 100:.1f}%")
    print(f"→ {out}")
    print(f"→ {gt}")


if __name__ == "__main__":
    main()
