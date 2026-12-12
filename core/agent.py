"""
商家端 Agent 编排。

结构上是一个很小的 ReAct：先用规则做意图识别，再调对应的工具函数（全是确定性
计算），最后把结果组织成对话块 + 一张回执。大模型在这里是可选的外围，只负责
把结论换个说法（core/llm_client.py），不参与任何判定。

为什么意图识别不用大模型
    商家的问题集中在十来种句式里，「为什么这款退货高」「能省多少钱」「怎么改」
    用关键词加实体抽取就够，而且出错时能定位到是哪条规则没覆盖。用大模型做意图
    分类，一旦分错，后面调用的工具全错，现场还没法解释为什么。
"""

from __future__ import annotations

import functools
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core import advice as advice_mod
from core import classifier, industry, llm_client, metrics
from core import multidispatch as multi

PCT = lambda v: f"{v:.1f}%"
MONEY = lambda v: f"{v:,.0f} 元"


# --------------------------------------------------------------------- 对话块
def p(v: str) -> dict:
    return {"t": "p", "v": v}


def h(v: str) -> dict:
    return {"t": "h", "v": v}


def ul(items: List[str]) -> dict:
    return {"t": "ul", "v": [i for i in items if i]}


def kv(pairs: List[Tuple[str, str]]) -> dict:
    return {"t": "kv", "v": [[k, v] for k, v in pairs]}


def quote(text: str, meta: str) -> dict:
    return {"t": "quote", "v": {"text": text, "meta": meta}}


def chips(items: List[Tuple[str, str, str]]) -> dict:
    return {"t": "chips", "v": [{"k": k, "v": v, "tone": t} for k, v, t in items]}


def table(head: List[str], rows: List[List[str]],
          items: Optional[List[dict]] = None) -> dict:
    """
    items 与 rows 一一对应，是这一行「点开看什么」的坐标，
    前端据此在右侧回执栏拉详情。没有 items 的表就是只读表。
    """
    v = {"head": head, "rows": rows}
    if items:
        v["items"] = items
    return {"t": "table", "v": v}


def note(v: str) -> dict:
    return {"t": "note", "v": v}


def _attr_rows(rows: List[dict], top: int = 5):
    """归因表的前 top 行 + 一行「其他」。

    只给前 5 不交代其余，读者会默认「就这 5 类」——实测服装 Top5 合计 95.8%，
    剩下 4.2% 一个字没说，这张表把账做不平。补一行「其他（N 类）」，
    份额按「其余各类单数 ÷ 有归因的退货总数」现算，而不是拿 100 减前五行之和
    （减出来的值会跟着四舍五入飘）。
    其他行刻意不给 items：它是若干类的合计，点开没有对应的详情页，
    给了会让整张表的每一行都看起来能点。
    """
    head, rest = rows[:top], rows[top:]
    # 只剩一类时不写「其他（1 类）」——那一类有自己的名字，名字比「其他」有用，
    # 而且写成其他行就没法点开了。
    if len(rest) == 1:
        head, rest = rows, []
    body = [[r["name"], str(r["count"]), PCT(r["share"]), MONEY(r["loss"])] for r in head]
    items = [{"kind": "reason", "code": r["code"]} for r in head]
    if rest:
        total = sum(r["count"] for r in rows) or 1
        cnt = sum(r["count"] for r in rest)
        body.append([f"其他（{len(rest)} 类）", str(cnt),
                     PCT(cnt / total * 100), MONEY(sum(r["loss"] for r in rest))])
    return body, items


def _chan_text(hit: dict) -> str:
    """证据的分数来源。稠密路关掉时只写 BM25——写「向量 0.000」会让人以为那条被算了零分。"""
    ch = hit.get("channels") or {}
    out = f"BM25 {ch.get('bm25', 0):.3f}"
    if ch.get("dense") is not None:
        out += f" · 向量 {ch['dense']:.3f}"
    return out


# --------------------------------------------------------------------- 意图词典
INTENTS: List[Tuple[str, List[str], float]] = [
    ("capability", ["你能做什么", "你会什么", "有什么功能", "怎么用", "使用说明", "帮我做", "你是谁", "能干嘛", "干嘛", "做啥"], 3.0),
    ("dataset", ["数据来源", "数据从哪", "数据哪来", "爬", "上传", "样本", "多少条", "口径", "数据集", "替换", "换掉", "换一份", "换成"], 2.2),
    # 「效果怎么样」「有没有变好」「好点了吗」是老板最自然的追问，之前一条
    # 都进不来：这三句里没有「实验/对照/有效」这类词，而「怎么样」被排进
    # GENERIC_KW，于是整句被判越界。判断依据不该是词像不像，而是有没有数据能答。
    ("ab", ["试运行", "a/b", "ab 测试", "对照", "验证", "有没有用", "有效吗", "实验",
            "效果", "变好", "好点", "有没有效果", "管用", "结果", "改善"], 2.6),
    ("finance", ["能省", "省多少", "值不值", "利润", "财务", "回本", "投入", "roi", "成本",
                 "赚", "划算", "商业价值", "多少钱", "有救", "还有救",
                 "还能救", "救吗"], 2.6),
    ("compare", ["变化", "变动", "怎么变", "为什么变", "变了", "对比", "比上", "之前", "上周",
                 "迁移", "转向", "以前", "趋势", "主因", "换成", "转成", "结构", "哪一期",
                 "为什么会这样", "为啥会这样", "涨了", "跌了", "还是跌"], 2.4),
    ("advice", ["怎么改", "怎么办", "建议", "话术", "措施", "整改", "优化", "如何降", "怎么降",
                "改进", "改哪", "该改", "先改", "动哪", "优先", "从哪下手",
                # 「哪类最花钱」问的是「按损耗排个序」，rank_by_impact 正好答这个。
                # 之前这条落到 evidence（因为句子里有「差评」），答成了一串无关原话。
                "最花钱", "最费钱", "哪类最", "哪个最", "最大头", "占最多",
                "方案", "做什么", "该做什么", "如何减"], 2.4),
    # 「差评」曾被放进 evidence 词表，结果奶茶店的「为什么差评这么多」被判成
    # 「查证据」——因为「差评」是任何评价类问题都会出现的词，不指向具体意图。
    # 现在只留真正指向「给我看原文」的说法。
    ("evidence", ["原文", "证据", "原话", "评论", "举例", "例子", "抽样", "几条",
                  "给我看", "具体说", "样本"], 2.0),
    ("why", ["为什么", "原因", "为啥", "怎么会", "哪来的", "归因",
             "问题出在", "出在哪"], 1.8),
    # 「现在」「最近」「多少」「怎么样」这类词不进意图表：它们是时间词/泛问词，
    # 只说明「没指明问哪一类」，而 overview 本来就是「一个具体类别都没命中」
    # 时的兜底。把它们按 1.2 累加，等于用字数投票压过具体证据——
    # 实测两处：加个「现在」，「多少条数据」(dataset 2.2) 被「多少+现在」(2.4)
    # 压成概览；「色差是怎么回事」解析到了原因，也被「现在」(1.2) 压成概览。
    # 两个字换个答案，那不是意图识别，是字数比较。
    ("overview", ["整体", "情况", "看板", "概览", "状况", "表现", "还好吗"], 1.2),
]

# 泛问/时间词。留着这份清单是为了说明「它们为什么不在意图表里」：
# 范围判定（是不是问本店的事）和「缺省即概览」两件事都不需要它们参与打分。
VAGUE_KW = ("现在", "最近", "目前", "多少", "怎么样", "咋样", "怎样", "如何")

# 原因词典（「为什么太甜」里的「太甜」要落到哪个原因）不再写死在这里，
# 改由行业档案的 lexicon 现算——见 StoreAgent._build_reason_hints。
# 写死的版本只认得尺码、色差、掉毛，换成奶茶店就全瞎了。

# --------------------------------------------------------------------- 范围判定
# 「现在」「最近」「怎么样」这类词任何话题都会出现，单靠它们不足以说明
# 用户在问这家店的数据。把它们排除后剩下的词才算业务信号。
GENERIC_KW = {"现在", "最近", "怎么样", "多少", "情况", "整体", "概览",
              "为什么", "为啥", "原因", "怎么会", "怎么", "如何",
              "怎么办", "建议", "优化", "改进", "措施", "帮忙"}

# 通用零售业务词：不分行业都用得上。行业专属的那批（服装「尺码/色差」、
# 茶饮「太甜/冰块」）在档案的 domain_kw 里，构造 StoreAgent 时并进来，
# 所以这一层不需要知道世界上有哪些行业。
DOMAIN_KW = sorted(
    {k for _, kws, _ in INTENTS for k in kws if k not in GENERIC_KW}
    | {"订单", "店", "门店", "店铺", "卖家", "商家", "买家", "客户", "客服",
       "售后", "投诉", "差评", "好评", "评价", "评分", "退款", "数据", "周期",
       "这周", "上周", "本周", "生意", "经营", "销售", "业绩", "营业额",
       "gmv", "毛利", "利润", "成本", "单量"}
)

# 短语级白名单。理由见 _intent() 里的注释：单词「整体」「情况」在 GENERIC_KW 里
# 被排掉了，只剩它们俩的问法会被误判越界。这里按短语补回来，粒度和上面的
# 单词表正好相反——越具体越安全。
SCOPE_PHRASES = ("整体情况", "总体情况", "大盘", "整体表现", "店里的情况",
                 "店铺情况", "经营情况", "生意怎么样", "现在情况",
                 # 「现在怎么样」两个字拆开都在 GENERIC_KW 里，连起来却是一句
                 # 标准的经营追问。和上面几条同理：按短语补，不按单词放水。
                 "现在怎么样", "目前怎么样", "最近怎么样", "现在什么情况",
                 # 判断题进入业务域：问「严重吗」的前提是看这家店的数据。
                 "严重", "正常吗", "算不算高",
                 # 「整体概览」「总体表现」里的词单拎出来都是通用词，
                 # 连起来才是业务问法——和上面同理，按短语补。
                 "整体概览", "总体表现", "整体状况", "总体状况",
                 # 口语/儿化。老板不会说「最近怎么样」五个标准字，说的是
                 # 「最近咋样」「咋样了」。这些词单独看是泛问词，不能当意图证据
                 # （见 INTENTS 里 overview 的注释），但当「范围」信号够用：
                 # 一旦句子里有外来主题（天气/股票），foreign 那一步先判死了。
                 "咋样", "咋样了", "好点没", "好点了吗")

# --------------------------------------------------------------- 范围判定（二版）
# 一版是「白名单」：句子里必须有 domain_kw 或 SCOPE_PHRASES 才算本店的问题。
# 拿 276 条真实问法一跑，误拒 16.6%——「有什么建议」「优化哪里」「从哪下手」
# 「有什么措施」全被挡在外面，因为它们的关键词（建议/优化/措施）都被当成
# 通用词排掉了。可这些词在零售语境里恰恰就是业务意图。
#
# 二版反过来：默认是业务问题，只有出现**明确的别家主题**才判越界。
# 天气、股票、代码、电影这些词，任何一家店的订单表都不会出现，
# 拿它们当拒答依据比拿「建议」当准入依据可靠得多。
OFFTOPIC_KW = ("天气", "气温", "下雨", "股票", "基金", "汇率", "比特币",
               "写诗", "写一首诗", "诗", "笑话", "故事", "电影", "电视剧", "小说",
               "代码", "编程", "python", "吵架", "翻译", "英语", "日语",
               "简历", "面试", "开会", "会议", "药店", "医院", "挂号",
               "等于几", "等于多少", "旅游", "机票", "酒店", "星座", "运势",
               "论文", "作文", "菜谱", "减肥", "生日", "祝福", "情书", "情诗",
               "唱歌", "写首歌", "游戏", "新闻", "你说呢")

# --------------------------------------------------------------- 实体/指标识别
# 这几张表不参与意图打分，只用来回答一个问题：这句话问的到底是「哪个实体」的
# 「哪个指标」。判据是能不能算出数，而不是句子像哪一类问法——所以
# 「羽绒服的退货率是多少」和「为什么皮衣退货高」会走完全不同的两条路，
# 前者拿该商品的率，后者拿该商品的原因结构。
METRIC_KW = ("退货率", "问题率", "差评率", "退货多少", "多少单", "几单", "占比", "损耗")
MONEY_KW = ("省", "利润", "回本", "投入", "roi", "成本", "赚", "划算", "多赚")
FORECAST_KW = ("预测", "会降", "会涨", "会升", "会不会降", "会不会涨", "明年", "未来",
               "接下来会", "趋势会", "下个月会", "下周会")
LIST_KW = ("列出来", "一条条", "全部", "所有", "清单", "导出", "都给我", "全量", "每一条",
           # 「差评都在说什么」问的是内容本身，给归因占比表答偏了，给原话才叫答。
           "在说什么", "说些什么", "都说了什么", "都有哪些", "写了啥", "都写了",
           "怎么说的")
RANK_KW = ("哪个产品", "哪款产品", "哪个商品", "排名", "哪个sku", "哪个单品",
           "哪款卖", "哪款", "最高的是哪个", "最低的是哪个")
JUDGE_KW = ("严重吗", "严重不", "严不严重", "正常吗", "正常不", "算高", "算不算高",
            "高不高", "有问题吗", "有没有问题", "算不算异常", "异常吗")
PRECISION_KW = ("精确", "小数点", "后几位", "小数位", "四位", "六位")
# 明确指向数据之外的说法。注意不含「上周/本周/这周」——那些档位数据里有。
HARD_PAST_KW = ("去年", "前年", "大前年", "明年", "2023", "2024", "2025", "2027")

_MONTH_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月")


def _wants(ql: str, kws) -> bool:
    return any(k in ql for k in kws)


def _asked_time_text(ql: str) -> str:
    """把用户真正问的那个时段原样取出来，别只取到「去年」两个字。

    先认「YYYY 年 M 月」，再认带语境的短语（去年双十一 优先于 去年），
    最后才退到单词。回答里会把这个词原样回述，取错了就等于换了人家的问题。
    """
    m = _MONTH_RE.search(ql)
    if m:
        return f"{m.group(1)} 年 {int(m.group(2))} 月"
    for k in ("去年双十一", "前年双十一", "今年双十一", "双十一", "双11",
              "去年双12", "双十二", "去年", "前年", "大前年", "明年",
              "上个月", "上月", "下个月", "下月", "下周"):
        if k in ql:
            return k
    for k in HARD_PAST_KW:
        if k in ql:
            return k
    return "这个时段"


def _calendar_window(ql: str, dmax) -> Optional[Tuple[object, object, str]]:
    """把「2026 年 11 月」「上个月」「双十一」落到一个具体日历窗口。

    能落到日历上的说法就返回 (起, 止, 标签)；认不出来返回 None，交给别的分支。
    这里不猜活动起止（双十一只按整月算），宁可口径粗一点也不编造日期。
    """
    m = _MONTH_RE.search(ql)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            start = pd.Timestamp(year=y, month=mo, day=1)
            return start, start + pd.offsets.MonthBegin(1), f"{y} 年 {mo} 月"
        return None
    if "上个月" in ql or "上月" in ql:
        end = pd.Timestamp(year=dmax.year, month=dmax.month, day=1)
        start = end - pd.offsets.MonthBegin(1)
        return start, end, f"{start.year} 年 {start.month} 月"
    if "本月" in ql or "这个月" in ql:
        start = pd.Timestamp(year=dmax.year, month=dmax.month, day=1)
        return start, start + pd.offsets.MonthBegin(1), f"{start.year} 年 {start.month} 月"
    if "双十一" in ql or "双11" in ql:
        if dmax.month < 11:
            return None
        start = pd.Timestamp(year=dmax.year, month=11, day=1)
        return start, start + pd.offsets.MonthBegin(1), f"{start.year} 年 11 月（含双十一）"
    return None


# 行业词 → 档案 key。只用来回答「换行业会怎样」这类比较题，
# 不参与当前数据集的判定——当前是哪个行业，看 profile，不看问句。
INDUSTRY_WORDS = {"服装": "apparel", "鞋包": "apparel", "服饰": "apparel", "衣服": "apparel",
                  "奶茶": "food", "茶饮": "food", "餐饮": "food", "咖啡": "food"}
#: 换行业比较时另一套演示数据放在这，没装就跳过，绝不凭空造数。
DEMO_FILES = {"apparel": "reviews_demo.csv", "food": "reviews_demo_food.csv"}


def _demo_problem_rate(key: str) -> Optional[dict]:
    """读另一个行业的演示集，按它自己的口径算问题率。

    只读表头里的「是否X」标记列，不做归因、不建索引——这里要的只是一个
    能核对的量级，拿来跟当前数据集并排放，并写清两边口径不同。
    """
    fn = DEMO_FILES.get(key)
    if not fn:
        return None
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", fn)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        flag = next((c for c in df.columns if str(c).startswith("是否")), None)
        if not flag:
            return None
        n = int(len(df))
        bad = int((df[flag].astype(str) == "是").sum())
        return {"n": n, "bad": bad, "rate": round(bad / n * 100, 2) if n else 0.0}
    except Exception:  # noqa: BLE001 - 读不出来就当没有，不影响主答
        return None


def _same_slot_window(ql: str, dmin, dmax) -> Optional[Tuple[object, object, str]]:
    """问的年份不在数据里，但「同一个月份位置」在——拿来当同期参照。

    问 2025 年 11 月、数据有 2026 年 11 月：直接按今年同期算，比丢一张
    「各档汇总」有用。月份落在数据覆盖之外就返回 None，交给全档表。
    """
    mo = None
    m = _MONTH_RE.search(ql)
    if m:
        mo = int(m.group(2))
    elif "双十一" in ql or "双11" in ql:
        mo = 11
    if not mo or not (1 <= mo <= 12):
        return None
    # 用数据里最靠近的那个年份，2026 年 3 月这种（数据从 10 月开始）自然落空
    for year in (dmax.year, dmax.year - 1):
        start = pd.Timestamp(year=year, month=mo, day=1)
        end = start + pd.offsets.MonthBegin(1)
        if dmin < end and dmax >= start:
            return start, end, f"{year} 年 {mo} 月"
    return None



# 打招呼、道谢、告别。这些不是业务问题，但也不该当成越界问题冷处理。
CHITCHAT = {
    "greet": ["你好", "您好", "hi", "hello", "在吗", "在么", "嗨", "哈喽",
              "早上好", "上午好", "下午好", "晚上好"],
    "thanks": ["谢谢", "多谢", "感谢", "辛苦了", "麻烦你", "thank"],
    "bye": ["再见", "拜拜", "bye", "晚安"],
    "identity": ["你叫什么", "你是什么", "你是ai", "你是机器人", "你是不是ai",
                 "你用的什么模型", "你是真人", "你有什么用"],
}


def _chitchat_kind(ql: str) -> Optional[str]:
    for kind, kws in CHITCHAT.items():
        if any(k in ql for k in kws):
            return kind
    return None


def _period_key(p: str):
    """P1 < P2 < ... < W7A < W7B。避免「按首次出现排序」把 P1 当成最新周期。"""
    m = re.match(r"^([A-Za-z]*)(\d+)(.*)$", p or "")
    if not m:
        return (9, 0, p or "")
    prefix, num, tail = m.group(1).upper(), int(m.group(2)), m.group(3)
    order = {"P": 0, "W": 1, "": 0}
    return (order.get(prefix, 2), num, tail)


def _sort_periods(ps: List[str]) -> List[str]:
    return sorted(ps, key=_period_key)


# 周期在数据里是代码（P1/P2/W7A），但商家看不懂代码。
# 回答里凡是出现「哪一段数据」，一律换成这个说法；回执里的技术字段仍保留代码，
# 两处都能对得上，调接口和看界面的人才不会各说各的。
PERIOD_CN = {
    "P1": "第1-2周", "P2": "第3-4周", "P3": "第5-6周",
    "W7A": "第7周A组（原话术）", "W7B": "第7周B组（加提示）",
}


def pcn(p) -> str:
    """周期代码转人话。上传的表没有周期字段时，装载层会按周派生 W1/W2…，
    这类通用编号同样要换掉，否则商家会在按钮上看到 W3 这种代号。"""
    s = str(p or "")
    if s in PERIOD_CN:
        return PERIOD_CN[s]
    if s == "ALL":
        return "全部数据"
    m = re.match(r"^W(\d+)$", s)
    if m:
        return f"第{int(m.group(1))}周"
    return s or "当前周期"


def _grams(s: str, n: int = 2) -> set:
    t = re.sub(r"\s+", "", s or "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


# --------------------------------------------------- dataset 意图底下的三种问法
# 「dataset」这一个意图底下其实是三个不同的问题：这些数**从哪来**、**有多少**、
# **按什么口径算的**。原先一概从「数据来源与口径」开头、三节全给一遍，
# 于是「你的数据哪来的」和「多少条数据」拿到逐字相同的回答——体检里
# 「20 个不同问题 → 不同回答」正是被这一对打红的。
# 听懂不等于多写几节：得先答被问到的那一节，其余降为补充。
_DATASET_FOCUS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("source", ("哪来", "哪来的", "从哪", "来源", "爬", "采集", "谁给", "导出",
                "上传", "供应商", "接口")),
    ("caliber", ("口径", "怎么算", "如何算", "怎么统计", "算的", "算出来",
                 "定义", "按什么", "什么标准", "怎么判", "算式")),
    ("scale", ("多少条", "多少单", "几条", "条数", "样本", "数据量", "多少数据",
               "多大", "多不多", "够不够", "有几天", "多少期")),
)


def _dataset_focus(q: str) -> str:
    """这句在问来源、规模，还是口径？命中词最多的一类胜；一个都没命中返回 ''。

    按「命中个数」而不是「先命中就赢」：『上传的样本有多少条』两边都沾，
    但它真正要的是条数（样本 + 多少条 两个词），所以归 scale。
    """
    ql = (q or "").lower()
    best, hit = "", 0
    for name, kws in _DATASET_FOCUS:
        n = sum(1 for k in kws if k in ql)
        if n > hit:
            best, hit = name, n
    return best


class StoreAgent:
    def __init__(self, df: pd.DataFrame, retriever, store_name: Optional[str] = None):
        self.df = df
        self.rag = retriever
        self.profile = industry.active()
        self.store = store_name or f"示例商户 · {self.profile.name}"
        self.periods = _sort_periods([x for x in dict.fromkeys(df["period"].tolist()) if x])
        self.ab_periods = [x for x in self.periods if x.startswith("W7")]
        self.main_periods = [x for x in self.periods if not x.startswith("W7")]
        self.current = self.main_periods[-1] if self.main_periods else (self.periods[-1] if self.periods else "ALL")
        self.baseline = self.main_periods[0] if self.main_periods else self.current
        self.ab = metrics.ab_result(df)

        # 下面三样都跟随行业档案，构造时算一次（档案在会话期内不会变，
        # 变了就是换了数据集，agent 会重建）：
        #   labels       界面用词：退货率 / 差评率，商品 / 菜品
        #   domain_kw    判「这句话是不是在问本店的事」
        #   reason_hints 「为什么太甜这么多」里的「太甜」要能落到某个原因上
        self.labels = self.profile.labels
        self.reason_hints = self._build_reason_hints()
        # 范围判定的词 =  通用零售词 ∪ 档案声明的业务词 ∪ 各原因的高频词。
        # 最后一项很关键：茶饮问「为什么太甜」时，「太甜」不在任何一份静态词表里，
        # 只能从档案的原因词表拿——否则这句话会被判成越界。
        self.domain_kw = sorted(set(DOMAIN_KW)
                                | set(self.profile.domain_kw)
                                | {w for ws in self.reason_hints.values() for w in ws})

    def _build_reason_hints(self) -> Dict[str, List[str]]:
        """从档案词表里挑出「能用来从问句里认出某个原因」的词。

        只留 2 字以上的词：词表里有「沾」「紧」这种单字，放进问句匹配会把
        「今天好紧张」误判成尺码问题。

        上限给到 60 而不是 10，是因为按权重截断会把重要词挤掉——服装的
        「尺码」在 SIZE 里排第 12 位（前面全是「偏小」「小一码」这类更具体的），
        截到 10 个就听不出「尺码的差评原文」问的是哪一类了。词表本身只有
        几十个词，全量匹配的代价可以忽略。
        """
        out: Dict[str, List[str]] = {}
        for code, table in classifier.LEXICON.items():
            words = sorted([w for w in table if isinstance(w, str) and 2 <= len(w) <= 6],
                           key=lambda w: -table[w])[:60]
            if words:
                out[code] = words
        return out

    def _t(self, key: str) -> str:
        """取界面用词。写成方法而不是常量，是因为换行业时 agent 会被重建，
        但即便没重建，档案也是全局的，任何时刻读到的都是当前那一份。"""
        return (self.profile.labels.get(key)
                or self.profile.labels.get("problem") or key)

    # ------------------------------------------------------------------ 实体
    def _resolve_sku(self, q: str) -> Optional[dict]:
        best, best_s = None, 0.0
        for sku, g in self.df.groupby("sku_id"):
            name = str(g["product_name"].iloc[0])
            cat2 = str(g["cat2"].iloc[0])
            target = name + cat2
            ov = len(_grams(q) & _grams(target))
            if not ov:
                continue
            score = ov / max(1, len(_grams(q))) + 0.5 * (cat2 in q)
            if score > best_s:
                best_s = score
                best = {"sku_id": sku, "name": name, "cat2": cat2, "score": round(score, 2)}
        if best and best_s >= 0.20:
            return best
        return None

    def _resolve_reason(self, q: str) -> Optional[str]:
        best, best_hit = None, 0
        for code, kws in self.reason_hints.items():
            hit = sum(1 for k in kws if k in q)
            if hit > best_hit:
                best, best_hit = code, hit
        return best

    def _intent(self, q: str, sku: Optional[dict], reason: Optional[str]) -> Tuple[str, float]:
        ql = (q or "").lower()
        scores: Dict[str, float] = {}
        for name, kws, w in INTENTS:
            hit = sum(1 for k in kws if k.lower() in ql)
            if hit:
                scores[name] = scores.get(name, 0) + hit * w
        if sku or reason:
            scores["why"] = scores.get("why", 0) + 0.8

        # 范围闸门：先确认这句话是不是在问这家店的事，再谈问的是哪一类。
        # 不设这道闸，「今天天气怎么样」会因为「怎么样」命中而走整体概览，
        # 拿退货率去回答天气——宁可说不知道，也不能乱答。
        #
        # 「整体」「情况」这两个词在 GENERIC_KW 里被排除了（它们任何话题都会出现），
        # 结果「整体情况怎么样」这种最自然的问法反而被挡在门外。
        # 这里用短语而不是单词补回来：只有「整体情况」连在一起才算业务信号，
        # 单说「情况」仍然不算——否则「今天天气情况」又会漏进来。
        # 范围闸门（二版）：默认当成业务问题，只有出现明确的外来主题才拒答。
        # 一版是白名单——必须有 domain_kw 才放行，实测 276 条真实问法误拒 16.6%：
        # 「有什么建议」「优化哪里」「从哪下手」这些最自然也最该答的问法，
        # 因为关键词被当成通用词排掉了，全被挡在门外。
        #
        # 反过来做更稳：这些词的集合（建议/优化/措施/方案）在别的场景也会出现，
        # 但「天气、股票、代码、电影」不会出现在任何一张订单评价表里。
        # 所以拿「明确的外来主题」当拒答依据，比拿「业务名词」当准入依据可靠。
        #
        # 另外保留两个正向信号：解析到实体（商品/原因）直接算业务；
        # 命中 SCOPE_PHRASES（整体情况/现在怎么样这类连写短语）也算。
        foreign = any(k in ql for k in OFFTOPIC_KW)
        if foreign:
            # 外来主题优先判死。注意不能只靠「没有业务词」来拒：「附近有药店吗」
            # 里的「店」在 domain_kw 里，不先判外来主题就会被当成本店问题。
            kind = _chitchat_kind(ql)
            return ("chat", 0.9) if kind else ("offtopic", 0.9)
        # 正向信号五个，命中任一即算本店的事：实体、连写短语、意图词、行业名词、
        # 指标名。丢过 domain_kw 一次，「退货率高吗」立刻被判越界——它是纯业务句，
        # 只是没有任何一个意图词命中。这一条不能省。
        # 指标名同理：「这一款出了多少单」「这一杯损耗多少」里一个业务名词都没有
        # （「多少单」不是「单量」，「损耗」不在 domain_kw 里），但既然问的是
        # 退货率/损耗/单量，那必然是在问这家店——指标本身就是范围。
        in_scope = (bool(sku or reason)
                    or any(k in ql for k in SCOPE_PHRASES)
                    or bool(scores)
                    or _wants(ql, METRIC_KW)
                    or any(k in ql for k in self.domain_kw))
        if not in_scope:
            kind = _chitchat_kind(ql)
            return ("chat", 0.9) if kind else ("offtopic", 0.9)

        if not scores:
            return "overview", 0.35
        order = {name: i for i, (name, _, _) in enumerate(INTENTS)}
        best = sorted(scores.items(), key=lambda kv_: (-kv_[1], order.get(kv_[0], 99)))[0][0]
        # 置信度先取，再决定是否改判——改判后的名字可能压根不在 scores 里
        conf = round(scores[best], 2)
        if best == "why" and not (sku or reason):
            # 「为什么退货这么多」这种问法命中了 why 的词，却没落到具体商品或原因，
            # 答不了单品归因，退到整体概览比硬答更诚实
            best, conf = "overview", 0.35
        return best, conf

    # ------------------------------------------------------------------ 数据切片
    def _scope(self, sku_id: Optional[str] = None, period: Optional[str] = None) -> pd.DataFrame:
        d = self.df
        if sku_id:
            d = d[d["sku_id"] == sku_id]
        if period:
            d = d[d["period"] == period]
        return d

    def _sku_rows(self) -> List[dict]:
        cur = self._scope(period=self.current)
        allq = self.df
        rows = []
        for sku, g in cur.groupby("sku_id"):
            ret = g[g["is_return"]]
            overall = allq[allq["sku_id"] == sku]
            rows.append({
                "sku_id": sku, "name": g["product_name"].iloc[0], "cat2": g["cat2"].iloc[0],
                "orders": int(len(g)), "returns": int(len(ret)),
                "rate": round(len(ret) / len(g) * 100, 2) if len(g) else 0,
                "loss": round(float(ret["单均损耗"].sum()), 1),
                "rate_all": round(float(overall["is_return"].mean() * 100), 2),
                "top": ret["归因名称"].value_counts().index[0] if len(ret) else "",
            })
        return sorted(rows, key=lambda r: r["rate"], reverse=True)

    # ------------------------------------------------------------------ 回执
    def _receipt(self, intent: str, tools: List[dict], scope_desc: str,
                 evidence: Optional[list] = None, formula: Optional[list] = None,
                 extra: Optional[dict] = None) -> dict:
        d = {
            "intent": intent,
            "tools": tools,
            "scope": scope_desc,
            "evidence": evidence or [],
            "formula": formula or [],
            "rag": self.rag.info() if self.rag else None,
            "ts": time.strftime("%H:%M:%S"),
        }
        if extra:
            d.update(extra)
        return d

    # ------------------------------------------------------------------ 主入口
    def ask(self, q: str, period: Optional[str] = None,
            mute: Optional[List[str]] = None) -> dict:
        """mute：本账号记忆里「以后别再推 X」的那批原因 code，只影响整改建议。

        为什么从这里进来而不是改所有 handler 的签名：偏好只对「建议」这一条
        回答有语义（别再推物流 = 别再建议我改物流），其余回答照算。
        传参而不是写进 self，是因为 STATE.agent 是跨请求共用的单例——
        把某个人的偏好挂在实例上，下一个请求就会读到上一个人的。
        """
        t0 = time.time()

        # 一句里问了多件事时先拆开各答各的，再拼成一份回复。
        # 放在最前面：拆不出来（绝大多数情况）就直接走原来的单意图路径，
        # 保证常见问法的行为与延迟一字不变。
        plan = self._plan_multi(q)
        if plan:
            return self._ask_multi(plan, period, t0, mute)

        sku = self._resolve_sku(q)
        reason = self._resolve_reason(q)

        # 先算出关键词意图（顺带把「是不是本店的事」判掉），再让实体校验接管。
        # 顺序很重要：路由要知道这句话有没有出界，否则「预测一下明年」这种
        # 不含业务名词的句子会被当成越界，答不到推算那条路上去。
        base_intent, base_conf = self._intent(q, sku, reason)
        routed = self._route(q, sku, reason, period, base_intent)
        if routed:
            intent, conf, handler = routed
        else:
            intent, conf, handler = base_intent, base_conf, self._handler(base_intent)
        if intent == "advice" and mute:
            handler = functools.partial(self._ans_advice, mute=mute)

        try:
            blocks, receipt = handler(q, sku, reason, period)
        except Exception as e:  # noqa: BLE001
            # 任何一条没算出来，都不能把 Python 异常字符串甩给商家看。
            # 退回一句能听懂的话，并把出错位置留在回执里，方便自己排查。
            blocks = [
                h("这条没能算出来"),
                p("问题里的意图我没有把握准确识别，换个说法再问一次通常就好了。"
                  "也可以直接点下面推荐的问题。"),
                note(f"意图 {intent} · 处理异常 {e.__class__.__name__}: {e}"),
            ]
            receipt = self._receipt(intent, [], "降级回答 · 未产出结论")
        receipt["latency_ms"] = int((time.time() - t0) * 1000)
        receipt["intent_confidence"] = conf
        receipt["entities"] = {"sku": sku, "reason": reason}
        return {"blocks": blocks, "receipt": receipt, "intent": intent,
                "suggest": self._suggest(intent, sku, reason)}

    def _route(self, q: str, sku: Optional[dict], reason: Optional[str], period,
               base_intent: Optional[str] = None):
        """实体校验：这句话问的是哪个商品 / 哪个时段 / 哪个指标。

        返回 (意图名, 置信度, 处理函数) 或 None。返回 None 表示「没有特殊实体，
        按原来的关键词意图走」——常规问法的行为与延迟因此完全不变。

        顺序是有讲究的：先判「能不能算」，再判「算哪一类」。
        以前这些句子全落到 overview，同一个模板回答六个不同的问题，
        读者看到的是答非所问，还分不清是没答还是答了别的。
        """
        ql = (q or "").lower()

        # ① 问未来：数据里没有未来，但已实测的降幅可以当基数，算出推算值。
        #    判据是「问句里带预测词、且没点名别家主题」——不能要求句子里必须有
        #    「退货/率」，「下周会降吗」「未来趋势」这类省略说法同样是在问趋势。
        if _wants(ql, FORECAST_KW) and not _wants(ql, OFFTOPIC_KW):
            return "forecast", 0.55, self._ans_forecast

        # ② 明确指向数据之外的说法（去年 / 2024 年 / 明年）。
        #    必须排在日历窗口前面：不然「去年双十一」会被 _calendar_window
        #    映射到数据里那一年的 11 月，答成「今年双十一」，那是偷换问题。
        if _wants(ql, HARD_PAST_KW):
            return "out_of_range", 0.6, self._ans_out_of_range

        # ③ 落在日历上的时段：数据覆盖得到就真按日期算，覆盖不到就用现有档位对照
        win = _calendar_window(ql, self.df["order_time"].max())
        if win:
            start, end = win[0], win[1]
            covered = (self.df["order_time"].min() < end) and (self.df["order_time"].max() >= start)
            if covered:
                return "date_window", 0.6, self._ans_date_window
            return "out_of_range", 0.6, self._ans_out_of_range

        # ④ 要全量清单：给结构 + 每组一条原话，而不是一句「太多了」
        if _wants(ql, LIST_KW) and not sku:
            return "list", 0.55, self._ans_list

        # ⑤ 商品之间比一比
        if not sku and _wants(ql, RANK_KW):
            return "sku_rank", 0.5, self._ans_sku_rank

        # ⑥ 判断题：算不算严重、正不正常
        if not sku and _wants(ql, JUDGE_KW):
            return "judge", 0.5, self._ans_judge

        # ⑦ 跨行业比较：问句里点了另一个行业的名字，并且是在做比较。
        #    只认带「哪个/谁/比/更」的句子——「奶茶店的差评在说什么」不是比较。
        other = [w for w in INDUSTRY_WORDS if w in ql and INDUSTRY_WORDS[w] != self.profile.key]
        # 「哪个行业退货率高」没有点名具体行业，但显然是在问横向比较——
        # 「行业」这个词本身就是比较信号，别让它掉进概览。
        if (other or "行业" in ql) and _wants(ql, ("哪个", "谁", "比", "更", "高还是")):
            return "industry_cmp", 0.55, self._ans_industry_cmp

        # ⑦ 指名了商品，问的是这个商品的率/单量/损耗 —— 这就是单品 KPI 页，
        #    不该拿全店的 43.5% 去回答「羽绒服退货率是多少」。
        #    带钱字的（能省多少钱）让给 finance，别抢它的问题。
        if sku and _wants(ql, METRIC_KW) and not _wants(ql, MONEY_KW):
            return "sku_rate", 0.5, self._ans_sku_rate

        return None

    def _handler(self, intent: str):
        """意图 → 回答函数。ask 与 _ask_multi 共用一张表，避免两边各写一份。"""
        return {
            "capability": self._ans_capability,
            "dataset": self._ans_dataset,
            "ab": self._ans_ab,
            "finance": self._ans_finance,
            "compare": self._ans_compare,
            "advice": self._ans_advice,
            "evidence": self._ans_evidence,
            "why": self._ans_why,
            "overview": self._ans_overview,
            "chat": self._ans_chat,
            "offtopic": self._ans_offtopic,
        }.get(intent) or self._ans_overview

    # -------------------------------------------------------------- 多意图
    def _plan_multi(self, q: str) -> List[dict]:
        """把一句话拆成若干独立问题。拆不出两个不同的意图就返回空。"""
        def has_signal(s: str) -> bool:
            sl = s.lower()
            return any(k in sl for k in self.domain_kw)

        parts = multi.split_clauses(q, has_signal)
        if len(parts) < 2:
            return []

        plan: List[dict] = []
        prev_sku, prev_reason = None, None
        for i, clause in enumerate(parts):
            sku = self._resolve_sku(clause)
            reason = self._resolve_reason(clause)
            # 指代继承：本子句没提商品/原因时，沿用前面最近的。
            # 「皮衣为什么退货高，能省多少钱」——第二问说的是同一件皮衣，
            # 不继承的话它会去算全店，答案正确但答非所问。
            if i > 0:
                sku = sku or prev_sku
                reason = reason or prev_reason
            intent, conf = self._intent(clause, sku, reason)
            if intent in ("chat", "offtopic"):
                # 拆出来的客套话不单独成段，拼回去会让回复更啰嗦
                continue
            plan.append({"clause": clause, "intent": intent, "conf": conf,
                         "sku": sku, "reason": reason})
            prev_sku, prev_reason = sku, reason

        plan = multi.merge_same(plan)
        # 只剩一个问题时必须退回单意图路径：多意图的包装（编号标题、合并回执）
        # 对单个问题只有噪声，而且会让延迟多出一次调度。
        return plan[:multi.MAX_PARTS] if len(plan) >= 2 else []

    def _ask_multi(self, plan: List[dict], period: Optional[str], t0: float,
                   mute: Optional[List[str]] = None) -> dict:
        """逐个模块单独算，再把结果拼成一份带编号的回复。"""
        blocks: List[dict] = []
        tools: List[dict] = []
        parts_meta: List[dict] = []

        for i, item in enumerate(plan, start=1):
            handler = self._handler(item["intent"])
            # 「以后别再推 X」这条偏好必须跟着拆解走一遍：单意图那条路早就接了，
            # 拆解这条路原先漏了——同一句「我该先改哪里」单独问会跳过 X，
            # 后面挂个「另外」再问就又推回 X。同一件事两套行为，商家只会觉得没记住。
            if item["intent"] == "advice" and mute:
                handler = functools.partial(self._ans_advice, mute=mute)
            try:
                # 传子句而不是整句：检索类回答（证据）把 q 直接当 query 用，
                # 整句进去会把「能省多少钱」这些词也塞进检索，反而召回不准。
                b, rc = handler(item["clause"], item["sku"], item["reason"], period)
            except Exception as e:  # noqa: BLE001
                b = [h(f"{i} · 这一问没能算出来"),
                     p(f"「{item['clause'][:20]}」这一步出错了，其余问题不受影响。"),
                     note(f"意图 {item['intent']} · {e.__class__.__name__}: {e}")]
                rc = self._receipt(item["intent"], [], "降级")
            blocks.extend(self._number(blocks=b, no=i))
            tools.extend(rc.get("tools") or [])
            parts_meta.append({"clause": item["clause"], "intent": item["intent"],
                               "confidence": item["conf"],
                               "sku": (item["sku"] or {}).get("sku_id") if item["sku"] else None,
                               "reason": item["reason"]})

        receipt = self._receipt("multi", tools,
                                f"拆成 {len(plan)} 个问题分别处理", extra={"parts": parts_meta})
        receipt["latency_ms"] = int((time.time() - t0) * 1000)
        receipt["intent_confidence"] = min(item["conf"] for item in plan)
        receipt["entities"] = {"sku": plan[0]["sku"], "reason": plan[0]["reason"]}
        first = plan[0]
        return {"blocks": blocks, "receipt": receipt, "intent": "multi",
                "suggest": self._suggest(first["intent"], first["sku"], first["reason"])}

    def _number(self, blocks: List[dict], no: int) -> List[dict]:
        """把模块的第一个标题改成「序号 · 原标题」，让回复读起来是分块的。

        只改第一个 h：后面的标题是模块内部的层次，不该一起编号。
        没有标题时插一个，避免两个模块的段落糊在一起分不清。
        """
        out = list(blocks)
        for i, b in enumerate(out):
            if b.get("t") == "h":
                out[i] = {"t": "h", "v": f"{no} · {b.get('v', '')}"}
                return out
        return [h(f"{no} · 第 {no} 问")] + out

    def _suggest(self, intent: str, sku, reason) -> List[str]:
        # 推荐问法整包跟着档案走：服装问「为什么皮衣退货高」，茶饮问
        # 「为什么差评里太甜最多」。写死一套的话，奶茶店点开就是别人的问题。
        base = list(self.profile.samples) or [
            f"为什么这款{self._t('problem')}高？", "主因是怎么变的？",
            "能省多少钱？", "我现在该改哪里？",
        ]
        if intent in ("chat", "offtopic"):
            return base[:4]
        if sku:
            base.insert(0, f"{sku['cat2']}的{self._t('problem')}原文给我看几条")
        if intent == "finance":
            base = [f"{self._t('problem_rate')}降 3 个点能多赚多少？",
                    "整改动作怎么落地？", "回本要多久？"]
        return base[:4]

    # ------------------------------------------------------------------ 行级详情
    def detail(self, kind: str, code: str = "", subtype: str = "",
               period: Optional[str] = None) -> dict:
        """
        点表格某一行时，右侧回执栏拉的东西。

        和对话回答同源：同一份 metrics / 同一次检索 / 同一个建议库，
        所以点开看到的数字一定和表格里的对得上，不存在两套口径。
        """
        per = period or self.current
        if kind == "subtype":
            return self._detail_subtype(code, subtype, per)
        return self._detail_reason(code, per)

    def _detail_reason(self, code: str, per: str) -> dict:
        row = next((r for r in metrics.attribution(self.df, per) if r["code"] == code), None)
        name = classifier.REASON_DEFS.get(code, {}).get("name", code)
        if not row:
            return {"title": name, "blocks": [p(f"{pcn(per)}没有归到「{name}」的{self._t('problem_orders')}。")]}

        base = next((r for r in metrics.attribution(self.df, self.baseline)
                     if r["code"] == code), None)
        delta = f"{row['share'] - base['share']:+.1f} pt" if base else "—"

        blocks = [
            h(f"{name} · {pcn(per)}"),
            chips([
                (self._t("problem_orders"), f"{row['count']} 单", "slate"),
                (f"占{self._t('problem')}总数", PCT(row["share"]), "amber"),
                ("损耗", MONEY(row["loss"]), "rose"),
                ("平均置信度", f"{row['avg_conf']:.2f}", "teal"),
            ]),
            p(f"相对基线 {pcn(self.baseline)}占比 {PCT(base['share']) if base else '—'}，"
              f"变化 {delta}。"),
        ]

        subs = metrics.subtype_split(self.df, per, label=code)[:4]
        if subs:
            blocks.append(h("拆到子维度"))
            blocks.append(table(
                ["子维度", "单数", "占该原因比"],
                [[x["subtype"], str(x["count"]), PCT(x["share_in_label"])] for x in subs],
            ))

        hits = self.rag.search(f"{name} {self._t('problem')}", topk=3, period=per, label=code) if self.rag else []
        if hits:
            blocks.append(h("买家原话（检索召回）"))
            for hh in hits[:3]:
                blocks.append(quote(hh["review"], f"置信度 {hh['confidence']:.2f} · "
                                                  + _chan_text(hh)))

        ad = advice_mod.for_reason(code, self.ab, subs[0] if subs else None)
        blocks.append(h("整改动作"))
        blocks.append(p(ad["title"]))
        blocks.append(ul([f"{a['act']}（{a['where']}）" for a in ad["actions"]]))
        blocks.append(quote(ad["actions"][0]["script"], "可直接念的话术"))
        eff = ad.get("effect") or {}
        if eff.get("basis") == "measured":
            blocks.append(note(f"效果依据（本店实测）：{eff.get('note')}"))
        elif eff.get("basis") == "external":
            blocks.append(note(f"效果依据（外部参照）：{eff.get('note')}"))
        else:
            blocks.append(note("效果依据：该类未做过对照实验，不给预估数字，标「待验证」。"))
        blocks.append(note(f"落地成本：{ad['cost']} · 责任人：{ad['owner']}"))
        return {"title": f"{name} · {pcn(per)}", "blocks": blocks,
                "meta": {"kind": "reason", "code": code, "period": per}}

    def _detail_subtype(self, code: str, subtype: str, per: str) -> dict:
        name = classifier.REASON_DEFS.get(code, {}).get("name", code)
        scope = self.df[(self.df["period"] == per) & self.df["is_return"]
                        & (self.df["归因"] == code) & (self.df["归因子类"] == subtype)]
        if scope.empty:
            return {"title": f"{name} · {subtype}",
                    "blocks": [p(f"{pcn(per)}没有落在这个子维度的{self._t('problem_orders')}。")]}

        loss = float(scope["单均损耗"].sum())
        blocks = [
            h(f"{subtype}"),
            p(f"归属主因：{name} · {pcn(per)}"),
            chips([
                ("单数", f"{len(scope)} 单", "amber"),
                ("单均损耗", f"{loss / len(scope):.1f} 元", "slate"),
                ("损耗合计", MONEY(loss), "rose"),
                ("平均置信度", f"{scope['置信度'].mean():.2f}", "teal"),
            ]),
        ]
        top = scope.nlargest(3, "置信度")
        blocks.append(h("这几单的原话"))
        for _, r in top.iterrows():
            blocks.append(quote(str(r["review"]), f"{r['product_name']} · 置信度 {r['置信度']:.2f}"))
        blocks.append(h("画像"))
        blocks.append(kv([
            (f"涉及{self._t('item')}", f"{scope['sku_id'].nunique()} 个{self._t('item_unit')}"),
            (f"主要{self._t('item')}", str(scope["product_name"].value_counts().index[0])),
            (self._t("carrier"), str(scope["vendor"].value_counts().index[0]) if scope["vendor"].any() else "—"),
            ("带图比例", PCT(float(scope["has_image"].astype(str).isin(["是", "1", "True"]).mean() * 100))),
        ]))
        return {"title": f"{subtype}", "blocks": blocks,
                "meta": {"kind": "subtype", "code": code, "subtype": subtype, "period": per}}

    # ------------------------------------------------------------------ 各意图
    def _conf_note(self, scope: pd.DataFrame, what: str = "") -> dict:
        """样本量 + 置信度。归因回答的最后一行，也是被问得最多的一行。

        一个占比如果没有样本量，读者无法判断它有多硬：43.5% 由 749 单算出来、
        和由 12 单算出来，是完全不同的两件事。置信度同理——它是规则命中强度
        归一化后的值（上限 0.95，见 classifier），不是概率，但它能回答
        「这条结论里有多少单是勉强归进去的」。
        低于 0.5 的那批单独点名：那正是需要人工抽检的样本。
        """
        if "is_return" in scope.columns:
            scope = scope[scope["is_return"]]
        n = int(len(scope))
        head = f"{what} · 样本量 {n} 单" if what else f"样本量 {n} 单"
        if not n:
            return note(f"{head}，这一档没有可归因的记录。")
        if "置信度" not in scope.columns:
            return note(f"{head} · 这份数据没有置信度列，不做可信度判断。")
        conf = pd.to_numeric(scope["置信度"], errors="coerce").fillna(0.0)
        low = int((conf < 0.5).sum())
        tail = (f" · 低于 0.5 的 {low} 条（{low / n * 100:.1f}%），"
                f"属勉强归入，建议抽检原话" if low else " · 无低置信样本")
        return note(f"{head} · 平均置信度 {conf.mean():.2f}{tail}")

    def _ans_overview(self, q, sku, reason, period):
        per = period or self.current
        k = metrics.kpi(self.df, per, compare_to=self.baseline if per != self.baseline else None)
        attr = metrics.attribution(self.df, per)
        top = attr[0] if attr else None
        blocks = [
            h(f"{pcn(per)}{self._t('problem')}诊断"),
            chips([
                (self._t("problem_rate"), PCT(k["return_rate"]), "amber"),
                (self._t("problem_orders"), f"{k['returns']} 单", "slate"),
                ("预估利润损耗", MONEY(k["loss"]), "rose"),
                (self._t("loss"), f"{k['loss_per_return']:.1f} 元", "teal"),
            ]),
            p(f"本期共 {k['orders']} 单，{self._t('problem')} {k['returns']} 单。"
              + (f"相比 {pcn(self.baseline)}{self._t('problem_rate')} "
                 f"{PCT(k['compare']['return_rate'])}，"
                 f"变化 {k['compare']['delta_pt']:+.2f} 个百分点。" if k.get("compare") else "")),
        ]
        if attr:
            blocks.append(h(f"{self._t('reason')}归因"))
            body, items = _attr_rows(attr, 5)
            blocks.append(table(
                ["原因", self._t("problem_orders"), f"占{self._t('problem')}比", "损耗"],
                body, items=items))
            blocks.append(p(f"最大头是「{top['name']}」，占 {PCT(top['share'])}，"
                            f"贡献损耗 {MONEY(top['loss'])}。"))
            # 比例后面必须跟样本量：43.5% 这个数，是 749 单算出来的还是 12 单算出来的，
            # 决定它能不能拿来下动作。
            blocks.append(self._conf_note(self.df[self.df["period"] == per], "本期"))
        tools = [{"name": "metrics.kpi", "detail": f"period={per}", "rows": k["orders"]},
                 {"name": "metrics.attribution", "detail": f"groupby=归因, period={per}", "rows": k["returns"]}]
        return blocks, self._receipt("overview", tools, f"{pcn(per)}全部订单 {k['orders']} 单",
                                    formula=[f"{self._t('problem_rate')} = "
                                             f"{self._t('problem_orders')} ÷ 总订单",
                                             "损耗 = Σ(退回运费+包装+折价+客服)"])

    # ------------------------------------------------- 实体校验后的分支回答
    # 这一组回答的共同点：每一条都只答一种问法。宁可多写几个函数，
    # 也不要一个模板套六个问题——那样读者看到的是「问了 A、答了 B」。

    def _ans_sku_rate(self, q, sku, reason, period):
        """某个商品的率/单量/损耗。和 why 的区别：why 答「为什么」，
        这里答「多少」——同一个商品的同一个数，两种问法各给各的。"""
        per = period or self.current
        sub = self.df[self.df["sku_id"] == sku["sku_id"]]
        k = metrics.kpi(sub, per)
        store = metrics.kpi(self.df, per)
        attr = metrics.attribution(sub, per)
        top = attr[0] if attr else None
        delta = round(k["return_rate"] - store["return_rate"], 2)
        rows = self._sku_rows()
        pos = next((i + 1 for i, r in enumerate(rows) if r["sku_id"] == sku["sku_id"]), None)

        blocks = [
            h(f"{sku['name']} · {pcn(per)}{self._t('problem_rate')}"),
            chips([
                (f"该{self._t('item')}{self._t('problem_rate')}", PCT(k["return_rate"]), "amber"),
                ("店铺均值", PCT(store["return_rate"]), "slate"),
                ("高出" if delta >= 0 else "低于", f"{abs(delta):.2f} pt", "rose"),
                (self._t("problem_orders"), f"{k['returns']} / {k['orders']}", "teal"),
            ]),
            p(f"{pcn(per)}这个{self._t('item_unit')}出了 {k['orders']} 单，"
              f"{self._t('problem')} {k['returns']} 单，损耗 {MONEY(k['loss'])}。"
              f"比店铺均值{'高' if delta >= 0 else '低'} {abs(delta):.2f} 个百分点"
              + (f"，在 {len(rows)} 个{self._t('item_unit')}里"
                 f"{'排第 ' + str(pos) if delta >= 0 else '排第 ' + str(pos)}。" if pos else "。")),
        ]
        if attr:
            blocks.append(h(f"它的{self._t('reason')}构成"))
            body, items = _attr_rows(attr, 5)
            blocks.append(table(
                ["原因", self._t("problem_orders"), f"占该{self._t('item')}比", "损耗"],
                body, items=items))
            blocks.append(p(f"最大头是「{top['name']}」，占它{self._t('problem')}的 "
                            f"{PCT(top['share'])}。要问原因怎么来的，接着问"
                            f"「为什么{sku['cat2']}{self._t('problem')}高」。"))
            blocks.append(self._conf_note(sub, f"「{sku['name']}」"))
        if _wants((q or "").lower(), PRECISION_KW):
            blocks.append(note(f"精确值：{k['returns']} ÷ {k['orders']} = "
                               f"{k['returns'] / k['orders'] * 100:.4f}%；"
                               f"店铺均值 {store['returns']} ÷ {store['orders']} = "
                               f"{store['returns'] / store['orders'] * 100:.4f}%。"))
        tools = [{"name": "metrics.kpi", "detail": f"sku={sku['sku_id']}, period={per}",
                  "rows": k["orders"]},
                 {"name": "metrics.attribution", "detail": f"sku={sku['sku_id']}, period={per}",
                  "rows": k["returns"]}]
        return blocks, self._receipt(
            "sku_rate", tools, f"{sku['name']} · {pcn(per)} {k['orders']} 单",
            formula=[f"该{self._t('item')}{self._t('problem_rate')} = 该{self._t('item')}"
                     f"{self._t('problem_orders')} ÷ 该{self._t('item')}订单",
                     f"高出 = 该{self._t('item')}率 − 店铺均值"])

    def _ans_date_window(self, q, sku, reason, period):
        """问的是某个月，而且数据覆盖得到——直接按日历过滤算，不看档位。"""
        dmax = self.df["order_time"].max()
        start, end, label = _calendar_window((q or "").lower(), dmax)
        return self._answer_window(start, end, label, sku)

    def _answer_window(self, start, end, label, sku):
        """给一个日历窗口算出完整一页：KPI + 环比 + 原因构成。两个调用方共用。"""
        scope = self.df[(self.df["order_time"] >= start) & (self.df["order_time"] < end)]
        if sku:
            scope = scope[scope["sku_id"] == sku["sku_id"]]
        k = metrics.kpi(scope)
        attr = metrics.attribution(scope)

        # 同长度的前一个窗口做环比，这样「这个月怎么样」有参照物
        span = end - start
        prev = self.df[(self.df["order_time"] >= start - span)
                       & (self.df["order_time"] < start)]
        if sku:
            prev = prev[prev["sku_id"] == sku["sku_id"]]
        pk = metrics.kpi(prev)

        who = sku["name"] + " · " if sku else ""
        blocks = [
            h(f"{who}{label} {self._t('problem')}诊断（按日期统计）"),
            chips([
                (self._t("problem_rate"), PCT(k["return_rate"]), "amber"),
                (self._t("problem_orders"), f"{k['returns']} / {k['orders']}", "slate"),
                ("预估利润损耗", MONEY(k["loss"]), "rose"),
                ("环比上一月", f"{k['return_rate'] - pk['return_rate']:+.2f} pt", "teal"),
            ]),
            p(f"{label}共 {k['orders']} 单，{self._t('problem')} {k['returns']} 单，"
              f"损耗 {MONEY(k['loss'])}。上一月同期 {pk['orders']} 单、"
              f"{self._t('problem')} {pk['returns']} 单、{PCT(pk['return_rate'])}，"
              f"变化 {k['return_rate'] - pk['return_rate']:+.2f} 个百分点。"),
        ]
        if attr:
            top = attr[0]
            blocks.append(h(f"{self._t('reason')}构成"))
            blocks.append(table(
                ["原因", self._t("problem_orders"), f"占{self._t('problem')}比", "损耗"],
                [[r["name"], str(r["count"]), PCT(r["share"]), MONEY(r["loss"])]
                 for r in attr[:5]],
                items=[{"kind": "reason", "code": r["code"]} for r in attr[:5]],
            ))
            blocks.append(p(f"最大头是「{top['name']}」，占 {PCT(top['share'])}。"))
        if not k["orders"]:
            blocks.append(note(f"{label}在数据里没有任何订单，所以上面全是 0——"
                               f"不是没有{self._t('problem')}，是这一段时间没做生意。"))
        tools = [{"name": "metrics.kpi", "detail": f"按 order_time ∈ [{start.date()}, {end.date()})",
                  "rows": k["orders"]},
                 {"name": "metrics.attribution", "detail": f"groupby=归因, {label}",
                  "rows": k["returns"]}]
        return blocks, self._receipt(
            "date_window", tools, f"{label} · {k['orders']} 单",
            formula=[f"{self._t('problem_rate')} = {self._t('problem_orders')} ÷ 该月订单",
                     "环比 = 本月率 − 上一月率"])

    def _ans_out_of_range(self, q, sku, reason, period):
        """问的时段数据里没有：把现有每一档的实测值摊开，并指出最接近的一档。
        不编造那一年的数字，但也不让用户面对一句「查不到」就没了下文。"""
        ql = (q or "").lower()
        dmin, dmax = self.df["order_time"].min(), self.df["order_time"].max()
        asked = _asked_time_text(ql)

        # 同月同期：问 2025 年 11 月、表里有 2026 年 11 月，就按今年同期算，
        # 而不是丢一张全档汇总——那对「双十一怎么样」等于没答。
        slot = _same_slot_window(ql, dmin, dmax)
        if slot:
            s0, s1, slab = slot
            blocks, rc = self._answer_window(s0, s1, f"{slab}（与「{asked}」同月同期）", sku)
            blocks.insert(0, note(f"「{asked}」这一档不在这张表里。数据里最近的一个同月是 "
                                  f"{slab}，下面全按这个同期算——不是那一年的数，"
                                  f"是同一个月份位置的实测值。"))
            rc["intent"] = "out_of_range"
            return blocks, rc

        rows = []
        for code in self.periods:
            sub = self.df[self.df["period"] == code]
            if sku:
                sub = sub[sub["sku_id"] == sku["sku_id"]]
            kk = metrics.kpi(sub)
            rows.append([pcn(code), PCT(kk["return_rate"]), f"{kk['returns']} 单",
                         MONEY(kk["loss"])])

        # 最接近的一档：问过去就取最早一档，问未来就取最新一档
        future = any(k in ql for k in ("明年", "下个月", "下周", "2027"))
        nearest = self.periods[-1] if future else self.periods[0]
        sub = self.df[self.df["period"] == nearest]
        if sku:
            sub = sub[sub["sku_id"] == sku["sku_id"]]
        nk = metrics.kpi(sub)

        who = sku["name"] + " · " if sku else ""
        blocks = [
            h(f"{who}各档{self._t('problem_rate')}实测（数据覆盖 {dmin:%Y-%m-%d} ~ {dmax:%Y-%m-%d}）"),
            p(f"你要的「{asked}」不在这张表的时间里，编一个数字出来没有意义。"
              f"数据能说话的是下面 {len(rows)} 档，"
              f"离「{asked}」最近的{'最新' if future else '最早'}一档是 {pcn(nearest)}："
              f"{self._t('problem_rate')} {PCT(nk['return_rate'])}、"
              f"{nk['returns']}/{nk['orders']} 单、损耗 {MONEY(nk['loss'])}。"),
            table(["周期", self._t("problem_rate"), self._t("problem_orders"), "损耗"], rows),
        ]
        cur = metrics.kpi(self.df[self.df["sku_id"] == sku["sku_id"]] if sku else self.df,
                          self.current)
        blocks.append(p(f"如果想把「{asked}」真的算出来，需要把那一期的订单表导进来——"
                        f"当前这份覆盖 {len(self.periods)} 档、{len(self.df)} 单，"
                        f"最新一档 {pcn(self.current)} 是 {PCT(cur['return_rate'])}。"))
        tools = [{"name": "metrics.kpi", "detail": f"period in {self.periods}",
                  "rows": len(self.df)}]
        return blocks, self._receipt(
            "out_of_range", tools, f"{dmin:%Y-%m-%d} ~ {dmax:%Y-%m-%d} 全部 {len(rows)} 档",
            formula=[f"{self._t('problem_rate')} = {self._t('problem_orders')} ÷ 该档总订单"])

    def _ans_list(self, q, sku, reason, period):
        """要全量清单：按原因分组，每组给一条原话，并说明完整清单从哪拿。
        三千条逐条铺在对话里没人读得下去，但「打不开」和「不给」是两回事。"""
        per = period or self.current
        ret = self.df[self.df["is_return"] & (self.df["period"] == per)]
        full = self.df[self.df["is_return"] & (self.df["review"].astype(str).str.len() > 0)]
        groups = []
        for code, g in ret.groupby("归因"):
            name = classifier.REASON_DEFS.get(code, {}).get("name", str(code))
            sample = str(g["review"].iloc[0])
            groups.append({"code": code, "name": name, "n": len(g),
                           "sample": sample[:30] + ("…" if len(sample) > 30 else "")})
        groups.sort(key=lambda x: -x["n"])

        blocks = [
            h(f"{pcn(per)} {len(ret)} 条{self._t('problem')}评价，按{self._t('reason')}分组"),
            p(f"这张表里带评价的{self._t('problem')}单共 {len(full)} 条（跨全部档位），"
              f"本期 {len(ret)} 条。逐条铺开会淹没结论，所以先按原因分组、每组抽一条原话："),
            table([self._t("reason"), "条数", "原话一条"],
                  [[g["name"], str(g["n"]), g["sample"]] for g in groups],
                  items=[{"kind": "reason", "code": g["code"]} for g in groups]),
            p("每组点开能看该原因下的全部原话；要整份清单，用右侧「导出整改单」，"
              "每条带订单号、归因、原话，可以直接发给运营照着改。"),
            note(f"口径：本期 = {pcn(per)}；条数按归因分组，与概览表的占比同源。"),
        ]
        tools = [{"name": "metrics.attribution", "detail": f"groupby=归因, period={per}",
                  "rows": len(ret)},
                 {"name": "rag.search", "detail": "每组取样一条原话", "rows": len(groups)}]
        return blocks, self._receipt("list", tools, f"{pcn(per)} {len(ret)} 条带评价的"
                                     f"{self._t('problem')}单")

    def _ans_sku_rank(self, q, sku, reason, period):
        """商品之间比一比：一张排名表 + 一句谁最高。"""
        rows = self._sku_rows()
        if not rows:
            return [p("当前数据集里没有商品维度，算不出排名。")], \
                self._receipt("sku_rank", [], "无商品")
        store = metrics.kpi(self.df, self.current)
        blocks = [
            h(f"{pcn(self.current)} {len(rows)} 个{self._t('item_unit')}按"
              f"{self._t('problem_rate')}排"),
            table([self._t("item"), self._t("problem_rate"), self._t("problem_orders"),
                   "损耗", "主因"],
                  [[r["name"][:16], PCT(r["rate"]), f"{r['returns']}/{r['orders']}",
                    MONEY(r["loss"]), r["top"]] for r in rows],
                  items=[{"kind": "sku", "code": r["sku_id"]} for r in rows]),
            p(f"最高是「{rows[0]['name']}」{PCT(rows[0]['rate'])}，"
              f"最低是「{rows[-1]['name']}」{PCT(rows[-1]['rate'])}，"
              f"店铺均值 {PCT(store['return_rate'])}。"
              f"{sum(1 for r in rows if r['rate'] >= store['return_rate'])}/{len(rows)} 个"
              f"高于均值——差距最大的是第一名，先把它的主因修掉。"),
        ]
        tools = [{"name": "metrics.kpi", "detail": f"groupby=sku, period={self.current}",
                  "rows": len(rows)}]
        return blocks, self._receipt("sku_rank", tools,
                                     f"{pcn(self.current)} {len(rows)} 个{self._t('item_unit')}")

    def _ans_judge(self, q, sku, reason, period):
        """判断题：算不算高、严不严重。给结论，并把它挂在三个可核对的参照上。"""
        per = period or self.current
        cmp_to = self.baseline if per != self.baseline else None
        k = metrics.kpi(self.df, per, compare_to=cmp_to)
        rows = self._sku_rows()
        rates = sorted(r["rate"] for r in rows) or [k["return_rate"]]
        mid = rates[len(rates) // 2]
        over = sum(1 for r in rows if r["rate"] >= k["return_rate"])
        delta = k.get("compare", {}).get("delta_pt", 0.0)

        verdict = ("偏高，而且不是个别商品拖后腿" if (delta > 0 or over >= len(rows) / 2)
                   else "在正常波动范围内")
        blocks = [
            h(f"{PCT(k['return_rate'])} 算不算高：{verdict}"),
            p(f"当前 {pcn(per)} {self._t('problem_rate')} 是 {PCT(k['return_rate'])}"
              f"（{k['returns']}/{k['orders']} 单）。"
              + (f"比自己的基线 {pcn(cmp_to)} 高 {delta:.2f} 个百分点，" if delta > 0 else
                 (f"比自己的基线 {pcn(cmp_to)} 低 {abs(delta):.2f} 个百分点，" if delta < 0 else ""))
              + f"{over}/{len(rows)} 个{self._t('item_unit')}都高于均值——"
                f"这种分布说明问题在流程里，不在某一个商品上。"),
            table(["参照", "值", "怎么读"],
                  [[f"当前 {pcn(per)}", PCT(k["return_rate"]), "本档实测"],
                   [f"基线 {pcn(cmp_to)}" if cmp_to else "基线",
                    PCT(k["compare"]["return_rate"]) if k.get("compare") else "—",
                    f"{delta:+.2f} pt" if cmp_to else "同档"],
                   [f"{len(rows)} 个{self._t('item_unit')}中位", PCT(mid), "半数在此之上"],
                   ["最高 / 最低商品", f"{PCT(rates[-1])} / {PCT(rates[0])}", "分布跨度"]]),
            note(f"判断只看这张表内部的三个参照（基线、同类中位、分布跨度），"
                 f"不引用外部行业均值——手上没有可核对的行业数据，就不拿它当依据。"),
        ]
        tools = [{"name": "metrics.kpi", "detail": f"period={per}, baseline={cmp_to}",
                  "rows": k["orders"]}]
        return blocks, self._receipt("judge", tools, f"{pcn(per)} 全部 {k['orders']} 单")

    def _ans_forecast(self, q, sku, reason, period):
        """问未来：用已实测的降幅做线性折算，把每一步算式摊开。
        没有实测依据的那部分，明确不给数字，而不是给一个看着专业的估值。"""
        per = period or self.current
        sub = self.df[self.df["sku_id"] == sku["sku_id"]] if sku else self.df
        cmp_to = self.baseline if per != self.baseline else None
        k = metrics.kpi(sub, per, compare_to=cmp_to)
        ab = self.ab

        rows = [[f"当前 {pcn(per)}", PCT(k["return_rate"]), "实测"]]
        if k.get("compare"):
            rows.append([f"基线 {pcn(cmp_to)}", PCT(k["compare"]["return_rate"]),
                         f"环比 {k['compare']['delta_pt']:+.2f} pt（实测）"])
        projected = None
        if ab:
            attr = metrics.attribution(sub, per)
            share = next((r["share"] for r in attr if r["code"] == ab["reason_code"]), 0.0)
            projected = round(k["return_rate"] + ab["delta_pt"] * (share / 100), 2)
            rows += [
                [f"{ab['reason_name']}类实测降幅（组内口径）", f"{ab['delta_pt']:+.2f} pt",
                 "W7A / W7B 实测"],
                [f"该类占{self._t('problem')}", PCT(share), "实测"],
                ["折算到整体", f"{ab['delta_pt'] * share / 100:+.2f} pt", "实测降幅 × 占比"],
                [f"推算下一档", PCT(projected), "推算值，非实测"],
            ]
        blocks = [
            h(f"下一档{self._t('problem_rate')}的推算：{PCT(projected) if projected is not None else '—'}"),
            p(f"起点是 {pcn(per)} 的 {PCT(k['return_rate'])}（{k['returns']}/{k['orders']} 单）。"
              + (f"{ab['reason_name']}那一轮 A/B 里，该类"
                 f"从 {PCT(ab['a']['rate'])} 降到 {PCT(ab['b']['rate'])}，"
                 f"降了 {abs(ab['delta_pt']):.2f} 个百分点；这类占本档{self._t('problem')}的 "
                 f"{PCT(next((r['share'] for r in metrics.attribution(sub, per) if r['code'] == ab['reason_code']), 0))}，"
                 f"折到整体就是 {abs(ab['delta_pt'] * (share / 100)):.2f} 个点。"
                 if ab else "当前数据集没有对照实验，没有可用的实测降幅，所以不推算。")),
            table(["项目", "数值", "依据"], rows),
        ]
        if projected is not None:
            blocks.append(p(f"所以，只要{ab['reason_name']}这一项按已验证的动作改到位、"
                            f"其他条件不变，下一档大致落在 {PCT(projected)} 附近。"
                            f"另外两类主因还没有对照实验，我不给它们编降幅——"
                            f"要做就把它们也跑一轮 A/B。"))
        blocks.append(note("这是按已实测降幅做的线性折算，不是预测模型："
                           "不打折、不外推季节性，也不含执行不到位的情况。"))
        tools = [{"name": "metrics.kpi", "detail": f"period={per}", "rows": k["orders"]},
                 {"name": "metrics.ab_result", "detail": "W7A vs W7B, Wilson CI",
                  "rows": (ab["a"]["n"] + ab["b"]["n"]) if ab else 0}]
        return blocks, self._receipt("forecast", tools, f"{pcn(per)} 基数 + 实测降幅折算")

    def _ans_industry_cmp(self, q, sku, reason, period):
        """跨行业比较：当前数据集给真值，另一个行业取演示集，两边口径分列。

        两边口径本来就不同（服装算退货、茶饮算差评），所以表里专门留一列写清
        各是什么，结论只下「量级差多少」，不下「谁更差」。
        """
        ql = (q or "").lower()
        per = period or self.current
        cur = metrics.kpi(self.df, per)
        cur_label = self._t("problem_rate")
        rows = [[f"{self.profile.name}（当前数据集）", PCT(cur["return_rate"]),
                 f"{cur['returns']}/{cur['orders']}", cur_label]]
        detail = []
        for w in INDUSTRY_WORDS:
            if w not in ql:
                continue
            key = INDUSTRY_WORDS[w]
            if key == self.profile.key:
                continue
            st = _demo_problem_rate(key)
            if not st:
                continue
            try:
                prof = industry.get(key)
            except Exception:  # noqa: BLE001
                continue
            lab = prof.label("problem_rate") if hasattr(prof, "label") else "问题率"
            rows.append([f"{prof.name}（演示集）", PCT(st["rate"]),
                         f"{st['bad']}/{st['n']}", lab])
            detail.append((prof.name, lab, st))

        blocks = [h(f"{' vs '.join(r[0].split('（')[0] for r in rows)}："
                    f"{' / '.join(r[1] for r in rows)}")]
        if len(rows) == 1:
            blocks.append(p(f"当前数据集只有「{self.profile.name}」这一个行业，"
                            f"{pcn(per)}{cur_label} {PCT(cur['return_rate'])}"
                            f"（{cur['returns']}/{cur['orders']} 单）。"
                            f"要跟别的行业比，得先切换行业档案、把那套数据装进来。"))
        else:
            blocks.append(p(f"当前数据集这一行是真值：{self.profile.name} {pcn(per)} "
                            f"{cur_label} {PCT(cur['return_rate'])}"
                            f"（{cur['returns']}/{cur['orders']} 单）。"
                            f"对照那一行取自内置演示集，两边口径不同——"
                            f"一个算{cur_label}、一个算{detail[0][1]}，"
                            f"所以只能看量级差多少，不能当成同一个指标横着比。"))
            blocks.append(table(["行业", "问题率", "问题单 / 总单", "口径"], rows))
            hi = max(rows, key=lambda r: float(r[1].rstrip("%")))
            blocks.append(p(f"按各自口径，{hi[0].split('（')[0]}这边更高：{hi[1]}。"
                            f"注意这不是同口径对比——想直接比，得把两个行业用同一套"
                            f"判定口径各跑一遍。"))
            blocks.append(note("对照行只读演示集的「是否X」标记列算占比，不参与本次归因，"
                               "也不改变当前数据集的任何结论。"))
        tools = [{"name": "metrics.kpi", "detail": f"period={per}", "rows": cur["orders"]}]
        return blocks, self._receipt("industry_cmp", tools,
                                     f"{self.profile.name} · {pcn(per)}，含跨行业参照")

    # ------------------------------------------------------------------ 范围外
    # 这两条不查数据、不调工具，存在的意义是「别硬答」。
    # 一个把天气问题答成退货率的系统，评委问三句就露馅。
    def _ans_chat(self, q, sku, reason, period):
        kind = _chitchat_kind((q or "").lower())
        who = f"「{self.profile.name}」{self._t('problem')}诊断助手"
        if kind == "thanks":
            blocks = [
                h("不客气"),
                p("需要接着看数据随时叫我。这轮的数据都还在，不用重新上传。"),
                ul(list(self.profile.samples)[:3]),
            ]
        elif kind == "bye":
            blocks = [p("好，随时回来。数据和你上传的表都还留着。")]
        elif kind == "identity":
            blocks = [
                h(f"我是{who}"),
                p(f"名字叫智愈。不是通用助手，只做一件事：把你上传的订单评价表变成"
                  f"「哪个{self._t('item')}{self._t('problem')}高、高在哪一条、改哪里最省」"
                  f"这三句话。"),
                p("具体能回答这些："),
                ul(list(self.profile.samples)[:5]),
                note(f"诊断结论只依据你上传的数据表。当前行业档案是「{self.profile.name}」，"
                     f"换成别的行业，原因体系和整改建议整套跟着换，数字不变。"),
            ]
        else:
            blocks = [
                h("你好"),
                p(f"我是{who}。你问什么，我就去查这张表，"
                  f"查到什么说什么；查不到的直接告诉你查不到。"),
                p("常见问法："),
                ul(list(self.profile.samples)[:4]),
            ]
        return blocks, self._receipt("chat", [], "闲聊 · 未调用任何工具")

    def _ans_offtopic(self, q, sku, reason, period):
        n = len(classifier.REASON_ORDER)
        blocks = [
            h("这个问题我答不了"),
            p(f"我只做本店的{self._t('problem')}诊断：读你上传的订单评价表，算清"
              f"{self._t('problem_rate')}和损耗，把每一条归到 {n} 类原因，"
              f"再给出改哪句话、改哪个环节的建议。"
              "天气、股票、写文案、写代码这些我手上没有数据，也不会凭印象编一个答案。"),
            p("如果你要问的是店里的事，换个说法我再试一次。常见问法："),
            ul(list(self.profile.samples)[:4]),
            note("我的回答只依据你上传的数据表；没有数据支撑的问题，我不会给结论。"
                 "也可以直接点输入框里的推荐问题。"),
        ]
        return blocks, self._receipt("offtopic", [], "超出本系统范围 · 未调用任何工具")

    def _ans_why(self, q, sku, reason, period):
        if sku:
            return self._why_product(sku, reason, period)
        if reason:
            return self._why_reason(reason, period)
        return self._ans_overview(q, sku, reason, period)

    def _why_product(self, sku, reason, period):
        per = period or self.current
        g = self._scope(sku["sku_id"], per)
        ret = g[g["is_return"]]
        rate = len(ret) / len(g) * 100 if len(g) else 0
        store_rate = self.df[self.df["period"] == per]["is_return"].mean() * 100
        attr = metrics.attribution(g, per)
        subs = metrics.subtype_split(g, per)
        top = attr[0] if attr else None

        blocks = [
            h(f"「{sku['name']}」为什么{self._t('problem')}高"),
            chips([
                (f"该{self._t('item')}{self._t('problem_rate')}", PCT(rate), "amber"),
                (f"{self._t('store')}均值", PCT(store_rate), "slate"),
                ("高出", f"{rate - store_rate:+.1f} pt", "rose"),
                (self._t("problem_orders"), f"{len(ret)} / {len(g)}", "teal"),
            ]),
            p(f"{pcn(per)}它出了 {len(g)} 单，其中 {len(ret)} 单"
              f"{self._t('problem')}。损耗落在 {MONEY(ret['单均损耗'].sum())}。"),
        ]
        if attr:
            blocks.append(kv([(f"{r['name']}", f"{r['count']} 单 · {PCT(r['share'])}") for r in attr[:4]]))
            blocks.append(p(f"主因是「{top['name']}」，占它{self._t('problem')}"
                            f"的 {PCT(top['share'])}。"))
            # 归因结论的可信度要跟着结论一起给。只报占比不报样本量与置信度，
            # 等于让商家拿一个不知道多硬的比例去做整改动作。
            blocks.append(self._conf_note(g, f"「{sku['name']}」{pcn(per)}"))
        if subs:
            focus = [s for s in subs if top and s["label"] == top["code"]][:3]
            if focus:
                blocks.append(h("拆到子维度"))
                blocks.append(table(
                    ["主因", "子维度", "单数", "占该原因比"],
                    [[s["name"], s["subtype"], str(s["count"]), PCT(s["share_in_label"])] for s in focus],
                    items=[{"kind": "subtype", "code": s["label"], "subtype": s["subtype"]}
                           for s in focus],
                ))
        # 原话必须与主因同类：不传 label 时这里是纯字面检索，会把同商品里
        # 最"撞词"的任意原因顶上来——实测 8 个商品里 4 个的 3 条原话没一条属于主因，
        # 标题写着「买家原话」却指向别的原因，比不给证据更伤信任。
        # 补 label 后一致率 50% → 100%，且 8 个商品仍各自召回满 3 条，没有牺牲样本量。
        ev = self.rag.search(f"{sku['cat2']} {classifier.REASON_DEFS.get(top['code'], {}).get('name', '') if top else ''}",
                             topk=3, sku_id=sku["sku_id"], period=per,
                             label=top["code"] if top else None)
        blocks.append(h("买家原话（检索召回）"))
        for e in ev:
            blocks.append(quote(e["review"], f"{e['label_name']} · 置信度 {e['confidence']} · " + _chan_text(e)))
        ad = advice_mod.for_reason(top["code"], self.ab, subs[0] if subs else None) if top else None
        if ad:
            blocks.append(h("先改这一处"))
            blocks.append(p(f"{ad['title']}。{ad['actions'][0]['script']}"))
            eff = ad.get("effect") or {}
            if eff.get("basis") == "measured":
                blocks.append(note(f"效果依据：{eff.get('note')}"))
            else:
                blocks.append(note("效果依据：该原因未做对照实验，整改效果待验证，不预估数字。"))
        tools = [{"name": "metrics.attribution", "detail": f"sku={sku['sku_id']}, period={per}", "rows": len(ret)},
                 {"name": "metrics.subtype_split", "detail": "groupby=归因子类", "rows": len(subs)},
                 {"name": "rag.search", "detail": f"query={sku['cat2']}, sku={sku['sku_id']}", "rows": len(ev)}]
        return blocks, self._receipt("why", tools, f"{sku['name']} · {pcn(per)} {len(g)} 单",
                                    evidence=ev,
                                    formula=[f"该{self._t('item')}{self._t('problem_rate')} = "
                                             f"该{self._t('item')}{self._t('problem_orders')} ÷ "
                                             f"该{self._t('item')}订单"])

    def _why_reason(self, reason, period):
        per = period or self.current
        k = metrics.kpi(self.df, per)
        attr = metrics.attribution(self.df, per)
        row = next((r for r in attr if r["code"] == reason), None)
        subs = metrics.subtype_split(self.df, per, reason)
        cmp_ = metrics.compare_periods(self.df, self.baseline, per)
        delta = next((r for r in cmp_["rows"] if r["code"] == reason), None)
        ev = self.rag.search(classifier.REASON_DEFS[reason]["name"], topk=3, period=per, label=reason)
        blocks = [h(f"「{classifier.REASON_DEFS[reason]['name']}」为什么这么多")]
        if row:
            blocks.append(chips([
                (f"占{self._t('problem')}比", PCT(row["share"]), "violet"),
                (self._t("problem_orders"), f"{row['count']} 单", "slate"),
                ("损耗", MONEY(row["loss"]), "rose"),
                ("平均置信度", f"{row['avg_conf']:.2f}", "teal"),
                ("较基期", f"{delta['delta_pt']:+.1f} pt" if delta else "—", "amber"),
            ]))
            blocks.append(self._conf_note(
                self.df[(self.df["period"] == per) & (self.df["归因"] == reason)],
                f"这一类{pcn(per)}"))
        if subs:
            blocks.append(h("子维度分布"))
            blocks.append(table(["子维度", "单数", "占该原因比"],
                                [[s["subtype"], str(s["count"]), PCT(s["share_in_label"])] for s in subs[:5]]))
        if ev:
            blocks.append(h("买家原话"))
            for e in ev[:3]:
                blocks.append(quote(e["review"], f"{e['product']} · {e['confidence']}"))
        ad = advice_mod.for_reason(reason, self.ab, subs[0] if subs else None)
        blocks.append(h("整改建议"))
        blocks.append(p(f"{ad['title']}。{ad['why']}"))
        blocks.append(ul([f"{a['act']}：{a['script']}（落地位置：{a['where']}）" for a in ad["actions"]]))
        tools = [{"name": "metrics.attribution", "detail": f"period={per}", "rows": k["returns"]},
                 {"name": "metrics.subtype_split", "detail": f"label={reason}", "rows": len(subs)},
                 {"name": "rag.search", "detail": f"label={reason}", "rows": len(ev)}]
        return blocks, self._receipt("why", tools, f"{pcn(per)} · 该原因 {row['count'] if row else 0} 单",
                                    evidence=ev)

    def _ans_compare(self, q, sku, reason, period):
        a, b = self.baseline, self.current
        cmp_ = metrics.compare_periods(self.df, a, b)
        # 从数据里找结构性变化，而不是凭常识解释
        va = self.df[self.df["period"] == a]["vendor"].value_counts()
        vb = self.df[self.df["period"] == b]["vendor"].value_counts()
        ca = self.df[self.df["period"] == a]["campaign"].value_counts()
        cb = self.df[self.df["period"] == b]["campaign"].value_counts()
        # 类目结构变化用「本期最大的一级类目」来看，而不是写死「服饰」——
        # 换成奶茶店，一级类目是「饮品/小食」，硬编码的那一行永远是 0%。
        top_cat_vc = self.df[self.df["period"] == b]["cat1"].value_counts()
        top_cat = str(top_cat_vc.index[0]) if len(top_cat_vc) else ""
        cat_a = (self.df[(self.df["period"] == a) & (self.df["cat1"] == top_cat)].shape[0]
                 / max(1, len(self.df[self.df["period"] == a])) * 100)
        cat_b = (self.df[(self.df["period"] == b) & (self.df["cat1"] == top_cat)].shape[0]
                 / max(1, len(self.df[self.df["period"] == b])) * 100)
        rate_delta = (cmp_["kpi_to"]["return_rate"] - cmp_["kpi_from"]["return_rate"])

        blocks = [h(f"主因迁移：{pcn(a)} → {pcn(b)}")]
        if cmp_["shifted"]:
            blocks.append(p(f"主因已经从「{cmp_['top_from']['name']}」转向「{cmp_['top_to']['name']}」。"))
        else:
            blocks.append(p(f"两期主因同为「{cmp_['top_to']['name']}」，但内部结构有变化。"))
        head6, rest6 = cmp_["rows"][:6], cmp_["rows"][6:]
        body6 = [[r["name"], PCT(r["a_share"]), PCT(r["b_share"]), f"{r['delta_pt']:+.1f} pt"]
                 for r in head6]
        items6 = [{"kind": "reason", "code": r["code"]} for r in head6]
        if rest6:
            # 同样把账做平：9 类原因只列 6 类时，读者会以为另外 3 类没变化。
            # 其他行的「变化」是两期份额之差，不是各类 delta 相加——
            # 相加会把「一类涨 3 pt、另一类跌 3 pt」错算成 0。
            sa = sum(r["a_share"] for r in rest6)
            sb = sum(r["b_share"] for r in rest6)
            body6.append([f"其他（{len(rest6)} 类）", PCT(sa), PCT(sb),
                          f"{sb - sa:+.1f} pt"])
        blocks.append(table(["原因", pcn(a), pcn(b), "变化"], body6, items6))
        blocks.append(h("为什么变了（从数据里找的结构性变化）"))
        shifts = [
            f"{self._t('carrier')}：{pcn(a)}主力 {va.index[0] if len(va) else '—'} → "
            f"{pcn(b)}主力 {vb.index[0] if len(vb) else '—'}",
            f"场次/活动：{pcn(a)}「{ca.index[0] if len(ca) else '—'}」 → "
            f"{pcn(b)}「{cb.index[0] if len(cb) else '—'}」",
            f"{self._t('problem_rate')}：{PCT(cmp_['kpi_from']['return_rate'])} → "
            f"{PCT(cmp_['kpi_to']['return_rate'])}（{rate_delta:+.2f} pt）",
        ]
        # 只有一个一级类目时（奶茶店常见）这一行永远是 100% → 100%，纯噪声，删掉。
        if self.df["cat1"].nunique() > 1 and top_cat:
            shifts.insert(2, f"「{top_cat}」类目订单占比：{PCT(cat_a)} → {PCT(cat_b)}")
        blocks.append(ul(shifts))
        if cmp_["biggest_drop"] and cmp_["biggest_rise"]:
            blocks.append(p(
                f"降得最狠的是「{cmp_['biggest_drop']['name']}」{cmp_['biggest_drop']['delta_pt']:+.1f} pt，"
                f"涨得最多的是「{cmp_['biggest_rise']['name']}」{cmp_['biggest_rise']['delta_pt']:+.1f} pt。"
                f"一降一升说明问题结构在换，而不是整体好转——"
                f"{self._t('problem_rate')}本身只动了 {rate_delta:+.2f} 个百分点，"
                f"所以动作要落在新冒头的那一类上，别再加固已经压下去的那一类。"
            ))
        tools = [{"name": "metrics.compare_periods", "detail": f"{a} vs {b}", "rows": self.df[self.df["period"].isin([a, b])].shape[0]},
                 {"name": "pandas.groupby", "detail": "vendor / campaign / cat1 结构对比", "rows": 3}]
        return blocks, self._receipt("compare", tools, f"{pcn(a)} 与 {pcn(b)} 两期对比",
                                    formula=["份额变化 = 本期占比 − 基期占比"])

    def _ans_advice(self, q, sku, reason, period, mute=None):
        per = period or self.current
        attr = metrics.attribution(self.df, per)
        muted = [r for r in attr if mute and r["code"] in mute]
        # 全被关掉时不至于交一张空表：照常给全部，但明说「你关掉的那些这里还在」，
        # 否则界面上是一片空白，看起来像系统坏了。
        if muted and len(muted) < len(attr):
            attr = [r for r in attr if r["code"] not in mute]
        elif muted:
            muted = []
        ranked = advice_mod.rank_by_impact(attr, limit=3)
        blocks = [h("按「省多少钱」排的整改优先级")]
        blocks.append(note(f"排序口径：该原因占{self._t('problem')}比 × 该原因损耗，"
                           f"而不是占比最大者优先。"))
        if muted:
            # 记忆生效的地方。不写这一行，商家会以为系统漏了一类；
            # 写清「按你交代跳过」，下次想改也知道去哪改。
            blocks.append(note("按你之前交代的，这次不再推荐："
                               + "、".join(r["name"] for r in muted)
                               + "（要恢复就在「记忆」页签删掉那一条）"))
        for i, r in enumerate(ranked, 1):
            ad = advice_mod.for_reason(r["code"], self.ab)
            blocks.append(h(f"{i}. {r['name']}（可回收损耗 {MONEY(r['impact'])}，占全部损耗 {PCT(r['impact_share'])}）"))
            blocks.append(p(f"{ad['title']}。{ad['why']}"))
            blocks.append(ul([f"{a['act']}：{a['script']}" for a in ad["actions"][:3]]))
            eff = ad.get("effect") or {}
            if eff.get("basis") == "measured":
                blocks.append(note(f"效果依据（本店实测）：{eff.get('note')}"))
            elif eff.get("basis") == "external":
                blocks.append(note(f"效果依据（外部参照）：{eff.get('note')}"))
            else:
                blocks.append(note("效果依据：未做对照实验，此处不给预估数字。"))
            blocks.append(note(f"投入：{ad['cost']} · 责任：{ad['owner']}"))
        tools = [{"name": "advice.rank_by_impact", "detail": "share × loss", "rows": len(ranked)}]
        return blocks, self._receipt("advice", tools, f"{pcn(per)} · 前 3 项原因")

    def _ans_finance(self, q, sku, reason, period):
        per = period or self.current
        delta = abs(self.ab["delta_pt"]) if self.ab else 3.0
        fin = metrics.finance_model(self.df, per, delta)
        verdict = metrics.business_verdict(fin, self.ab)
        blocks = [h("利润修复测算（财务闭环）")]
        if self.ab:
            blocks.append(note(f"测算基于本店「{self.ab['label']}」的实测降幅 {delta:.1f} pt，"
                               f"没有实验支撑的部分不纳入。"))
        else:
            blocks.append(note(f"本店没有对照实验，降幅按 {delta:.1f} pt 的保守假设测算，"
                               f"属于情景推演而不是实测结论。"))
        blocks.append(chips([
            (f"基线{self._t('problem_rate')}", PCT(fin["baseline_rate"]), "amber"),
            (f"目标{self._t('problem_rate')}", PCT(fin["target_rate"]), "teal"),
            ("月节省", MONEY(fin["monthly_saving"]), "rose"),
            ("月净收益", MONEY(fin["monthly_net"]), "violet"),
        ]))
        blocks.append(h("节省从哪来"))
        blocks.append(table(
            ["成本项", "单笔均值", "月节省"],
            [[n, f"{fin['unit_cost'][f]:.2f} 元", MONEY(fin["saving_detail"][f])]
             for f, n, _ in metrics.cost_fields()]
            + [["合计", f"{fin['unit_cost']['total']:.2f} 元", MONEY(fin["monthly_saving"])]],
        ))
        blocks.append(kv([
            (f"月减少{self._t('problem_orders')}", f"{fin['saved_returns']:.0f} 单"),
            ("一次性投入", MONEY(fin["invest_onetime"])),
            ("月运营投入", MONEY(fin["invest_monthly"])),
            ("回本周期", f"{fin['payback_months']} 个月" if fin["payback_months"] else "无法回本"),
            ("净利率提升", f"{fin['net_margin_gain_pt']} 个百分点"),
        ]))
        blocks.append(h(f"商业价值判断：{verdict['level']}"))
        blocks.append(p(verdict["text"]))
        blocks.append(ul([f"{c['item']} → {'通过' if c['pass'] else '未通过'}（{c['detail']}）" for c in verdict["checks"]]))
        tools = [{"name": "metrics.finance_model", "detail": f"period={per}, delta={delta:.2f}pt", "rows": 1},
                 {"name": "metrics.business_verdict", "detail": "4 项校验", "rows": 4}]
        return blocks, self._receipt("finance", tools, f"{pcn(per)}基线 + 月度折算",
                                    formula=fin["formula"], extra={"finance": fin, "verdict": verdict})

    def _ans_ab(self, q, sku, reason, period):
        if not self.ab:
            return [p(f"当前数据集里没有可用的对照实验（需要周期含 W7A / W7B 两组，"
                      f"且当前行业档案声明了实验针对的原因）。")], \
                   self._receipt("ab", [], "无")
        ab = self.ab
        reason_name = ab.get("reason_name") or self._t("reason")
        # 区间不重叠才敢说「不是噪声」。重叠时说明样本还不够，结论必须留活口，
        # 不然一个 200 单的实验会被说成铁证。
        lo_b, hi_b = ab["b"]["ci"]
        lo_a, hi_a = ab["a"]["ci"]
        separated = hi_b < lo_a or hi_a < lo_b
        blocks = [h(ab["label"])]
        blocks.append(p(f"假设：{ab['hypothesis']}"))
        blocks.append(table(
            ["分组", "订单", f"{reason_name}类{self._t('problem_orders')}",
             f"该类{self._t('problem_rate')}", "95% 区间"],
            [["A 组（原方案）", str(ab["a"]["n"]), str(ab["a"]["k"]), PCT(ab["a"]["rate"]),
              f"{lo_a}% ~ {hi_a}%"],
             ["B 组（改进后）", str(ab["b"]["n"]), str(ab["b"]["k"]), PCT(ab["b"]["rate"]),
              f"{lo_b}% ~ {hi_b}%"]],
        ))
        blocks.append(p(f"B 组比 A 组{'低' if ab['delta_pt'] < 0 else '高'} "
                        f"{abs(ab['delta_pt'])} 个百分点，两组各 {ab['a']['n']} / {ab['b']['n']} 单。"
                        + ("两组的 95% 区间不重叠，这个差额不是抽样波动。"
                           if separated else
                           "但两组 95% 区间有重叠，样本量还不足以断言差值稳定——"
                           "可以再跑两周，或者把结论当方向而不是结论用。")))
        blocks.append(note(f"口径：该原因{self._t('problem_orders')} ÷ 该组总订单，"
                           f"分母用总订单而非{self._t('problem_orders')}，"
                           f"避免「总量下降」把份额变化掩盖掉。区间用 Wilson 法。"))
        tools = [{"name": "metrics.ab_result", "detail": "W7A vs W7B, Wilson CI",
                  "rows": ab["a"]["n"] + ab["b"]["n"]}]
        return blocks, self._receipt("ab", tools, "A/B 两组对比", extra={"ab": ab})

    def _ans_evidence(self, q, sku, reason, period):
        query = q
        hits = self.rag.search(query, topk=6,
                               sku_id=sku["sku_id"] if sku else None,
                               period=period or self.current,
                               label=reason)
        blocks = [h("检索证据")]
        # 口径不复述硬编码的文案：检索配置真改了，这里跟着改，不会图和说明对不上
        info = self.rag.info() if self.rag else {}
        chan = "BM25" if not info.get("dense") else f"BM25 + {info['dense']}"
        blocks.append(note(
            f"检索：{chan}，{info.get('fusion', 'RRF')}；"
            f"按原因词表扩展查询、头部再按字串覆盖度重排。命中 {len(hits)} 条。"))
        if not hits:
            blocks.append(p("这个条件下没有召回结果，可以换个说法，或者放开周期限制。"))
        for e in hits:
            dup = f" · 同句式 {e['dup']} 条" if e.get("dup", 1) > 1 else ""
            sp = e["rank"]["sparse"]
            dn = e["rank"].get("dense")
            where = f"BM25 #{'—' if sp is None else sp}"
            if dn is not None:
                where += f" / 向量 #{dn}"
            blocks.append(quote(e["review"],
                                f"{e['product']} · {e['period']} · {e['label_name']}({e['subtype']}) · "
                                f"{where}{dup}"))
        tools = [{"name": "rag.search", "detail": f"query={query[:18]}", "rows": len(hits)}]
        return blocks, self._receipt("evidence", tools, f"{period or self.current} 期", evidence=hits)

    def _ans_dataset(self, q, sku, reason, period):
        rep = getattr(self, "report", None) or {}
        ind = rep.get("industry") or {}
        n_reason = len(classifier.REASON_ORDER)
        # 这三个数在四条分支里都要用，先归一化：report 可能是空 dict（老库没存 report），
        # 也可能 return_rate 是 None（少于 2 行时算不出来），直接用会在格式化处炸。
        rows_n = int(rep.get("rows") or len(self.df))
        rets_n = int(rep.get("returns") if rep.get("returns") is not None
                     else int(self.df["is_return"].sum()) if "is_return" in self.df else 0)
        rate = rep.get("return_rate")
        if not isinstance(rate, (int, float)):
            rate = (rets_n / rows_n * 100) if rows_n else 0.0
        src = rep.get("source") or "—"
        n_item = int(rep.get("products") if rep.get("products") is not None
                     else (self.df["sku_id"].nunique() if "sku_id" in self.df else 0))
        per_txt = "、".join(pcn(x) for x in self.periods) or "—"
        is_demo = bool(rep.get("is_demo")) or str(src).startswith("内置演示集")
        focus = _dataset_focus(q)
        blocks: List[dict] = []

        if focus == "source":
            # 问的是「哪来的」，就先把来源说死，规模降成一句补充。
            blocks.append(h("这些数从哪来"))
            if is_demo:
                blocks.append(p(f"现在库里这份是{src}，不是你上传的经营数据。"
                                "它跟着行业档案走：换个行业，这份演示集一起换，"
                                "把整条分析链路先跑通；你上传自己的表之后，它就退场了。"))
            else:
                blocks.append(p(f"来自你自己上传的表：{src}。Agent 不去外部爬数据、"
                                "不连第三方接口、不补造样本——这份回答里的每个数字都只从"
                                "这张表算出来，换一张表，数字跟着换。"))
            mapping = rep.get("matched_columns") or {}
            col_txt = "、".join(f"{v} → {k}" for k, v in list(mapping.items())[:8]) \
                if isinstance(mapping, dict) and mapping else "—"
            if isinstance(mapping, dict) and len(mapping) > 8:
                col_txt += f"（共 {len(mapping)} 列）"
            raw_n = int(rep.get("rows_raw") or rows_n)
            blocks.append(kv([
                ("来源", src),
                ("读进来", f"{raw_n:,} 行 → 清洗后 {rows_n:,} 条"
                          + ("（去掉了表头/空行/重复行）" if raw_n != rows_n else "")),
                ("认出的列", col_txt),
                ("缺的列", "、".join(str(x) for x in (rep.get("missing_columns") or [])) or "无"),
                ("指纹", str(rep.get("fingerprint") or "—")
                 + "（表一换，指纹就变，可用来确认这批结论是哪份数据算的）"),
            ]))
            blocks.append(note(
                f"规模：{rows_n:,} 条记录、{n_item} 个{self._t('item_unit')}、{per_txt}，"
                f"其中{self._t('problem')} {rets_n:,} 条。要问「多少条」直接问，我先给数。"))
            rec = getattr(self, "recent_confusion", None)
            if rec:
                blocks.append(note(f"另：近期归因置信度低于 0.5 的有 {rec} 条，已在回执栏标出。"))

        elif focus == "caliber":
            # 问的是「怎么算的」，就不谈规模，逐条给判定规则——这一节最容易被当成黑箱。
            blocks.append(h("口径：这些数是怎么算出来的"))
            blocks.append(kv([
                ("一条记录", "上传表的一行（同一订单同一商品算一行）"),
                ("算不算退货", "直接读你表里「是否退货 / 是否退款 / 退货标识」那一列；"
                              "读不出来的按未退货处理，并在数据页写明有几行没读出来"),
                (self._t("problem_rate"), f"{self._t('problem')}条数 ÷ 记录总数（{rows_n:,} 条为分母）"),
                ("损耗", "单笔 = 退回运费 + 包装耗材 + 二次销售折价 + 客服处理，四项逐单相加"),
                ("归因", f"{n_reason} 类细分：评价原文关键词 + 平台粗原因先验 + 图像特征，"
                        "三路加权取最大，同时给出子维度与置信度"),
                ("周期", f"按下单时间切，当前 {per_txt}"),
                ("不计入", "毛利损失、流量沉没成本、口碑折损——不是已实现成本，不入账"),
            ]))
            blocks.append(p("同一句话问两次，上面的数逐字相同：判定走的是规则和已定档的先验，"
                            "不掷色子，也不让大模型参与计算。要核对某个数，右侧回执栏"
                            "「本轮回执」里写着这一轮调了哪个函数、用的什么公式。"))
            blocks.append(note(f"规模：{rows_n:,} 条记录，其中{self._t('problem')} {rets_n:,} 条"
                               f"（{PCT(rate)}）。来源：{src}。"))

        elif focus == "scale":
            # 问的是「有多少」，就先给条数，再拆开都是些什么，不铺垫。
            blocks.append(h("库里现在有多少数据"))
            blocks.append(p(f"{rows_n:,} 条订单评价记录，其中{self._t('problem')} {rets_n:,} 条"
                            f"（{PCT(rate)}）；覆盖 {n_item} 个{self._t('item_unit')}、{per_txt}。"))
            tb: List[List[str]] = [["全部记录", f"{rows_n:,}", "100.0%"]]
            if rows_n:
                tb.append([f"其中{self._t('problem')}", f"{rets_n:,}", PCT(rets_n / rows_n * 100)])
                tb.append(["其余正常单", f"{rows_n - rets_n:,}", PCT((rows_n - rets_n) / rows_n * 100)])
            low = int(rep.get("low_conf") or 0)
            if low:
                tb.append(["归因置信度 < 0.5", f"{low:,}", PCT(low / rows_n * 100)])
            mixed = int(rep.get("mixed") or 0)
            if mixed:
                tb.append(["多因并列（混因）", f"{mixed:,}", PCT(mixed / rows_n * 100)])
            blocks.append(table(["口径", "条数", "占比"], tb))
            blocks.append(note(f"来源：{src}。想看这些数怎么算的，问「口径是什么」；"
                               "想换一份表，在数据页上传。"))

        else:
            # 什么都没指明（「数据集是什么」「换一份数据」）：给全一份说明卡。
            blocks.append(h("数据来源与口径"))
            blocks.append(ul([
                f"样本：{rows_n:,} 条订单评价记录，其中{self._t('problem')} {rets_n:,} 条",
                f"周期：{per_txt}",
                f"{self._t('item')}：{n_item} 个{self._t('item_unit')}，"
                f"覆盖 {'、'.join(sorted(set(self.df['cat2'].astype(str)))[:6])}",
                "字段：订单编号、下单时间、品名、成交金额、是否"
                f"{self._t('problem')}、平台粗原因、评价原文、成本拆解",
            ]))
            blocks.append(h("行业档案"))
            blocks.append(kv([
                ("当前行业", f"{self.profile.name}（{self.profile.short}）"),
                ("怎么定的", {
                    "auto": "从上传的表里自动识别（品名、类目、评价正文三类信号加权）",
                    "manual": "你手动指定的",
                    "demo": "用的是内置演示集",
                    "fallback": "信号不足，退回通用零售档案",
                }.get(ind.get("decided_by") or "", "当前会话沿用的档案")),
                ("置信度", f"{ind['confidence']:.2f}"
                           if isinstance(ind.get("confidence"), (int, float)) else "—"),
                ("原因体系", f"{n_reason} 类 · " + "、".join(
                    classifier.REASON_DEFS[c]["name"] for c in classifier.REASON_ORDER[:4])
                    + ("…" if n_reason > 4 else "")),
            ]))
            blocks.append(h("平台粗标签 → Agent 细归因"))
            blocks.append(p("平台导出只有「质量问题 / 描述不符 / 物流问题」这一层粗原因，"
                            f"颗粒度不够指导动作。Agent 在此之上把评价原文归到 {n_reason} 类细原因，"
                            "并给出子维度和置信度。换行业时，这 "
                            f"{n_reason} 类整体换掉，底层算法一行不改。"))
            rec = getattr(self, "recent_confusion", None)
            if rec:
                blocks.append(note(f"近期归因置信度低于 0.5 的样本 {rec} 条，"
                                   "已在回执栏标出，可人工抽检。"))

        tools = [{"name": "data_loader.build_dataset", "detail": f"{src} · {focus or 'all'}",
                  "rows": rows_n}]
        return blocks, self._receipt("dataset", tools, src)

    def _ans_capability(self, q, sku, reason, period):
        n = len(classifier.REASON_ORDER)
        blocks = [
            h("我能做什么"),
            p(f"我是这家{self._t('store')}的{self._t('problem')}诊断 Agent。"
              f"所有结论都从你这张订单评价表里算出来，不猜、不编，"
              f"每个数字都能在右侧回执栏回溯到对应的查询与原文。"),
            ul([
                f"看整体结构：{self._t('problem_rate')}、{self._t('problem_orders')}、"
                f"损耗、各原因占比与子维度",
                f"回答「为什么某个{self._t('item')}的{self._t('problem')}高」：定位到具体"
                f"{self._t('item_unit')}，拆主因、给原话、给整改动作",
                "解释主因为什么变了：从承运商、场次、类目结构里找证据，而不是套模板",
                f"算利润修复：{self._t('problem_rate')}降 X 个点，各项成本各省多少，多久回本",
                "给可执行的话术：直接能念的那一句，以及放在哪个位置",
                "查原文证据：检索召回对应评价，附召回通道的名次",
            ]),
            note("当前行业档案：「" + self.profile.name + "」，原因体系 "
                 f"{n} 类。你可以直接问：" + "、".join(
                     f"「{x.rstrip('？?')}」" for x in list(self.profile.samples)[:3])),
        ]
        tools = [{"name": "self.describe", "detail": "capability", "rows": 0}]
        return blocks, self._receipt("capability", tools, "—")

    # ------------------------------------------------------------------ 上传后的自动播报
    def brief(self) -> dict:
        per = self.current
        k = metrics.kpi(self.df, per, compare_to=self.baseline)
        cmp_ = metrics.compare_periods(self.df, self.baseline, per)
        attr = metrics.attribution(self.df, per)
        top = attr[0] if attr else None
        prev = cmp_["top_from"]["name"]
        rate_delta = cmp_["kpi_to"]["return_rate"] - cmp_["kpi_from"]["return_rate"]
        blocks = [h(f"本期{self._t('problem')}主因已切换")]
        if cmp_["shifted"] and top:
            blocks.append(p(
                f"{pcn(per)}主因从「{prev}」转向「{top['name']}」，后者占"
                f"{self._t('problem')} {PCT(top['share'])}。"
                f"{self._t('problem_rate')}从 {PCT(cmp_['kpi_from']['return_rate'])} "
                f"走到 {PCT(cmp_['kpi_to']['return_rate'])}（{rate_delta:+.2f} pt）。"))
            rise = cmp_["biggest_rise"]
            drop = cmp_["biggest_drop"]
            if rise and drop:
                blocks.append(table(
                    ["指标", "变化", "说明"],
                    [[f"{drop['name']}占比", f"{drop['delta_pt']:+.1f} pt", "占比在压下去"],
                     [f"{rise['name']}占比", f"{rise['delta_pt']:+.1f} pt", "新冒头，优先看这一类"],
                     [self._t("problem_rate"), f"{rate_delta:+.2f} pt",
                      "总量没降，问题性质在换"]],
                ))
        else:
            blocks.append(p(f"{pcn(per)}主因是「{top['name'] if top else '—'}」，"
                            f"占 {PCT(top['share']) if top else '—'}。"))

        if top:
            ad = advice_mod.for_reason(top["code"], self.ab)
            blocks.append(h("我建议先改这一处"))
            blocks.append(p(f"{ad['actions'][0]['act']}："))
            blocks.append(quote(ad["actions"][0]["script"], f"落地位置：{ad['actions'][0]['where']}"))
            eff = ad.get("effect") or {}
            if eff.get("basis") == "measured":
                blocks.append(p(f"这个数不是估的：{eff['note']}。"))
            else:
                blocks.append(note("这个原因还没有对照实验支撑，不给预估数字；可以先小批量试两周。"))

        blocks.append(h("顺手算过的一笔账"))
        delta = abs(self.ab["delta_pt"]) if self.ab else 3.0
        fin = metrics.finance_model(self.df, per, delta)
        blocks.append(p(f"按{'实测' if self.ab else '保守假设的'}降幅 {delta:.1f} 个点，"
                        f"月度可省 {MONEY(fin['monthly_saving'])}，"
                        f"扣掉整改投入后月净收益 {MONEY(fin['monthly_net'])}，"
                        f"回本 {fin['payback_months']} 个月。"))

        tools = [{"name": "metrics.kpi", "detail": f"{per} vs {self.baseline}", "rows": k["orders"]},
                 {"name": "metrics.compare_periods", "detail": "主因迁移判定", "rows": len(cmp_["rows"])},
                 {"name": "metrics.finance_model", "detail": f"delta={delta}pt", "rows": 1}]
        return {"blocks": blocks,
                "receipt": self._receipt("brief", tools, f"上传后自动分析 · {pcn(per)}",
                                         formula=["主因迁移：两期 argmax 不同即判定为迁移"],
                                         extra={"finance": fin})}
