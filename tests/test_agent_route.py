"""实体校验与分流：不同的问题必须给出不同的回答。

这份测试守的是一条底线，不是某个措辞：**同一句话问两类东西，不许拿到同一份回答**。
改之前有 6 个完全不同的问题（羽绒服退货率 / 去年双十一 / 2024 年 3 月 / 下周会降吗 /
列出全部差评 / 整体情况）返回的 blocks 逐字相同——用户问了 A，看到的却是 B。

所以这里不测「有没有说我没法回答」，而是测「答的是不是问的那个东西」：
问某商品的率，就得出现该商品的率；问不存在的年份，就得给出现有档位的真数字；
问预测，就得把推算过程摊开。声明兜底不算通过。

跑法：
    .venv/Scripts/python -m pytest tests/test_agent_route.py -q

文件名刻意排在 test_api.py 前面：那边最后一条用例会删掉演示店主 laoban
（它自己也是为了验「不能删最后一个店主」，故意放最后）。这个文件要用默认
账号登录，排在它后面就只能拿到 400。
"""

from __future__ import annotations

import pytest


def _ask(client, login, q):
    login()
    r = client.post("/api/chat", json={"q": q, "stream": False})
    assert r.status_code == 200, r.get_data(as_text=True)[:200]
    return r.get_json()["data"]


@pytest.fixture(autouse=True)
def _logout_after(client):
    """client 是 session 级共享的，登录态会漏给后面的用例。

    test_api 里有一条「未登录访问必须 401」，如果这里不登出，它就会拿到 200。
    """
    yield
    client.post("/api/logout")


def _texts(data) -> str:
    """把回答的所有块压成一段文本，用来查数字和措辞。"""
    out = []
    for b in data["blocks"]:
        v = b.get("v")
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            out.extend(str(x) for x in v)
        elif isinstance(v, dict):
            out.append(str(v))
    return "\n".join(out)


def _tables(data):
    return [b["v"] for b in data["blocks"] if b.get("t") == "table"]


# ------------------------------------------------------------------ 单品
def test_sku_rate_answers_that_sku_not_the_store(client, login):
    """「羽绒服的退货率是多少」——数据里有这件商品，就该给它的率。"""
    d = _ask(client, login, "羽绒服的退货率是多少")
    assert d["intent"] == "sku_rate"
    txt = _texts(d)
    assert "羽绒服" in txt, "回答标题必须点出被问的那件商品"
    # 该商品的率、店铺均值必须同时在场，否则没法判断高低
    assert "该商品退货率" in txt and "店铺均值" in txt
    assert d["receipt"]["scope"].startswith("貉子毛领"), "回执 scope 要落到具体商品"


def test_sku_rate_precision_is_given_when_asked(client, login):
    """问「精确到小数点后四位」——就得有四位，而不是四舍五入到一位。"""
    d = _ask(client, login, "皮衣退货率精确到小数点后四位")
    assert d["intent"] == "sku_rate"
    txt = _texts(d)
    assert "精确值" in txt
    frac = [s for s in txt.replace("%", " ").split() if "." in s and len(s.split(".")[-1]) >= 4]
    assert frac, "应出现至少四位小数的数值"


# ------------------------------------------------------------------ 时间
def test_out_of_range_period_still_gives_real_numbers(client, login):
    """问 2024 年 3 月——数据里没有，但现有 5 档的实测值必须摆出来。"""
    d = _ask(client, login, "2024 年 3 月的退货情况")
    assert d["intent"] == "out_of_range"
    tb = _tables(d)
    assert tb, "越界问题也要有表，不能只有一句说明"
    assert len(tb[0]["rows"]) == 5, "应列出数据覆盖的全部 5 档"
    assert "2024 年 3 月" in _texts(d), "回述里要保留用户问的原始时段"


def test_last_year_double11_uses_same_month_slot(client, login):
    """问去年双十一——不编那一年的数，但按今年同月同期给真值。"""
    d = _ask(client, login, "去年双十一的退货率")
    assert d["intent"] == "out_of_range"
    txt = _texts(d)
    assert "同月同期" in txt
    assert "2026 年 11 月" in txt, "要落到数据里真实存在的那个 11 月"


def test_this_month_question_is_computed_from_dates(client, login):
    """问上个月——数据覆盖得到，就按日历真算，不走档位。"""
    d = _ask(client, login, "上个月退货率")
    assert d["intent"] == "date_window"
    assert "按日期统计" in _texts(d)
    assert d["receipt"]["scope"].startswith("2026 年 11 月")


# ------------------------------------------------------------------ 预测
def test_forecast_shows_the_derivation(client, login):
    """问下周会降吗——给推算值，但每一步算式都要能看到依据。"""
    d = _ask(client, login, "下周退货率会降吗")
    assert d["intent"] == "forecast"
    rows = _tables(d)[0]["rows"]
    basis = [r[-1] for r in rows]
    assert any("实测" in b for b in basis), "必须有实测项做基数"
    assert any("推算" in b for b in basis), "推算值要标明是推算"
    txt = _texts(d)
    assert "不是预测模型" in txt, "口径要写清这是线性折算"


# ------------------------------------------------------------------ 清单 / 排名 / 判断
def test_list_groups_by_reason_with_real_quotes(client, login):
    """要全部差评——给结构 + 每组一条原话，不能只回一句「太多了」。"""
    d = _ask(client, login, "把所有差评一条条列出来")
    assert d["intent"] == "list"
    tb = _tables(d)[0]
    assert tb["head"][0] == "退货原因"
    assert len(tb["rows"]) >= 5
    assert all(r[2] for r in tb["rows"]), "每组都要给出原话，不能留空"
    assert [i["code"] for i in tb["items"]], "行要能点开，就得带 code"


def test_rank_lists_every_sku(client, login):
    """哪个产品问题最多——给出全部商品的排名表，而不是一句「皮夹克最高」。"""
    d = _ask(client, login, "哪个产品问题最多")
    assert d["intent"] == "sku_rank"
    tb = _tables(d)[0]
    assert len(tb["rows"]) == 8, "8 个商品都要在表里"
    rates = [r[1] for r in tb["rows"]]
    assert rates == sorted(rates, key=lambda s: -float(s.rstrip("%"))), "按率降序"


def test_judge_gives_a_verdict_with_references(client, login):
    """问题严重吗——先给结论，再挂三个可核对的参照。"""
    d = _ask(client, login, "问题严重吗")
    assert d["intent"] == "judge"
    txt = _texts(d)
    assert "算不算高" in txt
    rows = _tables(d)[0]["rows"]
    assert len(rows) >= 3, "基线 / 中位 / 跨度 三个参照都要在"


def test_industry_comparison_lists_both_sides_with_their_scope(client, login):
    """服装和奶茶哪个高——两边都给数，并把「口径不同」写在同一行里。"""
    d = _ask(client, login, "服装和奶茶哪个退货率高")
    assert d["intent"] == "industry_cmp"
    tb = _tables(d)[0]
    assert len(tb["rows"]) == 2, "两个行业都要在表里"
    assert tb["head"][-1] == "口径", "必须标明两边口径，否则这个比没有意义"
    assert "当前数据集" in tb["rows"][0][0]


def test_industry_word_without_comparison_does_not_hijack(client, login):
    """「奶茶店的差评在说什么」不是比较——不能被行业对比抢走。"""
    d = _ask(client, login, "奶茶店的差评都在说什么")
    assert d["intent"] == "list"


# ------------------------------------------------------------------ 回归：别把常规问法带偏
NATURAL = ["效果怎么样", "有没有变好", "问题严重吗", "还有救吗", "现在怎么样",
           "我该先改哪个", "哪个产品问题最多", "上周和这周比呢", "差评都在说什么",
           "能省多少钱", "好点了吗", "为什么会这样",
           # 口语/儿化/省略。这两条是扩语料时新加的真实问法：
           # 「最近咋样」四个字里没有一个业务名词，「这一款出了多少单」
           # 也没有——但它们显然是在问这家店。
           "最近咋样", "这一款出了多少单"]


@pytest.mark.parametrize("q", NATURAL)
def test_natural_short_questions_are_never_rejected(client, login, q):
    """12 条老板真会打的短句：改之前 8 条被判越界，现在一条都不许。"""
    d = _ask(client, login, q)
    assert d["intent"] not in ("offtopic", "chat"), f"「{q}」不该被判成越界/闲聊"
    assert d["blocks"], "要有实际回答"


BASELINE = [("为什么皮衣退货高？", "why"), ("主因是怎么变的？", "compare"),
            ("能省多少钱？", "finance"), ("我现在该改哪里？", "advice"),
            ("看看尺码的差评原文", "evidence"), ("第7周话术有效吗", "ab"),
            ("你的数据哪来的", "dataset"), ("你能做什么", "capability"),
            ("为什么退货这么多", "overview"), ("退货率高吗", "overview"),
            ("今天天气怎么样", "offtopic"), ("帮我写一首诗", "offtopic"),
            ("股票明天涨吗", "offtopic"), ("帮我优化一下代码", "offtopic"),
            ("你好", "chat"), ("谢谢", "chat")]


@pytest.mark.parametrize("q,want", BASELINE)
def test_existing_routes_unchanged(client, login, q, want):
    """实体校验只该接住「问实体」的句子，常规问法的意图一个字都不能变。"""
    assert _ask(client, login, q)["intent"] == want


# ---------------------------------------------------------------- 加两个字就换答案
# 扩语料时抓到的一类退化，单独立一条来守：**同一句话多两个字，意图不许变**。
# 「现在」「最近」曾经在 overview 词表里，权重 1.2；而「解析到某个原因/商品」
# 只加 0.8。于是「色差是怎么回事」答 why，「色差是怎么回事现在」就答概览——
# 「多少条数据」(dataset 2.2) 也被「多少+现在」(2.4) 压成概览。
# 那不是意图识别，是字数比较。词表改完，「现在」堆到句尾也不再改答案。
#
# 判据刻意不写成「答得好不好」：好不好要人看，变没变机器就能判。
PADDING = ("现在", "最近", "呢")
PAIRS = [("这款皮衣怎么退这么多", "why"), ("色差是怎么回事", "why"),
         ("做工问题大不大", "why"), ("多少条数据", "dataset"),
         ("最近咋样", "overview")]


@pytest.mark.parametrize("q,want", PAIRS)
def test_padding_does_not_change_intent(client, login, q, want):
    assert _ask(client, login, q)["intent"] == want, f"原句「{q}」意图应为 {want}"
    for suf in PADDING:
        for pre in ("", "帮我看看，"):
            v = f"{pre}{q}{suf}"
            got = _ask(client, login, v)["intent"]
            assert got == want, f"「{v}」比原句多三个字，意图从 {want} 变成了 {got}"

# ---------------------------------------------------------------- 表格要把账做平
@pytest.mark.parametrize("q", ["整体情况", "主因是怎么变的"])
def test_attribution_tables_account_for_the_rest(client, login, q):
    """只列前 N 类就得给「其他」一行，否则这张表是假的。

    服装 Top5 合计 95.8%：剩下 4.2% 一个字不交代，读者只会以为「就这五类」。
    对比表同理，9 类原因列 6 类，另外 3 类会被读成「没变化」。
    """
    blocks = _ask(client, login, q)["blocks"]
    tbl = next(b for b in blocks if b["t"] == "table")
    names = [r[0] for r in tbl["v"]["rows"]]
    assert any(n.startswith("其他") for n in names), names
    # 其他行不可点：它是若干类的合计，点开没有对应的详情页
    assert len(tbl["v"].get("items") or []) == len(tbl["v"]["rows"]) - 1


def test_attribution_carries_sample_and_confidence(client, login):
    """归因结论后面必须跟样本量与置信度。

    43.5% 是 749 单算出来的、还是 12 单算出来的，决定这个数能不能拿来下动作。
    只在概览上加是不够的：商家真正会追问的是「皮衣为什么高」「色差为什么多」，
    那两条回答里也得有。
    """
    for q in ("整体情况", "为什么皮衣退货高", "色差是怎么回事", "羽绒服退货率多少"):
        notes = [b["v"] for b in _ask(client, login, q)["blocks"] if b["t"] == "note"]
        assert any("样本量" in x and "置信度" in x for x in notes), (q, notes)
