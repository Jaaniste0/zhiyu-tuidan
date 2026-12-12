"""接口契约与回答质量：体检里确认过的项，逐条变成可回归的用例。

为什么单独一个文件
    `out/_audit.py` 是一次性体检脚本（不进仓库），跑完就散。这些项如果不落成
    用例，下次改词表、改模板、改接口参数时会静默退化——上一版正是这样让
    「你的数据哪来的」和「多少条数据」答成了同一份：20 个不同问题里出现一对
    blocks 逐字相同，人眼看不出来，只有哈希能看出来。

    这里的每一条都对应一次真实的红：
        · 20 问不同答        → dataset 意图不区分问法
        · q 非字符串 400      → 数字/对象进来直接 500，并把 'int' has no attribute 甩给调用方
        · stream: "false"    → 字符串当真值，要 JSON 的拿到一串 SSE
        · polish / timing    → 750 ms 分不清是本机算得慢还是在等模型
        · 数字自洽            → 表格里五类加起来不等于 KPI 那一行
        · 引用逐字            → 回答里的「原话」在数据里找不到

文件名排在 test_agent_memory / test_agent_route / test_api 之前：
test_api.py 最后一条用例会删掉演示店主 laoban，排在它后面就只能拿到 400。
"""

from __future__ import annotations

import json
import os
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ask(client, login, q, **kw):
    login()
    body = {"q": q, "stream": False}
    body.update(kw)
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    return r.get_json()["data"]


@pytest.fixture(autouse=True)
def _logout_after(client):
    """client 是会话级共享的，登录态必须收干净，否则 test_api 的 401 用例会拿到 200。"""
    yield
    client.post("/api/logout")


# ----------------------------------------------------------- 一、不同问题不同回答
# 用户定的硬要求：「不同的问题给出不同的回答，而不是选择不回答、或者只打一个答案
# 再声明原因」。所以判据是 blocks 的哈希，不是「有没有拒答」。
QUESTIONS = ["整体情况", "为什么皮衣退货高", "色差是怎么回事", "主因是怎么变的",
             "能省多少钱", "我该先改哪里", "看看尺码的差评原文", "第7周话术有效吗",
             "你的数据哪来的", "你能做什么", "羽绒服退货率多少", "去年双十一怎么样",
             "下周会降吗", "列出全部差评", "哪个产品问题最多", "严重吗",
             "服装和奶茶哪个退货率高", "多少条数据", "你好", "今天天气怎么样"]


def test_different_questions_never_return_the_same_answer(client, login):
    seen = {}
    for q in QUESTIONS:
        blocks = _ask(client, login, q)["blocks"]
        key = json.dumps(blocks, ensure_ascii=False, sort_keys=True)
        seen.setdefault(key, []).append(q)
    dup = [v for v in seen.values() if len(v) > 1]
    assert not dup, f"这些问题拿到了逐字相同的回答：{dup}"


def test_same_question_twice_is_identical(client, login):
    """同一句话两次必须逐字相同：判定走规则，不掷色子。"""
    for q in ("整体情况", "为什么皮衣退货高", "主因是怎么变的", "多少条数据"):
        a = _ask(client, login, q)["blocks"]
        b = _ask(client, login, q)["blocks"]
        assert a == b, f"「{q}」两次回答不一致"


# --------------------------------------------------- 二、dataset 意图要答被问的那一节
# 同一个意图底下是三个问题：从哪来 / 有多少 / 按什么口径。一律给同一张说明卡，
# 等于没听懂——上面那条哈希用例抓的就是这个。
def _heads(blocks):
    return [b["v"] for b in blocks if b["t"] == "h"]


def test_dataset_intent_answers_the_asked_part(client, login):
    src = _ask(client, login, "你的数据哪来的")
    scale = _ask(client, login, "多少条数据")
    cal = _ask(client, login, "口径是什么")

    for name, d in (("来源", src), ("规模", scale), ("口径", cal)):
        assert d["intent"] == "dataset", f"「{name}」被判成了 {d['intent']}"

    # 三个首标题必须各不相同，否则还是同一张卡换了个入口
    heads = [_heads(src["blocks"])[0], _heads(scale["blocks"])[0],
             _heads(cal["blocks"])[0]]
    assert len(set(heads)) == 3, f"三个子问法的首标题重复：{heads}"

    # 各自要答到点子上：来源要说清是哪份表，规模要给条数表，口径要给分母
    assert any(b["t"] == "kv" and any("来源" == k for k, _ in b["v"])
               for b in src["blocks"]), "问来源却没给来源字段"
    tb = next(b for b in scale["blocks"] if b["t"] == "table")
    assert tb["v"]["rows"][0][0] == "全部记录", tb["v"]["rows"][0]
    flat = json.dumps(cal["blocks"], ensure_ascii=False)
    assert "分母" in flat and "损耗" in flat, "问口径却没写清算法"


# ------------------------------------------------------- 三、入参类型：400 而不是 500
# 500 + 内部异常串是最难解释的一类失败：调用方看到 `'int' object has no attribute
# 'strip'`，既不知道错在哪儿，也不敢再传。
@pytest.mark.parametrize("bad", [123, 4.5, None, {"a": 1}, ["看我"], True])
def test_chat_rejects_non_string_q(client, login, bad):
    login()
    r = client.post("/api/chat", json={"q": bad, "stream": False})
    assert r.status_code == 400, f"q={bad!r} 得到 {r.status_code}"
    body = r.get_json()
    assert body and body["ok"] is False
    txt = r.get_data(as_text=True)
    for leak in ("Traceback", "has no attribute", "line ", ".py"):
        assert leak not in txt, f"把内部异常甩给调用方了：{txt[:120]}"


def test_chat_rejects_overlong_q(client, login):
    login()
    r = client.post("/api/chat", json={"q": "退" * 2500, "stream": False})
    assert r.status_code == 400
    assert "太长" in r.get_json()["error"]


def test_stream_false_as_string_still_returns_json(client, login):
    """对接方从 shell / 表单传过来的 "false" 是字符串，不能当真值走 SSE。"""
    login()
    r = client.post("/api/chat", json={"q": "整体情况", "stream": "false"})
    assert r.is_json, "要 JSON 却收到 SSE"
    assert r.get_json()["ok"] is True


def test_period_type_is_normalised(client, login):
    """period 传对象/数字时退回当前期，不许 500。"""
    login()
    for bad in ({"a": 1}, 7, ["W1"]):
        r = client.post("/api/chat",
                        json={"q": "整体情况", "period": bad, "stream": False})
        assert r.status_code == 200, f"period={bad!r} 得到 {r.status_code}"


# ------------------------------------------- 四、润色开关与分段耗时（本机 vs 外部）
# 750 ms 的「整轮延迟」里，本机只占 20–40 ms，其余是一次同步的大模型往返。
# 混成一个数，排查方向完全相反，所以接口必须把两段分开报、并且能关掉。
def test_chat_reports_split_timing(client, login):
    t = _ask(client, login, "整体情况")["timing"]
    assert set(t) >= {"calc_ms", "llm_ms", "total_ms"}
    assert t["total_ms"] == t["calc_ms"] + t["llm_ms"]
    assert t["calc_ms"] < 2000, f"本机计算 {t['calc_ms']} ms，太慢"


def test_polish_can_be_switched_off(client, login):
    on = _ask(client, login, "整体情况")
    off = _ask(client, login, "整体情况", polish=False)
    # 关掉润色不许影响正文
    assert on["blocks"] == off["blocks"]
    p = off["polish"]
    assert p["accepted"] is False and "关闭" in p["reason"], p
    assert off["timing"]["llm_ms"] == 0


def test_polish_flag_accepts_string(client, login):
    """和 stream 同理：'false' 这个字符串不能被当成真。"""
    d = _ask(client, login, "整体情况", polish="false")
    assert "关闭" in d["polish"]["reason"], d["polish"]


def test_every_llm_intent_carries_a_polish_field(client, login):
    """该有口播版的意图，polish 字段必须存在且说明原因——少一个字段，
    对接方分不清是「这次没润色」还是「接口版本不对」。"""
    for q in ("整体情况", "为什么皮衣退货高", "能省多少钱"):
        d = _ask(client, login, q)
        assert d["intent"] in ("overview", "why", "finance"), q
        assert "polish" in d, f"「{q}」没有 polish 字段"
        assert d["polish"].get("reason") is not None


# --------------------------------------------------------- 五、表格里的账必须做平
def _num(s):
    return float(str(s).replace(",", "").replace(" 元", "").replace("%", ""))


def _first_table(d):
    return next(b for b in d["blocks"] if b["t"] == "table")


def test_overview_table_ties_out_to_kpi(client, login):
    login()
    st = client.get("/api/state").get_json()["data"]
    kpi = st["kpi"]
    rows = _first_table(_ask(client, login, "整体情况"))["v"]["rows"]

    cnt = sum(int(_num(r[1])) for r in rows)
    loss = sum(_num(r[3]) for r in rows)
    share = sum(_num(r[2]) for r in rows)
    assert cnt == kpi["returns"], f"表里 {cnt} 单，KPI 说 {kpi['returns']} 单"
    assert abs(loss - kpi["loss"]) < 1.5, f"表里 {loss} 元，KPI 说 {kpi['loss']} 元"
    assert 99.0 <= share <= 101.0, f"占比合计 {share}%"


def test_period_table_ties_out_to_attribution(client, login):
    """主因迁移表两期占比各自要凑成 100%：只有前 6 类时缺的正是「其他」那一行。"""
    rows = _first_table(_ask(client, login, "主因是怎么变的"))["v"]["rows"]
    for col, label in ((1, "基期"), (2, "本期")):
        s = sum(_num(r[col]) for r in rows)
        assert 99.0 <= s <= 101.0, f"{label}占比合计 {s}%"
    assert any(r[0].startswith("其他") for r in rows), [r[0] for r in rows]


def test_finance_saving_equals_detail_sum(client, login):
    login()
    fin = client.get("/api/finance").get_json()["data"]["finance"]
    assert abs(sum(fin["saving_detail"].values()) - fin["monthly_saving"]) < 1.0


# --------------------------------------------------------- 六、引用必须逐字命中
def test_quotes_exist_verbatim_in_the_dataset(client, login):
    """回答里带引号的原话，必须在演示表里逐字找得到——找不到就是编的。

    「可直接念」的话术是给商家照着说的，不是引用，所以排除。
    """
    raw = open(os.path.join(ROOT, "data", "reviews_demo.csv"),
               encoding="utf-8", errors="ignore").read()
    bad = []
    for q in ("看看尺码的差评原文", "为什么皮衣退货高", "色差是怎么回事", "列出全部差评"):
        for b in _ask(client, login, q)["blocks"]:
            if b["t"] != "quote":
                continue
            if "可直接念" in b["v"]["meta"]:
                continue
            if b["v"]["text"] not in raw:
                bad.append((q, b["v"]["text"][:40]))
    assert not bad, f"这些引用在数据里找不到：{bad[:3]}"


# ---------------------------------------------- 八、偏好对「拆开答」也要生效
def test_mute_applies_to_multi_intent_too(client, login):
    """「以后别再推尺码」这条偏好，不能只在单问「我该先改哪里」时生效。

    拆解那条路原先自己调 handler，绕过了 ask() 里挂 mute 的那一步：同一句
    「我该先改哪里」单问会跳过尺码，后面加个「另外」再问就又推回尺码。
    同一件事两套行为，商家只会觉得没记住。
    """
    login()
    client.delete("/api/memory")
    try:
        d = _ask(client, login, "以后别再推尺码那一条")
        assert d["intent"] == "memory", "这句没被当成交代记下来"

        d = _ask(client, login, "我该先改哪里，另外为什么皮衣退货高")
        assert d["intent"] == "multi"
        assert d["memory"]["mute"], "偏好没传到拆解这条路上"
        # 只看第一段（建议那一段）：它的标题里不许再出现被关掉的那一类
        part1, cut = [], False
        for b in d["blocks"]:
            if b["t"] == "h" and b["v"].startswith("2 ·"):
                cut = True
                break
            part1.append(b)
        assert cut, "没找到第二段的编号标题，拆解结构变了"
        heads = [b["v"] for b in part1 if b["t"] == "h"]
        assert not any("尺码" in x for x in heads), heads
        notes = [b["v"] for b in part1 if b["t"] == "note"]
        assert any("不再推荐" in x and "尺码" in x for x in notes), notes[:3]
    finally:
        client.delete("/api/memory")


# --------------------------------------------------------- 七、并发下不许串账号
def test_concurrent_memory_writes_stay_isolated(client, login):
    """两个人同时往里写，谁的记忆里都不许出现对方的话。

    隔离做在「接口只认会话里的用户名」这一层，并发才不会靠运气。
    """
    errs = []

    def worker(user, mine, other):
        cl = client.application.test_client()
        cl.post("/api/login", json={"username": user, "password": "123456"})
        try:
            for _ in range(5):
                cl.post("/api/memory", json={"text": mine})
            for it in cl.get("/api/memory").get_json()["data"]["items"]:
                if other in it["text"]:
                    errs.append((user, it["text"]))
        finally:
            cl.delete("/api/memory")
            cl.post("/api/logout")

    ts = [threading.Thread(target=worker, args=("laoban", "老板说的暗号是甲", "运营的暗号")),
          threading.Thread(target=worker, args=("yunying", "运营的暗号是乙", "老板的暗号"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
