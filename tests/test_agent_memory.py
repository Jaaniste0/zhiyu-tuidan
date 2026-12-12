"""记忆：按账号隔离，而且隔离要能被打穿才算数。

这份测试守的是一句话：**老板交代的事，不能出现在同事的回答里。**

所以每条用例都不是「能不能存」，而是「换个账号还看不看得见」：
   · 库里：同一个库、同一张表，靠 username 分；查询不带 username 就查不到东西
   · 接口：username 只从会话取，请求体里塞 username 也不生效
   · 回答里：A 说「别再推尺码」，B 问「我该先改哪里」时尺码照常出现

文件名排在 test_api.py 前面（字母序 agent_memory < api）：那边最后一条会删掉
演示店主 laoban，排在它后面就只能拿到 400 登录失败。这个坑见 test_agent_route.py
的说明。
"""

from __future__ import annotations

import pytest

from core import classifier, memory


# --------------------------------------------------------------------- 纯规则
@pytest.mark.parametrize("q,kind", [
    ("以后别再给我推物流那条", "pref"),
    ("以后都按第5-6周看", "pref"),
    ("我们店主要卖羽绒服", "fact"),
    ("这条建议我采纳了", "decision"),
    ("记住：尺码话术这周就改", "note"),
    ("记一下 运费成本 11 块", "note"),
])
def test_extract_recognises_statements(q, kind):
    got = memory.extract(q)
    assert got and got[0] == kind, got


@pytest.mark.parametrize("q", [
    "我们店最近怎么样",        # 陈述式开头，但后半句在问
    "以后还会涨吗",            # 疑问语气，不是约定
    "为什么皮衣退货高？",
    "我该先改哪里",
    "整体情况",
    "退货率高吗？",            # 结尾问号，一律不当陈述
])
def test_extract_does_not_swallow_questions(q):
    """记错比不记更糟：一条被记错的「店铺事实」会被当成事实引用很多轮。"""
    assert memory.extract(q) is None, q


def test_extract_never_fires_on_the_intent_corpus():
    """意图语料里 276 条都是提问，一条都不该被记成记忆。"""
    from tests.eval import load_intent_cases
    bad = []
    for key in ("apparel", "food"):
        for q, _acc, _note in load_intent_cases(key):
            if memory.extract(q):
                bad.append(q)
    assert not bad, f"这些提问被误认成陈述：{bad[:5]}"


def test_mute_codes_uses_short_names():
    """商家说的是「别再推物流」，不会把「物流破损」全名念一遍。"""
    assert memory.mute_codes(["以后别再给我推物流那条"], classifier.REASON_DEFS) == ["LOGISTICS"]
    assert memory.mute_codes(["我们店主要卖羽绒服"], classifier.REASON_DEFS) == []
    assert memory.mute_codes(["物流破损真烦"], classifier.REASON_DEFS) == []   # 没有「别」字，不是指令


# --------------------------------------------------------------------- 存储隔离
@pytest.fixture
def store(tmp_path):
    st = memory.MemoryStore(str(tmp_path / "memory.db"))
    yield st
    for u in ("laoban", "yunying", "kefu"):
        st.clear(u)


def test_memory_is_partitioned_by_username(store):
    store.add("laoban", "我们店主要卖羽绒服", "fact")
    store.add("yunying", "以后别再推物流那条", "pref")

    assert [m["text"] for m in store.list("laoban")] == ["我们店主要卖羽绒服"]
    assert [m["text"] for m in store.list("yunying")] == ["以后别再推物流那条"]
    assert store.count("kefu") == 0

    # 回忆同样按人分：搜「羽绒服」，yunying 不该搜到 laoban 的那条
    assert store.search("laoban", "羽绒服退货为什么高")
    assert store.search("yunying", "羽绒服退货为什么高") == []


def test_memory_dedupe_and_owner_only_delete(store):
    a = store.add("laoban", "我们店主要卖羽绒服", "fact")
    b = store.add("laoban", "我们店主要卖羽绒服。", "fact")   # 标点不同，归一化后同一条
    assert b["dup"] and b["id"] == a["id"]
    assert store.count("laoban") == 1

    # 别人的 id 删不动
    assert store.delete("yunying", a["id"]) is False
    assert store.count("laoban") == 1
    assert store.delete("laoban", a["id"]) is True
    assert store.count("laoban") == 0


def test_recall_boosts_same_subject(store):
    """光靠字面，一条 9 字的偏好差点想不起来——同主题要给一档加分。

    「以后别再推尺码那条」问成「尺码这周退货多少」，只共用一个二元组，
    Dice 0.13，会被阈值挡掉；而它恰恰是最该被想起来的一条。
    加分只认「两边都出现同一个原因名」，不是把阈值调低：阈值一降，
    什么问句都会想起点什么，那还不如不显示。
    """
    store.add("laoban", "以后别再推尺码那条", "pref")
    hit = store.search("laoban", "尺码这周退货多少", boost_names=classifier.REASON_DEFS)
    assert hit and hit[0]["text"] == "以后别再推尺码那条", hit
    # 不相干的问句不许被加分带出来
    assert store.search("laoban", "整体情况", boost_names=classifier.REASON_DEFS) == []


def test_memory_caps_per_user(store):
    """每人上限：超了删「最久没被引用 + 最旧」的，不删刚记的。"""
    for i in range(memory.MAX_PER_USER + 5):
        store.add("laoban", f"记一下 第 {i} 条测试内容", "note")
    assert store.count("laoban") == memory.MAX_PER_USER
    texts = [m["text"] for m in store.list("laoban")]
    assert "记一下 第 0 条测试内容" not in texts       # 最旧的先走
    assert f"记一下 第 {memory.MAX_PER_USER + 4} 条测试内容" in texts


# --------------------------------------------------------------------- 接口隔离
def test_memory_api_is_scoped_to_session(client, login):
    """请求体里塞 username 不该有用——用户名只认会话。"""
    login("laoban")
    r = client.post("/api/memory", json={"text": "我们店主要卖羽绒服", "kind": "fact",
                                         "username": "kefu"})
    assert r.status_code == 200, r.get_json()
    assert client.get("/api/memory").get_json()["data"]["count"] == 1
    client.post("/api/logout")

    login("kefu")
    d = client.get("/api/memory").get_json()["data"]
    assert d["count"] == 0, "kefu 看到了 laoban 的记忆"
    client.post("/api/logout")


def test_memory_api_rejects_cross_account_delete(client, login):
    login("laoban")
    mid = client.post("/api/memory", json={"text": "记一下 尺码话术已改"}).get_json()["data"]["item"]["id"]
    client.post("/api/logout")

    login("yunying")
    assert client.delete(f"/api/memory/{mid}").status_code == 404
    client.post("/api/logout")

    login("laoban")
    assert client.get("/api/memory").get_json()["data"]["count"] >= 1, "自己的反而被删了"
    client.delete("/api/memory")
    client.post("/api/logout")


# --------------------------------------------------------------------- 回答里生效
def _ask(client, q):
    r = client.post("/api/chat", json={"q": q, "stream": False})
    assert r.status_code == 200, r.get_data(as_text=True)[:200]
    return r.get_json()["data"]


def _texts(blocks):
    return " ".join(b["v"] for b in blocks if isinstance(b.get("v"), str))


def test_chat_records_and_recalls_per_account(client, login):
    login("laoban")
    d = _ask(client, "以后别再推尺码那条")
    assert d["intent"] == "memory", d["intent"]
    assert "已记下" in _texts(d["blocks"])

    # 下一轮：偏好生效，整改建议里不再推荐尺码
    adv = _ask(client, "我该先改哪里")
    text = _texts(adv["blocks"])
    assert "按你之前交代的" in text and "尺码" in text, text[:200]
    heads = [b["v"] for b in adv["blocks"] if b["t"] == "h"]
    assert not any("尺码预期偏差" in x for x in heads), f"说好别推尺码，还是推了：{heads}"
    client.delete("/api/memory")
    client.post("/api/logout")

    # 换个人：同一句话，照常推尺码
    login("yunying")
    adv2 = _ask(client, "我该先改哪里")
    assert "按你之前交代的" not in _texts(adv2["blocks"])
    heads2 = [b["v"] for b in adv2["blocks"] if b["t"] == "h"]
    assert any("尺码预期偏差" in x for x in heads2), "同事的偏好漏到自己身上了"
    client.post("/api/logout")


def test_recalled_memory_shows_in_answer(client, login):
    login("laoban")
    _ask(client, "我们店主要卖羽绒服")
    d = _ask(client, "羽绒服这周退货多少")
    memo = [b for b in d["blocks"] if b["t"] == "memo"]
    assert memo, [b["t"] for b in d["blocks"]]
    assert any("羽绒服" in it["text"] for it in memo[0]["v"]["items"])
    client.delete("/api/memory")
    client.post("/api/logout")


def test_deleting_account_purges_its_memory(client, owner, _demo_dataset_restored=None):
    """账号删了，记忆不能留成没人能清的孤儿行。"""
    owner.post("/api/staff", json={"name": "测试员", "role": "service",
                                   "username": "kefu99", "password": "123456"})
    memory.store().add("kefu99", "记一下 这是一条将被清掉的记忆")
    assert memory.store().count("kefu99") == 1
    r = owner.delete("/api/staff/kefu99")
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["memory_cleared"] == 1
    assert memory.store().count("kefu99") == 0
