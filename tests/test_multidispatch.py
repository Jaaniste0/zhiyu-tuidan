"""
多意图拆解测试：一句里问了几件事，能不能拆干净、会不会拆过头。

拆解这件事最容易做坏的地方在两头：
    拆不够 —— 三个问题里只答一个，用户还以为都答了（这是改之前的实际行为）。
    拆过头 —— 把「尺码偏小，穿不下」当两个问题，各答一半，比不拆更差。
所以这份测试一半在验「该拆的拆了」，一半在验「不该拆的没拆」。

跑法：
    .venv/Scripts/python -m pytest tests/test_multidispatch.py -q
"""

from __future__ import annotations

import pytest

from core import multidispatch as multi

DOMAIN_WORDS = ("退货", "省多少", "改哪", "差评", "原文", "尺码", "商品", "皮衣", "赚")


def _signal(s: str) -> bool:
    """测试用的范围判定：够近似就行，正式逻辑在 agent._intent 里。"""
    return any(k in s for k in DOMAIN_WORDS)


# ------------------------------------------------------------------ 切分
def test_split_on_strong_punctuation():
    parts = multi.split_clauses("皮衣为什么退货高？能省多少钱？我现在该改哪里？", _signal)
    assert parts == ["皮衣为什么退货高", "能省多少钱", "我现在该改哪里"]


def test_split_on_connector_without_punctuation():
    """没有标点也该切：连接词本身就是「这是第二件事」的信号。"""
    parts = multi.split_clauses("能省多少钱还有我现在该改哪里", _signal)
    assert len(parts) == 2
    assert parts[0] == "能省多少钱"


def test_comma_needs_signal_on_both_sides():
    """逗号是最危险的一刀。右侧没有业务信号时不能切，否则一句话被劈成两半。"""
    assert len(multi.split_clauses("尺码偏小，穿不下", _signal)) == 1
    assert len(multi.split_clauses("尺码偏小，客户都退了", _signal)) == 1


def test_comma_split_when_both_sides_are_questions():
    parts = multi.split_clauses("皮衣为什么退货高，能省多少钱", _signal)
    assert parts == ["皮衣为什么退货高", "能省多少钱"]


def test_short_or_signal_less_fragment_is_merged_back():
    """「谢谢」这类片段不单独成问，但也不能丢——拼回上一句。"""
    parts = multi.split_clauses("能省多少钱？谢谢", _signal)
    assert len(parts) == 1
    assert "谢谢" in parts[0]


def test_empty_and_single_clause():
    assert multi.split_clauses("", _signal) == []
    assert multi.split_clauses("能省多少钱", _signal) == ["能省多少钱"]


# ------------------------------------------------------------------ 合并
def test_merge_same_intent_sku_reason():
    plan = [
        {"clause": "a", "intent": "why", "sku": {"sku_id": "PG-2001"}, "reason": None},
        {"clause": "b", "intent": "why", "sku": {"sku_id": "PG-2001"}, "reason": None},
        {"clause": "c", "intent": "finance", "sku": {"sku_id": "PG-2001"}, "reason": None},
    ]
    out = multi.merge_same(plan)
    assert [x["clause"] for x in out] == ["a", "c"]


def test_merge_keeps_different_sku():
    plan = [
        {"clause": "a", "intent": "why", "sku": {"sku_id": "PG-2001"}, "reason": None},
        {"clause": "b", "intent": "why", "sku": {"sku_id": "PG-2002"}, "reason": None},
    ]
    assert len(multi.merge_same(plan)) == 2


def test_max_parts_is_bounded():
    assert multi.MAX_PARTS >= 2
    q = "；".join(["退货为什么高", "能省多少钱", "该改哪里", "差评原文给我看看", "还能赚多少"])
    parts = multi.split_clauses(q, _signal)
    assert len(parts) >= multi.MAX_PARTS      # 切得出来
    # 上限由 agent._plan_multi 落实，这里只确认常量是个合理的小数字
    assert multi.MAX_PARTS <= 4


# -------------------------------------------------------------- 接上真数据
@pytest.fixture(scope="module")
def agent():
    from core import data_loader, rag
    from core.agent import StoreAgent

    ds = data_loader.build_dataset()
    return StoreAgent(ds["df"], rag.build(ds["df"]))


def test_plan_multi_three_modules(agent):
    plan = agent._plan_multi("为什么皮衣退货高？能省多少钱？我现在该改哪里？")
    assert [p["intent"] for p in plan] == ["why", "finance", "advice"]


def test_plan_multi_inherits_sku(agent):
    """第二问没提商品，但它说的是同一件皮衣，必须继承，否则去算全店。"""
    plan = agent._plan_multi("皮衣为什么退货高，能省多少钱")
    assert len(plan) == 2
    ids = {(p["sku"] or {}).get("sku_id") for p in plan}
    assert ids == {"PG-2001"}


def test_plan_multi_none_for_single_intent(agent):
    """只问一件事就该走单意图路径——多意图的编号标题对单问只是噪声。"""
    assert agent._plan_multi("尺码偏小，穿不下，客户都退了") == []
    assert agent._plan_multi("整体情况怎么样") == []
    assert agent._plan_multi("能省多少钱") == []


def test_ask_multi_receipt_and_numbering(agent):
    out = agent.ask("尺码的差评原文给我看几条，另外算一下降五个点能省多少")
    assert out["intent"] == "multi"
    rc = out["receipt"]
    assert len(rc["parts"]) == 2
    assert rc["parts"][0]["reason"] == "SIZE"
    assert rc["parts"][1]["reason"] == "SIZE"       # 指代继承
    assert "拆成 2 个问题" in rc["scope"]
    # 每个模块都有一行「序号 · 标题」
    heads = [b["v"] for b in out["blocks"] if b["t"] == "h"]
    assert any(h.startswith("1 · ") for h in heads)
    assert any(h.startswith("2 · ") for h in heads)
    # 回执里带得出延迟与置信度，前端要靠它渲染
    assert rc["latency_ms"] >= 0
    # intent_confidence 是「命中强度」——关键词命中数 × 权重，不是 0–1 的概率。
    # 上限随词表变，这里只验证它是个正数且没有异常放大。
    assert 0 < rc["intent_confidence"] <= 20
    assert out["suggest"]
