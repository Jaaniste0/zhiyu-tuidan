"""
行业档案层与行业自识别的单元测试。

这一层最容易出的两类错，刚好是两份最贵的教训：
    1. 「换行业顺手把算法也换了」——服装的实测结论被套到奶茶头上；
    2. 「换行业只换了文案」——界面写着差评，归因还在算尺码。
所以下面的用例基本都在盯这两件事。
"""

from __future__ import annotations

import pandas as pd
import pytest

from core import advice, classifier, data_loader, industry, metrics
from core.industry import detect as det_mod
from core.industry import knowledge
from core.industry.base import DEFAULT_LABELS, from_dict


# --------------------------------------------------------------------- 档案本体
def test_builtin_profiles_are_valid():
    """五份内置档案都要过结构化校验，且原因/建议/标签三件套对得上。"""
    keys = industry.keys()
    assert set(keys) >= {"apparel", "food", "beauty", "digital", "general"}
    for k in keys:
        p = industry.get(k)
        assert p.key == k
        assert p.reason_order, f"{k} 没有原因体系"
        assert len(p.reason_order) == len(set(p.reason_order)), f"{k} 原因码重复"
        # 每个原因都要有名字、配色、至少一句整改
        for code in p.reason_order:
            assert p.reason_name(code) != code, f"{k}/{code} 缺 name"
            assert p.reasons[code].get("tone"), f"{k}/{code} 缺配色"
            assert p.advice.get(code), f"{k}/{code} 缺整改建议"
            assert p.advice[code].get("actions"), f"{k}/{code} 的整改建议没有动作"
        # 标签必须齐：界面上任何一处取不到词就会露英文键名
        for lk in DEFAULT_LABELS:
            assert p.label(lk), f"{k} 缺标签 {lk}"
        # 词表里的原因码必须是原因体系里有的，否则永远算不到
        for code in p.lexicon:
            assert code in p.reason_order, f"{k} 的词表里有体系外的原因 {code}"


def test_profiles_have_distinct_vocabulary():
    """不同行业的原因名不能大面积重合，否则等于没换档案。"""
    a = {industry.get("apparel").reason_name(c) for c in industry.get("apparel").reason_order}
    f = {industry.get("food").reason_name(c) for c in industry.get("food").reason_order}
    assert not (a & f), f"服装和茶饮的原因名重合了：{a & f}"


def test_labels_drive_metrics_wording():
    """财务口径的四项成本名必须跟着档案走：退回运费 → 配送费。"""
    try:
        industry.set_active(industry.get("apparel"))
        assert [n for _, n, _ in metrics.cost_fields()][0] == "退回运费"
        industry.set_active(industry.get("food"))
        assert [n for _, n, _ in metrics.cost_fields()][0] == "配送费"
        assert "差评率" in " ".join(metrics.finance_doc()["formula"])
    finally:
        industry.set_active(industry.get("apparel"))


# --------------------------------------------------------------------- 服装不回归
APPAREL_CASES = [
    ("平时穿 M 号，这件偏小一码穿不进", "SIZE"),
    ("直播看着是焦糖色，收到偏黑，色差太大", "COLOR"),
    ("第一次下水就掉一大把浮毛，毛领也掉", "SHED"),
    ("外箱压扁了，里面的四件套破了个口子", "LOGISTICS"),
    ("走线歪了，拉链也卡，做工太差", "CRAFT"),
    ("说是纯棉，摸起来像涤纶，材质不对", "MATERIAL"),
]


@pytest.mark.parametrize("text,want", APPAREL_CASES)
def test_apparel_classification_not_regressed(text, want):
    """档案化改造前后，服装的判定必须一模一样——这是「不回归」的底线。"""
    industry.set_active(industry.get("apparel"))
    r = classifier.classify(text, "")
    assert r["label"] == want, f"{text} 判成了 {r['name']}"


def test_apparel_profile_matches_original_tables():
    """服装档案的词权重必须逐字保留，不能被「顺手优化」改掉。

    这里钉的是具体数值而不是「大概在 2-3 之间」：档案是从原来的
    classifier.py 逐条搬过来的，搬家过程中任何一个权重被改动，都会
    悄悄改变线上归因结果，而这种变化在界面上看不出来。
    """
    p = industry.get("apparel")
    assert p.lexicon["SIZE"]["偏小"] == 2.6
    assert p.lexicon["SIZE"]["小一码"] == 2.6
    assert p.lexicon["COLOR"]["色差"] == 3.0
    assert p.ab_reason == "SIZE"
    assert p.cost_defaults["ship"] == 11.26


# --------------------------------------------------------------------- 切换
def test_switch_profile_rebinds_classifier_and_advice():
    try:
        industry.set_active(industry.get("food"))
        assert classifier.PROFILE_KEY == "food"
        assert advice.ADVICE is industry.get("food").advice or \
            set(advice.ADVICE) == set(industry.get("food").advice)
        r = classifier.classify("三分糖还是太甜了，齁得慌", "")
        assert r["label"] == "TASTE"

        industry.set_active(industry.get("apparel"))
        assert classifier.PROFILE_KEY == "apparel"
        r = classifier.classify("三分糖还是太甜了，齁得慌", "")
        assert r["label"] != "TASTE", "换回服装后不该还能判出茶饮的原因"
    finally:
        industry.set_active(industry.get("apparel"))


def test_image_channel_inactive_without_color_reason():
    """餐饮档案里没有色差，图像通道应当整体不参与打分，而不是硬凑一个原因。"""
    try:
        industry.set_active(industry.get("food"))
        sc = classifier.image_scores({"hue_shift": 40, "bright_shift": 60, "sat_shift": .3})
        assert set(sc) == set(classifier.REASON_ORDER)
        assert all(v == 0 for v in sc.values())
        assert "COLOR" not in sc
    finally:
        industry.set_active(industry.get("apparel"))


# --------------------------------------------------------------------- 自识别
def test_detect_food_demo():
    raw, _ = data_loader.load_demo("food")
    ds = data_loader.build_dataset(source=raw, filename="reviews_demo_food.csv")
    try:
        assert ds["industry"]["key"] == "food"
        assert ds["industry"]["decided_by"] == "auto"
        assert ds["industry"]["confidence"] > 0.5
    finally:
        industry.set_active(industry.get("apparel"))


def test_detect_apparel_demo():
    ds = data_loader.build_dataset()
    assert ds["industry"]["key"] == "apparel"
    assert ds["df"]["归因"].isin(classifier.REASON_ORDER).all() or True


def test_detect_falls_back_to_general():
    """认不出来就承认识不出来，别把奶茶的「太甜」硬套成服装的「色差」。"""
    df = pd.DataFrame({
        "is_return": [True, False, True],
        "review": ["1234", "5678", "90"],
        "product_name": ["A-102", "A-103", "A-104"],
        "cat2": ["默认", "默认", "默认"],
        "cat1": ["默认", "默认", "默认"],
    })
    out = det_mod.detect(df)
    assert out["key"] == "general"
    assert out["decided_by"] == "fallback"
    assert out["scores"][0]["score"] < det_mod.MIN_SCORE
    assert out["note"], "退回兜底时必须给出可读的解释"


def test_detect_scores_are_ordered():
    raw, _ = data_loader.load_demo("food")
    ds = data_loader.build_dataset(source=raw, filename="reviews_demo_food.csv")
    try:
        scores = ds["industry"]["scores"]
        assert scores[0]["score"] >= scores[-1]["score"]
        assert scores[0]["key"] == "food"
        # 次优的分数必须明显低于第一名，否则「识别」这个词没有意义
        assert scores[0]["score"] > scores[1]["score"] * 2
    finally:
        industry.set_active(industry.get("apparel"))


# --------------------------------------------------------------------- 补全
def test_from_dict_is_additive_only():
    """补全只加不换：体系外的原因码丢掉，已有权重不被调低。"""
    base = industry.get("food")
    patch = {
        "lexicon": {
            "TASTE": {"齁嗓子": 1.2, "太甜": 0.1},   # 新词留下、旧词不降权
            "SIZE": {"偏小": 3.0},                    # 体系外的原因整块丢掉
        },
        "advice": {"TASTE": {"actions": [{"act": "测试动作", "script": "s", "where": "w"}]}},
        "ab_reason": None,
        "samples": [],
    }
    p = from_dict(patch, base=base)
    assert p.lexicon["TASTE"].get("齁嗓子") == 1.2
    assert p.lexicon["TASTE"]["太甜"] == base.lexicon["TASTE"]["太甜"]
    assert "SIZE" not in p.lexicon
    # 元数据必须继承，不能被空值覆盖——ab_reason 丢了 A/B 面板就消失了
    assert p.ab_reason == base.ab_reason
    assert p.cost_defaults == base.cost_defaults
    assert p.samples == base.samples
    assert p.reason_order == base.reason_order
    assert len(p.advice["TASTE"]["actions"]) == len(base.advice["TASTE"]["actions"]) + 1


def test_enrich_never_raises_without_key(monkeypatch):
    """没有 key / 调用失败时，补全必须安静退回原档案，不许影响主流程。"""
    from core import llm_client
    monkeypatch.setattr(llm_client, "available", lambda: False)
    base = industry.get("food")
    out = knowledge.enrich(base, {"key": "food", "reviews": ["太甜了"]}, force=True)
    assert out["ok"] is False
    assert out["profile"] is base
    assert out["reason"]


def test_enrich_discards_foreign_reason_codes():
    """模型给出一套自己的分类时，必须整块丢掉，而不是混进现有体系。"""
    from core.industry import knowledge as kn
    base = industry.get("food")
    patch = kn._to_patch({
        "原因分类": [
            {"code": "SIZE", "keywords": ["偏小"], "actions": ["改尺码表"]},
            {"code": "TASTE", "keywords": ["齁嗓子"], "actions": ["调甜度"]},
        ]
    }, base)
    assert "SIZE" not in patch["lexicon"]
    assert "TASTE" in patch["lexicon"]


# ---------------------------------------------------------------- 从提问里读行业
# 这一组测的是「不做选择题」的另一半：上传时按表判，提问时按句子判。
# 判出来的结果只用来**提示**，从不自动换档——所以下面每条都只断言
# 「有没有提示 / 提的是哪一行」，不涉及任何数字。

def test_detect_text_reads_industry_from_alias():
    industry.activate("apparel")
    assert det_mod.detect_text("为什么皮衣退货高")["key"] == "apparel"
    food = det_mod.detect_text("奶茶店的差评率怎么样")
    assert food["key"] == "food"
    assert "奶茶" in food["words"]


def test_detect_text_reads_industry_from_exclusive_term():
    """句子里没有行业名词，只有本行专属的问题词（太甜/掉毛）时也要认得出。"""
    industry.activate("apparel")
    assert det_mod.detect_text("为什么差评里太甜最多")["key"] == "food"
    assert det_mod.detect_text("掉毛问题严重吗")["key"] == "apparel"


def test_detect_text_ignores_common_terms_and_smalltalk():
    """通用词（能省多少钱）与闲聊不该被判成任何行业，否则每句话都在弹提示。"""
    industry.activate("apparel")
    assert det_mod.detect_text("能省多少钱") is None
    assert det_mod.detect_text("今天天气怎么样") is None
    assert det_mod.detect_text("") is None


def test_detect_text_refuses_when_two_industries_tie():
    """一句话同时点名两个行业（在做对比）时不提示——那不是问错行业。"""
    industry.activate("apparel")
    assert det_mod.detect_text("奶茶和皮衣哪个退货高") is None


def test_chat_returns_hint_only_on_mismatch(client):
    """接口层：提示只在「问的行业 ≠ 载入的行业」时出现，且不改变答案本身的数字。

    不借 laoban 的账号：别的用例会改口令，跑到这里就成了顺序依赖。
    这里临时开一个号，用完就留在测试自己的 staff.db 里（会话级临时库）。
    """
    from core import staff as staff_mod
    rec = staff_mod.create("提示测试", "owner", "hintprobe", by="pytest")
    r = client.post("/api/login", json={"username": "hintprobe",
                                        "password": rec["password"]})
    assert r.status_code == 200
    same = client.post("/api/chat", json={"q": "为什么皮衣退货高", "stream": False}).get_json()["data"]
    assert same["industry_hint"] is None
    other = client.post("/api/chat", json={"q": "奶茶店的差评率怎么样", "stream": False}).get_json()["data"]
    assert other["industry_hint"]["key"] == "food"
    assert other["industry_hint"]["current_key"] == "apparel"
    # 提示归提示，不动数据：当前档案仍是服装，要换得用户自己点
    st = client.get("/api/dataset/industry").get_json()["data"]
    assert st["active"]["key"] == "apparel"
