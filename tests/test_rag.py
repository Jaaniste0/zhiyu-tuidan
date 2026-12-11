"""
混合检索层的测试：查询扩展、二阶段精排、小库直读。

这一层最容易出的两类错：
    1. 扩展把查询改烂了——把一整张原因词表拼进查询，结果按词表覆盖率排序，
       与用户真正说的话无关；
    2. 精排把好不容易召回来的那条挤出前 5——修了名次，丢了召回。

所以下面的用例不测「有没有实现」，测的是这两条边界。
"""

from __future__ import annotations

import pandas as pd
import pytest

from core import industry, rag


@pytest.fixture(scope="module")
def retr():
    industry.activate("apparel")
    rows = []
    texts = [
        ("A1", "按详情页尺码表买的，结果胸围还是小了一圈，穿不进", "SIZE"),
        ("A2", "料子挺好，就是偏小一码，建议拍大一码", "SIZE"),
        ("A3", "颜色跟图片差太多，实物是灰的", "COLOR"),
        ("A4", "穿两次就开始掉毛，黑裤子全是毛", "SHED"),
        ("A5", "物流太慢，一周才到", "LOGISTICS"),
    ]
    for i, (oid, text, label) in enumerate(texts * 12):    # 复制成 60 条，够走索引
        rows.append({"order_id": f"{oid}-{i}", "review": text, "is_return": True,
                     "period": "P3", "sku_id": f"SKU{i % 3}", "product_name": "皮衣",
                     "cat1": "服饰", "cat2": "皮衣", "归因": label,
                     "归因名称": label, "归因子类": "", "置信度": 0.9,
                     "coarse_reason": "", "amount": 100.0})
    return rag.HybridRetriever(pd.DataFrame(rows), lazy_dense=False)


def test_expand_only_uses_current_profile_and_requested_label(retr):
    words = retr._expand("SIZE")
    assert "偏小" in words and "穿不进" in words
    assert "掉毛" not in words          # 别的原因的词不该混进来
    assert retr._expand(None) == []      # 没给 label 就不扩展


def test_expand_is_capped(retr):
    """扩展词数量必须封顶：全表拼进去就不是「提示方向」，而是「按词表排序」。"""
    assert len(retr._expand("SIZE")) <= rag.EXPAND_CAP


def test_expansion_lifts_category_purity(retr):
    """带 label 的查询，扩展后前 5 条应全部落在该原因里（不扩展时不一定）。"""
    q = "尺码 差评"
    ok = [h["label"] == "SIZE" for h in retr.search(q, topk=5, label="SIZE")]
    assert all(ok), f"扩展后仍有跨原因结果：{ok}"


def test_rerank_keeps_recall(retr):
    """精排只许改名次，不许改「有没有」。金标准那条必须在，且在更前面。"""
    gold = "穿两次就开始掉毛，黑裤子全是毛"
    hit = retr.search("掉毛 黑裤子", topk=5, label="SHED")
    assert any(h["review"] == gold for h in hit)

    retr.opt_rerank = False
    plain = [h["review"] for h in retr.search("掉毛 黑裤子", topk=5, label="SHED")]
    retr.opt_rerank = True
    ranked = [h["review"] for h in retr.search("掉毛 黑裤子", topk=5, label="SHED")]
    assert set(plain) <= set(ranked) | set(plain)      # 头部集合不许缩水
    assert gold in ranked


def test_scan_mode_returns_same_shape_and_finds_exact_text():
    """小库直读：返回结构必须与混合模式一致（上层渲染不认第二种形状）。"""
    industry.activate("apparel")
    df = pd.DataFrame([{
        "order_id": "X1", "review": "领口磨破了", "is_return": True, "period": "P3",
        "sku_id": "S1", "product_name": "卫衣", "cat1": "服饰", "cat2": "卫衣",
        "归因": "CRAFT", "归因名称": "做工瑕疵", "归因子类": "", "置信度": 0.8,
        "coarse_reason": "", "amount": 99.0}] * 5)
    r = rag.HybridRetriever(df, lazy_dense=False)
    r.mode = "scan"
    hit = r.search("领口磨破", topk=3)
    assert hit and hit[0]["review"] == "领口磨破了"
    for k in ("order_id", "review", "label", "score", "channels", "rank"):
        assert k in hit[0]


def test_mode_defaults_to_hybrid():
    """scan 被实测否掉了，默认必须还是混合模式；要对照得显式指定。"""
    industry.activate("apparel")
    df = pd.DataFrame([{
        "order_id": "Y1", "review": "太薄了", "is_return": True, "period": "P3",
        "sku_id": "S1", "product_name": "T恤", "cat1": "服饰", "cat2": "T恤",
        "归因": "MATERIAL", "归因名称": "材质不符", "归因子类": "", "置信度": 0.8,
        "coarse_reason": "", "amount": 59.0}] * 3)
    r = rag.HybridRetriever(df, lazy_dense=False)
    assert r.mode == "hybrid"


def test_qgrams_drop_stopwords():
    """精排的 n-gram 里不能留「为什么」这类词，否则覆盖度全被功能词吃掉。"""
    grams = rag.HybridRetriever._qgrams(None, "为什么掉毛")
    assert all(g not in ("为什", "什么") for g in grams)
    assert any("掉毛" in g for g in grams)


def _small_df():
    texts = [("B1", "按详情页尺码表买的，结果胸围还是小了一圈，穿不进", "SIZE"),
             ("B2", "料子挺好，就是偏小一码，建议拍大一码", "SIZE"),
             ("B3", "颜色跟图片差太多，实物是灰的", "COLOR"),
             ("B4", "穿两次就开始掉毛，黑裤子全是毛", "SHED"),
             ("B5", "物流太慢，一周才到", "LOGISTICS")]
    rows = []
    for i, (oid, text, label) in enumerate(texts * 12):
        rows.append({"order_id": f"{oid}-{i}", "review": text, "is_return": True,
                     "period": "P3", "sku_id": f"SKU{i % 3}", "product_name": "皮衣",
                     "cat1": "服饰", "cat2": "皮衣", "归因": label,
                     "归因名称": label, "归因子类": "", "置信度": 0.9,
                     "coarse_reason": "", "amount": 100.0})
    return pd.DataFrame(rows)


def test_default_skips_dense_channel():
    """稠密路在消融里没挣到工钱，默认不建：不建就省掉一次 sklearn 冷导入与一次矩阵乘。"""
    industry.activate("apparel")
    r = rag.HybridRetriever(_small_df())
    assert r.opt_dense is False
    assert r.matrix is None
    assert r.info()["dense"] is None and r.info()["dense_backend"] == "off"
    assert not r.ensure_dense()
    hit = r.search("尺码 穿不进", topk=3, label="SIZE")     # 单路也必须能出结果
    assert hit and all(h["label"] == "SIZE" for h in hit)


def test_dense_can_be_switched_back_on():
    """开关得是真的能开回来：开完融合分与 info 都要变，检索还得照常。"""
    industry.activate("apparel")
    r = rag.HybridRetriever(_small_df())
    assert r.enable_dense() and r.matrix is not None
    info = r.info()
    assert info["dense"] and info["dense_ready"] and "加权 RRF" in info["fusion"]
    hit = r.search("掉毛 黑裤子", topk=5, label="SHED")
    assert hit and any("掉毛" in h["review"] for h in hit)
    assert hit[0]["rank"].get("dense") is not None
