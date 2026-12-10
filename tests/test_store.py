"""
存储层测试：存进去、取出来、别丢东西；重复传不翻倍；重启还在。

这份文件不测「归因算得对不对」（那是 tests/eval.py 的事），也不测接口
（tests/test_api.py）。它盯的是三件只有持久化才会暴露的事：

    1. 类型往返。归因证据是 list、归因通道是 dict，存进 SQLite 是 JSON 文本，
       读回来必须还是 list/dict。这个顺序错一次（先 json.loads 再 astype(str)）
       整张表的证据就会变成字符串，而后面所有代码都会静默地按字符串处理它。
    2. 去重。真实企业是「每周导一次上个月的全量」，不去重就翻倍。
    3. 重启。换一个进程/换一个 store 实例读同一个文件，内容必须完全一致——
       这正是「重启不用重算归因」这句话的实测依据。

跑法：
    .venv/Scripts/python -m pytest tests/test_store.py -q
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from core import store as store_mod
from core.store import SqliteStore


def _df(rows=None) -> pd.DataFrame:
    """构造一张最小的「已归因宽表」。列不全没关系，store 会补齐。"""
    rows = rows or [
        {"order_id": "A001", "sku_id": "PG-2001", "product_name": "植鞣皮衣",
         "is_return": True, "period": "P3", "amount": 899.0,
         "review": "尺码偏小，穿不下", "归因": "SIZE", "归因名称": "尺码预期偏差",
         "归因证据": ["尺码偏小", "穿不下"], "归因通道": {"rule": 1.0},
         "混因": [], "单均损耗": 100.0},
        {"order_id": "A002", "sku_id": "PG-2001", "product_name": "植鞣皮衣",
         "is_return": False, "period": "P3", "amount": 899.0,
         "review": "挺好的", "归因": "", "归因名称": "",
         "归因证据": [], "归因通道": {}, "混因": [], "单均损耗": 0.0},
        {"order_id": "A003", "sku_id": "PG-2002", "product_name": "羊毛围巾",
         "is_return": True, "period": "P2", "amount": 199.0,
         "review": "色差太大", "归因": "COLOR", "归因名称": "色差预期",
         "归因证据": ["色差"], "归因通道": {"model": 0.8}, "混因": ["CRAFT"],
         "单均损耗": 20.0},
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def store(tmp_path):
    return SqliteStore(str(tmp_path / "t.db"))


# ------------------------------------------------------------------ 读回来一样
def test_roundtrip_keeps_types(store):
    store.save(_df(), {"source": "单元测试", "model_sig": "x|y|1.0"})
    df = store.load()

    assert df is not None
    assert len(df) == 3
    # list 和 dict 必须还原成 list 和 dict，不能变成字符串
    assert isinstance(df["归因证据"].iloc[0], list)
    assert df["归因证据"].iloc[0] == ["尺码偏小", "穿不下"]
    assert isinstance(df["归因通道"].iloc[0], dict)
    assert df["归因通道"].iloc[0] == {"rule": 1.0}
    assert df["混因"].iloc[2] == ["CRAFT"]
    # 布尔列不能被写成 0/1 或 "1"
    assert df["is_return"].dtype == bool
    assert bool(df["is_return"].iloc[0]) is True
    # 数值列
    assert df["amount"].iloc[0] == pytest.approx(899.0)
    assert df["单均损耗"].iloc[1] == pytest.approx(0.0)


def test_empty_store_returns_none(store):
    """空库返回 None 而不是空表：调用方靠这个区分「没数据」和「有数据但零行」。"""
    assert store.load() is None
    assert store.count() == 0
    assert store.health()["ready"] is False


def test_meta_roundtrip(store):
    store.save(_df(), {"source": "商家上传 · shop.csv", "model_sig": "a|b|1.0"})
    m = store.meta()
    assert m["source"] == "商家上传 · shop.csv"
    assert m["model_sig"] == "a|b|1.0"
    assert m["rows"] == 3
    assert m["mode"] == "replace"
    assert "updated_at" in m


# -------------------------------------------------------------------- 去重
def test_append_dedupes_by_order_id(store):
    store.save(_df())

    # 同一份再传一次：一条都不该新增
    assert store.append(_df()) == 0
    assert store.count() == 3

    # 混一条新订单进去：只加这一条
    extra = pd.concat([_df(), pd.DataFrame([{
        "order_id": "A004", "sku_id": "PG-2001", "period": "P3",
        "is_return": True, "review": "掉毛严重"}])], ignore_index=True)
    assert store.append(extra) == 1
    assert store.count() == 4


def test_append_without_order_id_uses_content_hash(store):
    """真实导出里订单号可能整列缺失。此时按内容哈希去重，重传同样不会翻倍。"""
    rows = [{"sku_id": "PG-2001", "period": "P3", "review": "尺码偏小",
             "coarse_reason": "描述不符", "is_return": True}]
    df = pd.DataFrame(rows)
    store.save(df)
    assert store.count() == 1
    assert store.append(df) == 0
    assert store.count() == 1

    # 内容有任何一处不同就是另一条
    df2 = pd.DataFrame([dict(rows[0], review="色差明显")])
    assert store.append(df2) == 1
    assert store.count() == 2


def test_save_replaces_everything(store):
    store.save(_df())
    store.save(_df()[:1])
    assert store.count() == 1


def test_clear(store):
    store.save(_df(), {"source": "x"})
    store.clear()
    assert store.count() == 0
    assert store.load() is None
    assert store.meta() == {}


# -------------------------------------------------------------------- 重启
def test_new_instance_reads_same_file(tmp_path):
    """换一个实例（等价于重启进程）读同一个文件，内容一致——重启不用重算归因。"""
    path = str(tmp_path / "t.db")
    SqliteStore(path).save(_df(), {"source": "restart"})

    again = SqliteStore(path)
    df = again.load()
    assert df is not None and len(df) == 3
    assert again.meta()["source"] == "restart"
    assert again.periods() and sorted(again.periods()) == ["P2", "P3"]


def test_periods_distinct(store):
    store.save(_df())
    assert sorted(store.periods()) == ["P2", "P3"]


# -------------------------------------------------------------- 后端注册表
def test_unknown_backend_raises(monkeypatch):
    """ZY_STORAGE 写错要立刻报错，而不是悄悄退化成内存实现把数据弄丢。"""
    store_mod.reset_store()
    monkeypatch.setenv("ZY_STORAGE", "no_such_backend")
    with pytest.raises(RuntimeError) as e:
        store_mod.get_store()
    assert "no_such_backend" in str(e.value)
    store_mod.reset_store()


def test_register_custom_backend(monkeypatch, tmp_path):
    """给「以后接 RDS / OSS」留的口子必须真的能插进去。"""
    store_mod.reset_store()
    made = {}

    def factory():
        made["path"] = str(tmp_path / "custom.db")
        return SqliteStore(made["path"])

    store_mod.register("custom", factory)
    monkeypatch.setenv("ZY_STORAGE", "custom")
    try:
        st = store_mod.get_store()
        assert st is store_mod.get_store()          # 单例
        assert st.kind == "sqlite"                  # 用的是包了一层的 SqliteStore
        assert os.path.basename(made["path"]) == "custom.db"
    finally:
        store_mod.BACKENDS.pop("custom", None)
        store_mod.reset_store()


# ------------------------------------------------------------ 老库升级 / 规模
def test_old_db_without_key_table_is_backfilled(tmp_path):
    """上一版写出来的库没有 dedup_keys 表。升级后第一次打开要自动补齐，
    否则「重启后重传同一份文件」会把数据翻倍——这正是线上会遇到的那种升级。"""
    path = str(tmp_path / "t.db")
    SqliteStore(path).save(_df())

    import sqlite3
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE dedup_keys")   # 模拟旧版本
    conn.commit()
    conn.close()

    again = SqliteStore(path)               # 打开时补键
    assert again.append(_df()) == 0         # 同一份，一条不新增
    assert again.count() == 3


def test_scale_20k_rows(tmp_path):
    """两万行的存取与去重。这条不是测性能数字，是防「拼 SQL 变量超限」
    那类只在规模上才炸的问题重新回来——小表全绿、大表 500。"""
    n = 20000
    rows = [{"order_id": f"O{i:06d}", "sku_id": f"SKU{i % 50:03d}",
             "period": f"P{i % 5 + 1}", "is_return": i % 3 == 0,
             "review": f"第{i}条评价 尺码偏小", "amount": 100.0 + i % 7,
             "归因证据": ["尺码偏小"], "归因通道": {"rule": 1.0}, "混因": [],
             "单均损耗": 10.0} for i in range(n)]
    df = pd.DataFrame(rows)

    st = SqliteStore(str(tmp_path / "big.db"))
    st.save(df, {"source": "scale"})
    assert st.count() == n
    assert len(st.load()) == n
    # 整份重传：一条都不该进去
    assert st.append(df) == 0
    # 再补 500 条新的
    more = pd.DataFrame([dict(rows[0], order_id=f"N{i:06d}") for i in range(500)])
    assert st.append(more) == 500
    assert st.count() == n + 500

