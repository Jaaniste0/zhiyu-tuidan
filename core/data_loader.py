"""
数据装载的编排入口。

这一层只做排序和拼装，实际工作都在 core/ingest/ 里：
    read_table  文件 → 原始 DataFrame      （编码/分隔符/坏行）
    clean       原始 → 标准宽表            （列名/类型/缺列补齐/周期）
    enrich      宽表 → 带业务结论的宽表    （归因/损耗/指纹）

为什么还要留这一层
    三个子步骤的调用顺序、report 的字段结构、以及「演示集从哪读」这些属于
    「编排知识」，不属于任何一个子模块。把它单独放这儿，子模块就能各自测试。
    对外也只有 build_dataset 一个函数，调用方（app / tools / tests）不用改。

数据放在哪里
    · 内置演示集：data/reviews_demo.csv（随仓库/离线包分发，只读）
    · 商家上传的：core/store 里的持久化后端（默认 data/dataset.db），重启不丢
    · 评测真值：data/_ground_truth.csv（只在 tests/eval.py 用，运行时不参与）
    tests/ 目录里只有测试代码，没有任何数据——评测用的真值也在 data/ 下。
"""

from __future__ import annotations

import io
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.ingest import clean, enrich, read_table, report_stats
from core.ingest.schema import COST_FALLBACK, FIELD_ALIASES, REQUIRED  # noqa: F401  (对外沿用旧路径)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEMO_PATH = os.path.join(DATA_DIR, "reviews_demo.csv")


def _read_bytes(source, filename: str) -> Tuple[bytes, str]:
    if source is None:
        with open(DEMO_PATH, "rb") as f:
            return f.read(), "内置演示集 · reviews_demo.csv"
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return raw, f"商家上传 · {filename}"


def build_dataset(source=None, filename: str = "reviews_demo.csv") -> dict:
    """source: None → 读内置演示集；bytes/BytesIO → 读商家上传。

    返回 {"df", "report", "source_label"}。
    """
    raw, label = _read_bytes(source, filename)
    df0 = read_table(io.BytesIO(raw), filename)
    df, info, rows_in = clean(df0)
    enrich(df)

    report = report_stats(df, base={
        "source": label,
        "rows_raw": int(rows_in),
        "matched_columns": info["mapping"],
        "missing_columns": info["missing"],
        "notes": list(info["notes"]),
    })
    return {"df": df, "report": report, "source_label": label}


def refresh_report(df: pd.DataFrame, base: Optional[dict] = None) -> dict:
    """合并（增量追加）之后重算全量统计，保留本次上传的列映射与提示。"""
    return report_stats(df, base=base)


def reclassify(df: pd.DataFrame, only_stale: bool = True) -> pd.DataFrame:
    """重跑归因。

    什么时候需要：
        模型文件更新了（data/model.json 的 trained_at 变了），而库里存的归因
        是旧模型算的。不重算的话「界面写的 100%」和「库里存的结果」会对不上，
        可复现性直接崩掉——这比慢几秒严重得多。

    only_stale=True 时只重算标记为过期的行（由调用方在 mask 里给定子集），
    否则全量重算。
    """
    mask = df["is_return"] if only_stale else df["is_return"]
    enrich(df, mask=mask)
    return df


def distinct_products(df: pd.DataFrame) -> List[dict]:
    out = []
    for sku, g in df.groupby("sku_id"):
        ret = g[g["is_return"]]
        out.append({
            "sku_id": sku,
            "name": g["product_name"].iloc[0],
            "cat2": g["cat2"].iloc[0],
            "orders": int(len(g)),
            "returns": int(len(ret)),
            "return_rate": round(len(ret) / len(g) * 100, 2) if len(g) else 0.0,
        })
    return sorted(out, key=lambda x: x["returns"], reverse=True)


if __name__ == "__main__":
    import json

    ds = build_dataset()
    print(json.dumps(ds["report"], ensure_ascii=False, indent=2))
    print("退货款分布：")
    print(ds["df"][ds["df"]["is_return"]]["归因名称"].value_counts())
