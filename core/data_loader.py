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

顺序里有一处不能换：**先识别行业，再跑归因**
    归因用的原因体系与关键词表来自行业档案。识别必须在 enrich 之前完成，
    否则一份奶茶表会先被服装档案归因一遍，得到的结论既错又没法回溯。
    所以 build_dataset 的固定顺序是：读 → 清洗 → 识别行业 → 按行业补成本 → 归因。

数据放在哪里
    · 内置演示集：data/reviews_demo.csv（服装）、data/reviews_demo_food.csv（茶饮）
    · 商家上传的：core/store 里的持久化后端（默认 data/dataset.db），重启不丢
    · 评测真值：data/_ground_truth.csv（只在 tests/eval.py 用，运行时不参与）
    tests/ 目录里只有测试代码，没有任何数据——评测用的真值也在 data/ 下。
"""

from __future__ import annotations

import io
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core import industry
from core.industry import detect as industry_detect
from core.ingest import clean, enrich, read_table, report_stats
from core.ingest import schema
from core.ingest.schema import COST_FALLBACK, FIELD_ALIASES, REQUIRED  # noqa: F401  (对外沿用旧路径)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEMO_PATH = os.path.join(DATA_DIR, "reviews_demo.csv")
DEMO_FOOD_PATH = os.path.join(DATA_DIR, "reviews_demo_food.csv")

#: 演示集 → 期望行业。只用于「用户没上传、系统自己挑演示集」这一条路径：
#: 有演示集时不必靠猜，直接按它自带的行业挂档案，还能顺便把识别逻辑的
#: 判断结果对照着看（见 report["industry"]["decided_by"] == "demo"）。
DEMOS = {
    "apparel": (DEMO_PATH, "内置演示集 · reviews_demo.csv"),
    "food": (DEMO_FOOD_PATH, "内置演示集 · reviews_demo_food.csv"),
}

# 演示集自带招牌。服装那份是按账号里这家店（海宁许村暖野家纺）造的数，
# 所以留空表示「沿用账号店名」；茶饮那份换一块招牌，免得顶栏是家纺、
# 正文讲的是奶茶，看着像数据装错了。
DEMO_STORE = {
    "apparel": "",
    "food": "海宁许村 · 暖野茶饮（演示店）",
}


def _read_bytes(source, filename: str) -> Tuple[bytes, str]:
    if source is None:
        with open(DEMO_PATH, "rb") as f:
            return f.read(), DEMOS["apparel"][1]
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return raw, f"商家上传 · {filename}"


def load_demo(key: str = "apparel") -> Tuple[bytes, str]:
    """读一份内置演示集。key 不存在时退回服装那份。"""
    path, label = DEMOS.get(key) or DEMOS["apparel"]
    if not os.path.exists(path):           # 茶饮演示集可能没随包分发
        path, label = DEMOS["apparel"]
    with open(path, "rb") as f:
        return f.read(), label


def apply_industry(df: pd.DataFrame, key: str, source: str = "manual") -> industry.Profile:
    """把某个行业的档案挂上去（切换归因表与建议库）。"""
    p = industry.get(key)
    industry.set_active(p)
    return p


def build_dataset(source=None, filename: str = "reviews_demo.csv",
                  industry_key: Optional[str] = None) -> dict:
    """source: None → 读内置演示集；bytes/BytesIO → 读商家上传。

    industry_key 给定时跳过自动识别（用户手动选过行业）；
    None 则从数据里识别。返回 {"df", "report", "source_label", "industry"}。
    """
    raw, label = _read_bytes(source, filename)
    df0 = read_table(io.BytesIO(raw), filename)
    df, info, rows_in = clean(df0)

    # 空表在这里就拦住，别让它走到写库那一步。
    # 「只有表头」的导出很常见（商家按条件筛了一遍、结果一条没有），
    # 以前它会以 mode=replace 成功落库：响应写「替换了 0 条」，库里原来的数据
    # 被清空，看板变成一屏零。虽然覆盖前有备份能救回来，但没人会觉得这是正常结局。
    if len(df) == 0:
        raise ValueError(
            f"表里没有数据行（读到 {rows_in} 行，清洗后 0 行）。"
            "如果是筛选后导出的，请确认筛选条件；原来的数据没有被改动。")

    if industry_key:
        prof = industry.get(industry_key)
        det = {"key": prof.key, "name": prof.name, "confidence": 1.0,
               "decided_by": "manual", "scores": [], "evidence": ["由用户指定"],
               "note": "行业由用户指定，未做自动识别"}
        industry.set_active(prof)
    else:
        det = industry_detect.detect(df)
        prof = industry.get(det["key"])
        industry.set_active(prof)

    info = schema.apply_cost_defaults(df, info, prof.cost_defaults, prof.name)
    enrich(df)

    report = report_stats(df, base={
        "source": label,
        "rows_raw": int(rows_in),
        "matched_columns": info["mapping"],
        "missing_columns": info["missing"],
        "notes": list(info["notes"]),
        "industry": {**det, "profile": prof.public()},
        "industry_key": prof.key,
    })
    return {"df": df, "report": report, "source_label": label, "industry": det}


def refresh_report(df: pd.DataFrame, base: Optional[dict] = None) -> dict:
    """合并（增量追加）之后重算全量统计，保留本次上传的列映射与提示。"""
    return report_stats(df, base=base)


def reclassify(df: pd.DataFrame, industry_key: Optional[str] = None,
               only_stale: bool = True) -> pd.DataFrame:
    """重跑归因。

    什么时候需要：
        模型文件更新了（data/model.json 的 trained_at 变了），而库里存的归因
        是旧模型算的。不重算的话「界面写的 100%」和「库里存的结果」会对不上，
        可复现性直接崩掉——这比慢几秒严重得多。

    industry_key 必须传：库里存的归因是按某个行业档案算的，重启后如果当前
    档案不是那一份（默认挂的是服装），重算会把奶茶的「太甜」判成服装的原因。
    """
    if industry_key:
        industry.set_active(industry.get(industry_key))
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
