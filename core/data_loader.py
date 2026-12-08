"""
数据装载层：把商家导出的表格变成可归因、可计算的数据集。

要解决的真实麻烦（不是假想出来的）
    1. 平台导出的中文列名各家不一样：抖店叫「订单编号」，快手小店叫「订单号」，
       自建 ERP 可能叫 order_id，还夹杂全角空格。这里做别名归一。
    2. 编码不统一：GBK / UTF-8 / UTF-8-BOM 都遇到过，逐种试读，失败再降级 latin-1。
    3. 退货标识写法混乱：是 / 否 / 1 / 0 / Y / N / TRUE / 已退货。
    4. 成本列可能缺失：缺了就按基线参数补，并在校验报告里明确写「已按基线补齐」，
       绝不悄悄填 0。
"""

from __future__ import annotations

import hashlib
import io
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core import classifier

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEMO_PATH = os.path.join(DATA_DIR, "reviews_demo.csv")

# 标准字段 -> 可能的导出列名
FIELD_ALIASES: Dict[str, List[str]] = {
    "order_id": ["订单编号", "订单号", "子订单编号", "order_id", "orderno"],
    "order_time": ["下单时间", "支付时间", "订单创建时间", "order_time"],
    "sku_id": ["商品id", "商品编号", "商家编码", "sku_id"],
    "product_name": ["商品名称", "商品标题", "货品名称", "product_name"],
    "cat1": ["一级类目", "类目", "主营类目", "cat1"],
    "cat2": ["二级类目", "子类目", "叶子类目", "cat2"],
    "amount": ["成交金额", "实付金额", "订单金额", "支付金额", "amount"],
    "qty": ["购买数量", "数量", "件数", "qty"],
    "is_return": ["是否退货", "是否退款", "退货标识", "is_return"],
    "coarse_reason": ["退货原因", "退款原因", "售后原因", "退货理由", "coarse_reason"],
    "review": ["评价内容", "评价", "评论内容", "买家评价", "review_text"],
    "rating": ["评分", "星级", "评价星级", "rating"],
    "has_image": ["是否带图", "带图", "有无图片", "has_image"],
    "vendor": ["物流商", "快递公司", "承运商", "vendor"],
    "campaign": ["直播场次", "场次", "直播场次名称", "campaign"],
    "ship_cost": ["退货物流成本", "退货运费", "退回运费", "ship_cost"],
    "pack_cost": ["包装成本", "包装费", "包材成本", "pack_cost"],
    "depr_cost": ["二次销售折价", "折价", "折损", "depr_cost"],
    "cs_cost": ["客服处理成本", "客服成本", "售后人力成本", "cs_cost"],
    "period": ["数据周期", "周期", "数据区间", "period"],
    "ab_group": ["实验分组", "分组", "ab_group"],
}

REQUIRED = ["is_return", "review"]

# 缺列时按基线补齐的成本参数（元/单），补齐动作会写进校验报告
COST_FALLBACK = {"ship_cost": 9.5, "pack_cost": 3.2, "depr_cost": 0.0, "cs_cost": 5.0}

_TRUE = {"是", "y", "yes", "true", "1", "已退货", "退款", "退货", "1.0"}
_FALSE = {"否", "n", "no", "false", "0", "未退货", "0.0", "未退款", ""}


def _norm_col(c: str) -> str:
    return str(c).replace("\ufeff", "").replace("\u3000", "").strip().lower()


def _read_any(buf, filename: str) -> pd.DataFrame:
    """多编码 × 多分隔符嗅探。xlsx 走 openpyxl。"""
    name = (filename or "").lower()
    last_err: Optional[Exception] = None

    if name.endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(buf, dtype=str)
        except Exception as e:  # noqa: BLE001
            last_err = e
            buf.seek(0)

    raw = buf.read() if hasattr(buf, "read") else buf
    if isinstance(raw, str):
        raw = raw.encode("utf-8")

    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        for sep in (",", "\t", ";", "|"):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=sep, dtype=str,
                                 engine="python", on_bad_lines="skip")
                # 单列且列名含分隔符 → 分隔符猜错了，继续试
                if df.shape[1] <= 1 and sep != ",":
                    continue
                return df
            except Exception as e:  # noqa: BLE001
                last_err = e
    raise ValueError(f"无法解析文件：{last_err}")


def _map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str], List[str]]:
    lookup = {}
    for col in df.columns:
        lookup.setdefault(_norm_col(col), col)
    mapping: Dict[str, str] = {}
    used = set()
    for std, aliases in FIELD_ALIASES.items():
        # 标准名本身也作为别名兜底：有的系统导出就是英文表头（review / sku_id），
        # 不接受自己才能读的表没有意义。
        for a in list(aliases) + [std]:
            key = _norm_col(a)
            if key in lookup and lookup[key] not in used:
                mapping[std] = lookup[key]
                used.add(lookup[key])
                break
    out = pd.DataFrame()
    for std, src in mapping.items():
        out[std] = df[src]
    missing = [k for k in FIELD_ALIASES if k not in mapping]
    return out, mapping, missing


def _to_bool(v) -> Optional[bool]:
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    return None


def _to_num(s: pd.Series, default: float = 0.0) -> pd.Series:
    v = pd.to_numeric(s.astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
    return v.fillna(default)


def build_dataset(source=None, filename: str = "reviews_demo.csv") -> dict:
    """
    source: None → 读内置演示集；bytes/BytesIO → 读商家上传。
    返回 {df, report, kpis, periods, source_label}
    """
    if source is None:
        with open(DEMO_PATH, "rb") as f:
            raw = f.read()
        label = "内置演示集 · reviews_demo.csv"
    else:
        raw = source.read() if hasattr(source, "read") else source
        label = f"商家上传 · {filename}"

    df0 = _read_any(io.BytesIO(raw), filename)
    rows_in = len(df0)
    df, mapping, missing = _map_columns(df0)
    df = df.reset_index(drop=True)

    notes: List[str] = []
    if missing:
        notes.append("未识别到列：" + "、".join(missing))

    for req in REQUIRED:
        if req not in df.columns:
            raise ValueError(f"缺少必需列：{req}（可用列：{'、'.join(map(str, df0.columns))}）")

    # 布尔化退货标识
    flag = df["is_return"].map(_to_bool)
    unknown = int(flag.isna().sum())
    if unknown:
        notes.append(f"{unknown} 行退货标识无法识别，按「未退货」处理")
    df["is_return"] = flag.fillna(False).astype(bool)

    # 数值列
    for col, default in (("amount", 0.0), ("qty", 1.0), ("rating", 0.0),
                         ("ship_cost", 0.0), ("pack_cost", 0.0),
                         ("depr_cost", 0.0), ("cs_cost", 0.0)):
        if col in df.columns:
            df[col] = _to_num(df[col], default)
        else:
            df[col] = COST_FALLBACK.get(col, default)

    # 成本列补齐（只在退货行上有意义）
    for col in ("ship_cost", "pack_cost", "depr_cost", "cs_cost"):
        src_col = mapping.get(col)
        if src_col is None:
            df[col] = COST_FALLBACK[col]
            notes.append(f"「{col}」列缺失，已按基线 {COST_FALLBACK[col]} 元/单补齐")
        else:
            blank = (df[col] == 0) & df["is_return"]
            n_blank = int(blank.sum())
            if n_blank:
                fill = COST_FALLBACK.get(col, 0.0)
                if fill:
                    df.loc[blank, col] = fill
                    notes.append(f"「{col}」有 {n_blank} 行空值，按基线补齐")

    for col in ("review", "coarse_reason", "product_name", "sku_id", "cat1", "cat2",
                "vendor", "campaign", "period", "ab_group", "order_id"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(str).replace({"nan": "", "None": ""}).fillna("")

    if "order_time" not in df.columns:
        df["order_time"] = ""
    df["order_time"] = pd.to_datetime(df["order_time"], errors="coerce")

    # 商品名兜底
    df.loc[df["product_name"] == "", "product_name"] = df["sku_id"]

    # ---- 归因（只对退货行跑，未退货行不参与原因分布）
    # 用布尔掩码取子集后批量归因，再整体写回列，避免逐行构造 Series。
    mask = df["is_return"].to_numpy()
    n_all = len(df)
    cols = classifier.classify_many(
        df["review"].to_numpy()[mask],
        df["coarse_reason"].to_numpy()[mask],
        df["cat1"].to_numpy()[mask],
    )
    blank = {"归因": "", "归因名称": "", "归因子类": "", "置信度": 0.0,
             "归因证据": lambda: [], "归因通道": lambda: {}, "混因": lambda: [],
             "归因依据": "rule"}
    for col in ("归因", "归因名称", "归因子类", "置信度", "归因证据", "归因通道",
                "混因", "归因依据"):
        empty = blank[col]
        if callable(empty):
            seq = [empty() for _ in range(n_all)]
        else:
            seq = [empty] * n_all
        values = cols[col]
        pos = 0
        for i, hit in enumerate(mask):
            if hit:
                seq[i] = values[pos]
                pos += 1
        df[col] = seq
    df["置信度"] = df["置信度"].astype(float)
    df["单均损耗"] = df[["ship_cost", "pack_cost", "depr_cost", "cs_cost"]].sum(axis=1)

    # 周期：导出没有「数据周期」列时，按订单时间自然周切分
    if df["period"].eq("").all():
        if df["order_time"].notna().any():
            t0 = df["order_time"].min()
            df["period"] = ((df["order_time"] - t0).dt.days // 7 + 1).map(lambda w: f"W{w}")
            notes.append("导出无「数据周期」列，已按下单时间自然周切分")
        else:
            df["period"] = "ALL"

    periods = list(dict.fromkeys([p for p in df["period"].tolist() if p]))
    report = {
        "source": label,
        "rows": int(len(df)),
        "rows_raw": int(rows_in),
        "returns": int(df["is_return"].sum()),
        "return_rate": round(float(df["is_return"].mean()) * 100, 2) if len(df) else 0.0,
        "periods": periods,
        "products": int(df["sku_id"].nunique()),
        "matched_columns": mapping,
        "missing_columns": missing,
        "low_conf": int(((df["置信度"] > 0) & (df["置信度"] < 0.5)).sum()),
        "mixed": int(sum(1 for m in df["混因"] if m)),
        "notes": notes,
        # 数据指纹：同一份导出重新导入应当得到同一个值，用来核对「跑的是不是同一份数据」
        "fingerprint": _fingerprint(df),
    }
    return {"df": df, "report": report, "source_label": label}


def _fingerprint(df: pd.DataFrame) -> str:
    """把「哪些单、哪个周期、什么原因、退没退」压成一个 12 位摘要。

    用途只有一个：证明「同一份数据」跑出来的是同一个结果。
    同样的导出重新导入，指纹必须一致——所以这里先按列排序再算，
    导出时行序被打乱也不影响；只取与结论有关的几列，
    平台多塞一个无关字段也不会让指纹漂移。
    """
    cols = [c for c in ("order_id", "sku_id", "period", "coarse_reason", "is_return")
            if c in df.columns]
    if not cols:
        return ""
    view = df[cols].astype(str).sort_values(by=cols, kind="mergesort")
    h = hashlib.sha256()
    for row in view.itertuples(index=False, name=None):
        h.update("\x1f".join(row).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()[:12]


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
    ds = build_dataset()
    import json
    print(json.dumps(ds["report"], ensure_ascii=False, indent=2))
    print("退货款分布：")
    print(ds["df"][ds["df"]["is_return"]]["归因名称"].value_counts())
