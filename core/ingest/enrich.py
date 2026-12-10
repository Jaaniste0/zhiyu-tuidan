"""
计算层：在标准宽表上加业务结论——归因、单均损耗、数据指纹。

和 schema 层的分工
    schema 只让「数据能读进来、类型对得上」，不知道任何业务概念；
    enrich 拿到的已经是干净宽表，负责跑分类器、算钱、出指纹。
    所以调整归因策略（换模型、调阈值）只会动这个文件，
    改字段口径（多认一个平台列名）只会动 schema，两边不会互相牵连。

为什么把归因单独抽成函数
    它有两个调用方，语义不同：
        build_dataset  新上传一份文件 → 全量算
        启动恢复        库里的结果用的模型版本和当前不一致 → 重算
    早先这段逻辑写死在 build_dataset 里，第二种场景只能整份重新导入，
    而「模型升级后线上结论自动跟上」是必须支持的事，否则可复现性会崩。
"""

from __future__ import annotations

import hashlib
import logging
from typing import Iterable, List, Optional

import pandas as pd

from core import classifier

log = logging.getLogger("zyt.enrich")

#: 归因写回的列。顺序即 dict 插入顺序，方便按批对齐。
ATTR_COLS = ("归因", "归因名称", "归因子类", "置信度", "归因证据", "归因通道",
             "混因", "归因依据")

#: 每批归因多少行。不是性能优化，是日志与失败边界：
#: 大文件出错时能知道卡在第几批，而不是「整个导入失败」一句话。
BATCH = 20000


def _blank_columns(df: pd.DataFrame) -> None:
    """把归因列填成「非退货行」该有的样子。"""
    n = len(df)
    defaults = {"归因": "", "归因名称": "", "归因子类": "", "置信度": 0.0,
                "归因依据": "rule"}
    for c in ATTR_COLS:
        if c in defaults:
            df[c] = [defaults[c]] * n
        elif c == "归因通道":
            df[c] = [{} for _ in range(n)]
        else:
            df[c] = [[] for _ in range(n)]


def apply_attribution(df: pd.DataFrame, mask: Optional[pd.Series] = None) -> pd.DataFrame:
    """对退货行跑归因，写回 ATTR_COLS。原地修改并返回同一对象。

    mask: 只对其中为 True 的行归因。None = 全部退货行。
          重算场景会传「归因依据标记为过期」的子集，避免二十万行白跑一遍。
    """
    if mask is None:
        mask = df["is_return"]
    mask = mask.fillna(False).to_numpy(dtype=bool)
    n_all = len(df)
    for c in ATTR_COLS:
        if c not in df.columns:
            _blank_columns(df)
            break

    # 保持「非目标行」原有值不变：只在目标行上覆盖。
    # 用 Python 列表做临时缓冲，而不是 df[c].to_numpy()——后者在 pandas 的
    # copy-on-write 下是只读视图，按索引赋值会抛 assignment destination is read-only。
    targets = [i for i, hit in enumerate(mask) if hit]
    if not targets:
        return df

    buf = {c: (df[c].tolist() if c in df.columns else [None] * n_all) for c in ATTR_COLS}

    total = len(targets)
    for start in range(0, total, BATCH):
        idx = targets[start:start + BATCH]
        cols = classifier.classify_many(
            df["review"].to_numpy()[idx],
            df["coarse_reason"].to_numpy()[idx],
            df["cat1"].to_numpy()[idx],
        )
        for c in ATTR_COLS:
            values = cols[c]
            cell = buf[c]
            for pos, i in enumerate(idx):
                cell[i] = values[pos]
        if total > BATCH:
            log.info("归因进度 %d/%d 行", min(start + BATCH, total), total)

    for c, cell in buf.items():
        df[c] = cell
    df["置信度"] = pd.to_numeric(df["置信度"], errors="coerce").fillna(0.0)
    return df


def add_cost(df: pd.DataFrame) -> pd.DataFrame:
    """单均损耗 = 运费 + 包装 + 折价 + 客服。缺列按 0 补，不让它抛异常。"""
    parts = [c for c in ("ship_cost", "pack_cost", "depr_cost", "cs_cost") if c in df.columns]
    df["单均损耗"] = df[parts].sum(axis=1) if parts else 0.0
    return df


def fingerprint(df: pd.DataFrame) -> str:
    """把「哪些单、哪个周期、什么原因、退没退」压成一个 12 位摘要。

    用途只有一个：证明「同一份数据跑出来的是同一个结果」。
    先按列排序再算，所以导出时行序被打乱不影响；只取与结论有关的几列，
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


def enrich(df: pd.DataFrame, mask: Optional[pd.Series] = None) -> pd.DataFrame:
    """一次跑完派生列：归因 + 损耗 + 指纹。"""
    _blank_columns(df)
    apply_attribution(df, mask)
    add_cost(df)
    return df


def report_stats(df: pd.DataFrame, base: Optional[dict] = None) -> dict:
    """基于宽表重算统计数据，保留 base 里的列映射与提示。

    单独抽出来是为了「增量追加」：追加后要一份覆盖全量的报表，
    但「这次上传认出了哪几列、缺了哪几列」必须保留本次的，不能拿合并后的糊上去。
    """
    base = dict(base or {})
    periods: List[str] = []
    for p in df.get("period", pd.Series(dtype=str)).tolist():
        if p and p not in periods:
            periods.append(p)
    conf = pd.to_numeric(df.get("置信度", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    mixed = df.get("混因", pd.Series(dtype=object))
    out = {
        "rows": int(len(df)),
        "returns": int(df["is_return"].sum()) if "is_return" in df else 0,
        "return_rate": round(float(df["is_return"].mean()) * 100, 2) if len(df) else 0.0,
        "periods": periods,
        "products": int(df["sku_id"].nunique()) if "sku_id" in df else 0,
        "low_conf": int(((conf > 0) & (conf < 0.5)).sum()),
        "mixed": int(sum(1 for m in mixed if isinstance(m, (list, tuple)) and m)),
        "fingerprint": fingerprint(df),
    }
    out.update({k: v for k, v in base.items() if k not in out})
    return out
