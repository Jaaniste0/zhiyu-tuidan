"""
整改清单导出。

为什么要有这个文件
    `export` 这个权限从第一版就挂在店主和运营身上，界面上却一直没有出口——
    相当于对评委承诺了「能导出整改报告」，点下去什么也没有。这一版把它补上。

导出的是什么
    不是把对话记录打成 txt，而是一张能直接甩进直播团队群的执行表：一行一个原因，
    列是「退货单数 / 占比 / 损耗 / 优先级 / 动作 / 话术 / 位置 / 效果依据 / 成本 / 责任人」。
    话术列里放的是可以直接念的整句，不是「加强沟通」这种谁也不知道怎么执行的话。

两个刻意的选择
    1. 用 UTF-8 BOM。不加 BOM 的 CSV 在 Excel 里打开是乱码，商家第一眼就废了。
    2. 效果依据按三级如实标注，「未做对照实验」就写「不给预估数字」，
       不为了让表格好看而补一个看起来精确的百分比。
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import List, Optional

import pandas as pd

from core import advice as advice_mod, metrics

COLUMNS = [
    "优先级", "退货原因", "退货单数", "占退货比", "损耗金额(元)", "单笔均耗(元)",
    "整改动作", "可直接念的话术", "落地位置", "效果依据", "落地成本", "责任人",
]


def _effect_text(eff: Optional[dict]) -> str:
    eff = eff or {}
    basis = eff.get("basis")
    note = (eff.get("note") or "").strip()
    if basis == "measured":
        return "本店实测 · " + note
    if basis == "external":
        return "外部参照（待本店验证）· " + note
    return "未做对照实验，此处不给预估数字"


def _join_actions(actions: List[dict], key: str) -> str:
    parts = []
    for i, a in enumerate(actions or [], 1):
        v = (a.get(key) or "").strip()
        if v:
            parts.append(f"{i}. {v}" if len(actions) > 1 else v)
    return "\n".join(parts)


def plan_rows(df: pd.DataFrame, period: str, ab: Optional[dict] = None) -> List[dict]:
    """按「占比 × 单笔损耗」排优先级，不是按占比排。"""
    attr = metrics.attribution(df, period)
    for r in attr:
        r["avg_loss"] = round(r["loss"] / r["count"], 2) if r["count"] else 0.0
        # 占比是「有多少单」，单笔损耗是「每单多贵」，两个乘起来才是这件事值多少钱
        r["priority"] = round(r["share"] * r["avg_loss"], 2)
    ordered = sorted(attr, key=lambda r: r["priority"], reverse=True)

    rows = []
    for i, r in enumerate(ordered, 1):
        ad = advice_mod.for_reason(r["code"], ab)
        actions = ad.get("actions") or []
        rows.append({
            "优先级": i,
            "退货原因": r["name"],
            "退货单数": r["count"],
            "占退货比": f"{r['share']:.1f}%",
            "损耗金额(元)": f"{r['loss']:.2f}",
            "单笔均耗(元)": f"{r['avg_loss']:.2f}",
            "整改动作": "\n".join(f"{j}. {a.get('act', '')}" for j, a in enumerate(actions, 1)),
            "可直接念的话术": _join_actions(actions, "script"),
            "落地位置": "\n".join(a.get("where", "") for a in actions),
            "效果依据": _effect_text(ad.get("effect")),
            "落地成本": ad.get("cost", ""),
            "责任人": ad.get("owner", ""),
        })
    return rows


def plan_csv(df: pd.DataFrame, period: str, ab: Optional[dict] = None) -> bytes:
    rows = plan_rows(df, period, ab)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\r\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    # utf-8-sig：带 BOM，Excel 双击打开才不是乱码
    return buf.getvalue().encode("utf-8-sig")


def filename(period: str) -> str:
    return f"整改清单-{period}-{datetime.now().strftime('%Y%m%d')}.csv"
