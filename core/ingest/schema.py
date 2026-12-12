"""
结构层：把各平台五花八门的列名和写法，归一成一套标准字段与类型。

这一层不碰业务判断（谁是主因、损耗多少），只回答三个问题：
    这列叫什么？该是什么类型？缺了怎么办？
所以它可以在没有分类器、没有模型的情况下单独测试。

归一的三件事
    1. 列名：抖店叫「订单编号」，快手小店叫「订单号」，自建 ERP 叫 order_id，
       Excel 另存还可能带 BOM 或全角空格。别名表 + 去空白小写后比对。
    2. 类型：退货标识有 是/否/1/0/Y/N/TRUE/已退货 八种写法；
       金额带「¥」「元」；价格区间写成「199-299」。
    3. 缺列：成本列缺失很常见，缺了按基线补齐，并且必须写进校验报告——
       绝不悄悄填 0。前者是「我按假设补了，你知道一下」，后者是「我让数字凭空变小」。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

#: 标准字段 → 可能的导出列名。顺序即优先级：先命中的先赢。
FIELD_ALIASES: Dict[str, List[str]] = {
    "order_id": ["订单编号", "订单号", "子订单编号", "order_id", "orderno"],
    "order_time": ["下单时间", "支付时间", "订单创建时间", "order_time"],
    "sku_id": ["商品id", "商品编号", "商家编码", "sku_id", "产品id", "品项id"],
    "product_name": ["商品名称", "商品标题", "货品名称", "product_name",
                     "商品名", "菜品名称", "品项名称"],
    "cat1": ["一级类目", "类目", "主营类目", "cat1", "品类", "大类"],
    "cat2": ["二级类目", "子类目", "叶子类目", "cat2", "小类"],
    "amount": ["成交金额", "实付金额", "订单金额", "支付金额", "amount", "订单实收"],
    "qty": ["购买数量", "数量", "件数", "qty", "杯数", "份数"],
    "is_return": ["是否退货", "是否退款", "退货标识", "是否差评", "是否投诉",
                  "是否问题", "有差评", "is_return", "is_bad"],
    "coarse_reason": ["退货原因", "退款原因", "售后原因", "退货理由",
                      "差评原因", "问题原因", "投诉原因", "coarse_reason"],
    "review": ["评价内容", "评价", "评论内容", "买家评价", "review_text", "评论"],
    "rating": ["评分", "星级", "评价星级", "rating", "评价分数"],
    "has_image": ["是否带图", "带图", "有无图片", "has_image"],
    "vendor": ["物流商", "快递公司", "承运商", "vendor", "配送方", "配送商"],
    "campaign": ["直播场次", "场次", "直播场次名称", "campaign",
                 "门店活动", "活动名称", "营销活动"],
    "ship_cost": ["退货物流成本", "退货运费", "退回运费", "配送费", "运费", "ship_cost",
                  "配送成本"],
    "pack_cost": ["包装成本", "包装费", "包材成本", "pack_cost"],
    "depr_cost": ["二次销售折价", "折价", "折损", "退款金额", "赔付金额", "depr_cost",
                  "重做成本", "报废成本", "重做报废成本", "重做/报废成本"],
    "cs_cost": ["客服处理成本", "客服成本", "售后人力成本", "cs_cost", "客服工时成本"],
    "period": ["数据周期", "周期", "数据区间", "period", "统计周期"],
    "ab_group": ["实验分组", "分组", "ab_group"],
}

#: 少了这两个字段，整个分析无从谈起，直接拒绝
REQUIRED = ["is_return", "review"]

#: 成本列缺失时的基线（元/单）。补齐动作会逐项写进 report["notes"]
COST_FALLBACK = {"ship_cost": 9.5, "pack_cost": 3.2, "depr_cost": 0.0, "cs_cost": 5.0}

NUMERIC_COLS = ("amount", "qty", "rating", "ship_cost", "pack_cost", "depr_cost", "cs_cost")
TEXT_COLS = ("review", "coarse_reason", "product_name", "sku_id", "cat1", "cat2",
             "vendor", "campaign", "period", "ab_group", "order_id")

_TRUE = {"是", "y", "yes", "true", "1", "已退货", "退款", "退货", "1.0"}
_FALSE = {"否", "n", "no", "false", "0", "未退货", "0.0", "未退款", ""}


def norm_col(c: str) -> str:
    """列名归一：去 BOM、去全角空格、去首尾空白、转小写。"""
    return str(c).replace("\ufeff", "").replace("\u3000", "").strip().lower()


def map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str], List[str]]:
    """按别名表挑出标准列。返回 (标准列子集, 命中映射, 缺失的标准字段)。"""
    lookup = {}
    for col in df.columns:
        lookup.setdefault(norm_col(col), col)

    mapping: Dict[str, str] = {}
    used = set()
    for std, aliases in FIELD_ALIASES.items():
        # 标准名本身也当别名兜底：有的系统导出就是英文表头（review / sku_id）。
        # 不接受自己才能读的表没有意义。
        for a in list(aliases) + [std]:
            key = norm_col(a)
            if key in lookup and lookup[key] not in used:
                mapping[std] = lookup[key]
                used.add(lookup[key])
                break

    out = pd.DataFrame()
    for std, src in mapping.items():
        out[std] = df[src]
    missing = [k for k in FIELD_ALIASES if k not in mapping]
    return out, mapping, missing


def to_bool(v) -> Optional[bool]:
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    return None


def to_num(s: pd.Series, default: float = 0.0) -> pd.Series:
    """抽出数字。「¥199」「199元」「1,299」都能落地；「199-299」取第一个数。"""
    v = pd.to_numeric(s.astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
    return v.fillna(default)


def clean(df0: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, int]:
    """把原始表变形成标准宽表。

    返回 (df, info, rows_in)。info 里有 mapping / missing / notes / unknown_flag，
    上层拼进 report 直接展示给商家——「系统认成了哪几列」必须让人能核对。
    """
    rows_in = len(df0)
    df, mapping, missing = map_columns(df0)
    df = df.reset_index(drop=True)

    notes: List[str] = []
    if missing:
        notes.append("未识别到列：" + "、".join(missing))

    for req in REQUIRED:
        if req not in df.columns:
            raise ValueError(
                f"缺少必需列：{req}（文件里可用的列：{'、'.join(map(str, df0.columns))}）")

    # 整行全空的记录直接丢掉。Excel 另存出来的 CSV 末尾常留一行「,,,,,,」，
    # pandas 会把它读成一条真实记录：评价为空、退货标识认不出来。后果有两个——
    # 一是「1 行退货标识无法识别」这种提示凭空出现，商家以为自己表坏了；
    # 二是这一行会作为一条「正常单」进退货率的分母，把率算低。
    #
    # 判据要先把空值归一：read_table 用 dtype=str 读进来，空格子是 NaN 而不是 ""，
    # 而 pandas 的 string dtype 会把它保留成 <NA>——直接拿 str 比 "" 一个都匹配不上
    # （这条写错过一次：`astype(str)` 之后取到的仍是 <NA>，过滤静默失效）。
    _s = df.astype("string").fillna("")
    _norm = _s.apply(lambda c: c.str.strip().str.lower())
    _blank_cell = _s.eq("") | _norm.isin(["nan", "none", "nat", "null"])
    blank = _blank_cell.all(axis=1)
    n_blank = int(blank.sum())
    if n_blank:
        df = df[~blank].reset_index(drop=True)
        notes.append(f"发现 {n_blank} 行整行为空，已跳过")

    flag = df["is_return"].map(to_bool)
    unknown = int(flag.isna().sum())
    if unknown:
        notes.append(f"{unknown} 行退货标识无法识别，按「未退货」处理")
    df["is_return"] = flag.fillna(False).astype(bool)

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = to_num(df[col], 1.0 if col == "qty" else 0.0)
        else:
            df[col] = COST_FALLBACK.get(col, 1.0 if col == "qty" else 0.0)

    # 成本列补齐：整列缺失按基线，个别空值也按基线。
    # 每一处都写进 notes，不静默处理。
    # 补齐用的基线此刻还是「通用零售」口径；等识别出行业后，
    # data_loader 会用该行业的成本结构覆盖一次（apply_cost_defaults）。
    cost_filled: List[str] = []
    for col in ("ship_cost", "pack_cost", "depr_cost", "cs_cost"):
        if mapping.get(col) is None:
            df[col] = COST_FALLBACK[col]
            cost_filled.append(col)
            notes.append(f"「{col}」列缺失，已按基线 {COST_FALLBACK[col]} 元/单补齐")
        else:
            blank = (df[col] == 0) & df["is_return"]
            n_blank = int(blank.sum())
            if n_blank:
                fill = COST_FALLBACK.get(col, 0.0)
                if fill:
                    df.loc[blank, col] = fill
                    notes.append(f"「{col}」有 {n_blank} 行空值，按基线补齐")

    for col in TEXT_COLS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(str).replace({"nan": "", "None": ""}).fillna("")

    if "order_time" not in df.columns:
        df["order_time"] = ""
    df["order_time"] = pd.to_datetime(df["order_time"], errors="coerce")

    df.loc[df["product_name"] == "", "product_name"] = df["sku_id"]

    # 周期：导出没有「数据周期」列时，按下单时间自然周切。
    # 这是必要的兜底——很多中小商家导出来的表就是没有周期字段。
    if df["period"].eq("").all():
        if df["order_time"].notna().any():
            t0 = df["order_time"].min()
            df["period"] = ((df["order_time"] - t0).dt.days // 7 + 1).map(lambda w: f"W{w}")
            notes.append("导出无「数据周期」列，已按下单时间自然周切分")
        else:
            df["period"] = "ALL"

    info = {"mapping": mapping, "missing": missing, "notes": notes,
            "unknown_flag": unknown, "cost_filled": cost_filled}
    return df, info, rows_in


_COST_KEY = {"ship_cost": "ship", "pack_cost": "pack", "depr_cost": "depr", "cs_cost": "cs"}


def apply_cost_defaults(df: pd.DataFrame, info: Dict, defaults: Dict[str, float],
                        industry_name: str = "") -> Dict:
    """识别出行业之后，把「按通用基线补齐」的成本列换成该行业的成本结构。

    为什么必须换：服装的单笔退货损耗是「运费 + 折价」，奶茶店是「退款 + 重做」，
    量级差一倍以上。沿用前者的基线，会让奶茶店的月节省被算成服装的数字。
    只覆盖「本次确实由系统补齐」的那几列；商家自己填过的列一律不动。
    """
    filled = [c for c in (info.get("cost_filled") or []) if c in df.columns]
    if not filled or not defaults:
        return info
    changed = []
    for col in filled:
        v = defaults.get(_COST_KEY.get(col, ""))
        if v is None or v <= 0:
            continue
        df[col] = float(v)
        changed.append(f"{_COST_KEY[col]}={v}")
    if not changed:
        return info
    # 把「按通用基线补齐」那几行换成一句带行业名的说明，避免两套口径同时出现
    info["notes"] = [n for n in info["notes"] if "已按基线" not in n]
    info["notes"].append(
        f"成本列缺失，已按「{industry_name or '本行业'}」的成本结构补齐："
        + "、".join(changed) + "（元/单）")
    return info
