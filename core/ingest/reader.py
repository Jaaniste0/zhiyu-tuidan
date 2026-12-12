"""
读取层：把一份不知道是什么编码、什么分隔符的表格文件，变成一个 DataFrame。

只做这一件事——不认列名、不改类型、不算业务。这样它坏掉时能立刻判断
是「文件读不进来」还是「读进来了但字段对不上」，不用在一个 300 行的函数里找。

要解决的真实麻烦
    平台导出的文件格式不可控：
        · 编码：UTF-8 / UTF-8-BOM / GB18030 / GBK 都遇到过，
          商家用 Excel 另存一下就从 UTF-8 变成 GBK 了
        · 分隔符：逗号、制表符、分号、竖线都见过，还有 xlsx
        · 坏行：几万行的表里夹一两行多一个逗号，直接抛异常会整份读失败
"""

from __future__ import annotations

import io
from typing import Optional

import pandas as pd

#: 依次尝试的编码。gb18030 放在 gbk 前面：它是 gbk 的超集，能多认几个生僻字
ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")
SEPARATORS = (",", "\t", ";", "|")


def read_table(raw, filename: str = "") -> pd.DataFrame:
    """读 csv / tsv / xlsx，返回全字符串的 DataFrame。

    全部按 dtype=str 读：先别让 pandas 猜类型。它会把「001」猜成 1、
    把「3-5」猜成日期，等到后面要按订单号去重时才发现对不上。
    类型转换放在 schema 层显式做，出错时知道是哪一列。
    """
    name = (filename or "").lower()
    buf = raw if hasattr(raw, "read") else io.BytesIO(raw if isinstance(raw, bytes) else str(raw).encode("utf-8"))

    last: Optional[Exception] = None
    if name.endswith((".xlsx", ".xls", ".xlsm")):
        try:
            return pd.read_excel(buf, dtype=str)
        except Exception as e:  # noqa: BLE001
            last = e
            try:
                buf.seek(0)
            except Exception:  # noqa: BLE001
                buf = io.BytesIO(raw if isinstance(raw, bytes) else b"")

    data = buf.read() if hasattr(buf, "read") else raw
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("无法读取文件内容：既不是二进制也不是文本")

    # 扩展名是 `.tsv` 就先试制表符：商家按扩展名另存出来的文件，分隔符不该靠猜。
    order = list(SEPARATORS)
    if name.endswith((".tsv", ".tab")) and "\t" in order:
        order.remove("\t")
        order.insert(0, "\t")

    # 只有一列的解析结果先存着但不立刻返回。以前这里是「sep 是逗号就直接收」，
    # 于是一份 tab 分隔的表被逗号切成一列、又被当成合法结果返回——
    # 报错是「缺少必需列: is_return（文件里可用的列：订单编号\t下单时间\t…）」，
    # 列名之间全是制表符，一眼就知道切错了，可当时已经没机会再试。
    # 现在改成：先找能切出多列的组合，全都切不出来才认「这文件本来就是单列」。
    single: Optional[pd.DataFrame] = None
    for enc in ENCODINGS:
        for sep in order:
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=sep, dtype=str,
                                 engine="python", on_bad_lines="skip")
            except Exception as e:  # noqa: BLE001
                last = e
                continue
            if df.shape[1] == 0:
                continue
            if df.shape[1] > 1:
                return df
            if single is None:
                single = df
    if single is not None:
        return single
    raise ValueError(f"无法解析文件（已试 {len(ENCODINGS)} 种编码 × {len(order)} 种分隔符）：{last}")
