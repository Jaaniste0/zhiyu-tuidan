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

    for enc in ENCODINGS:
        for sep in SEPARATORS:
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=sep, dtype=str,
                                 engine="python", on_bad_lines="skip")
                # 只有一列、而分隔符不是逗号 → 分隔符猜错了，继续试；
                # 如果连逗号都只切出一列，那这份文件本身可能就是单列（或者不是表格）
                if df.shape[1] <= 1 and sep != ",":
                    continue
                if df.shape[1] == 0:
                    continue
                return df
            except Exception as e:  # noqa: BLE001
                last = e
    raise ValueError(f"无法解析文件（已试 {len(ENCODINGS)} 种编码 × {len(SEPARATORS)} 种分隔符）：{last}")
