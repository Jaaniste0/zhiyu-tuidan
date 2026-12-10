"""
装载子模块：读文件 → 归一结构与类型 → 算业务结论，三步各一个文件。

    reader.py   只管把文件读成 DataFrame（编码、分隔符、xlsx）
    schema.py   只管列名与类型，不懂业务
    enrich.py   只管业务计算（归因、损耗、指纹），输入已是干净宽表

对外入口仍是 core.data_loader.build_dataset，它负责按顺序调用这三步。
分层的实际好处是排错快：文件读不进来找 reader，字段认错找 schema，
数字算得不对找 enrich——不用在一个函数里逐行读。
"""

from core.ingest.enrich import (  # noqa: F401
    add_cost,
    apply_attribution,
    enrich,
    fingerprint,
    report_stats,
)
from core.ingest.reader import read_table  # noqa: F401
from core.ingest.schema import (  # noqa: F401
    COST_FALLBACK,
    FIELD_ALIASES,
    REQUIRED,
    clean,
    map_columns,
    norm_col,
    to_bool,
    to_num,
)

__all__ = [
    "read_table", "clean", "map_columns", "norm_col", "to_bool", "to_num",
    "enrich", "apply_attribution", "add_cost", "fingerprint", "report_stats",
    "FIELD_ALIASES", "REQUIRED", "COST_FALLBACK",
]
