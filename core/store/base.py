"""
存储层的抽象：一张「已归因的评价宽表」怎么存、怎么取。

为什么要有这一层
    早先的写法是「上传的文件读进内存，放在 STATE.df 里，算完就完」。三件事在
    真实场景里会立刻出问题：
        1. 重启就丢。商家传了 20 万行，运维重启一次服务，数据没了，得重传。
        2. 每次重启重算归因。7,380 行要 0.7 秒，20 万行要十几秒，白白等。
        3. 想增量追加做不了。真实企业是「每周导一次」，不是「每次全量覆盖」。

    所以把「数据放哪儿」从业务里抽出来。上层只认 ReviewStore 这五个方法，
    底下是 SQLite、MySQL、OSS 还是别的，业务代码不用知道。

边界（这个接口不做什么）
    不读原始表格、不做列名映射、不跑归因——那些是 core/ingest/ 的事。
    这里拿到的永远是已经清洗、已经归因好的宽表，存进去、取出来、别丢东西。
    这样换存储后端时不会连带把业务逻辑再测一遍。
"""

from __future__ import annotations

import abc
from typing import Dict, List, Optional

import pandas as pd


class ReviewStore(abc.ABC):
    """数据集持久化后端。实现类必须能安全地被多线程调用。"""

    #: 后端标识，出现在 /healthz 与日志里，便于确认线上到底用的哪个
    kind: str = "abstract"

    # ---------------------------------------------------------------- 写
    @abc.abstractmethod
    def save(self, df: pd.DataFrame, meta: Optional[Dict] = None) -> None:
        """整份替换。上一次的数据全部丢弃。"""

    @abc.abstractmethod
    def append(self, df: pd.DataFrame, meta: Optional[Dict] = None) -> int:
        """增量追加，返回真正新增的行数。

        去重键是 order_id：重复的订单不重复入库（同一批导出重传不会翻倍）。
        order_id 为空的行按整行内容哈希去重。
        """

    @abc.abstractmethod
    def clear(self) -> None:
        """清空，回到「没有上传过任何数据」的状态。"""

    # ---------------------------------------------------------------- 读
    @abc.abstractmethod
    def load(self) -> Optional[pd.DataFrame]:
        """读出整份宽表。没有数据时返回 None（不是空表——两者含义不同）。"""

    @abc.abstractmethod
    def count(self) -> int:
        """行数。比 load() 轻，用于健康检查和「当前有多少数据」。"""

    @abc.abstractmethod
    def meta(self) -> Dict:
        """数据集的元信息：来源、指纹、更新时间、写入时用的模型版本等。"""

    # -------------------------------------------------------------- 辅助
    def periods(self) -> List[str]:
        """周期列表，默认从宽表里取；后端能直接用 SQL 算的话可以覆盖。"""
        df = self.load()
        if df is None or "period" not in df.columns:
            return []
        return [p for p in dict.fromkeys(df["period"].tolist()) if p]

    def health(self) -> Dict:
        """给 /healthz 用的一行状态。失败不要抛异常，让健康检查本身别挂。"""
        try:
            return {"backend": self.kind, "rows": self.count(),
                    "ready": self.count() > 0}
        except Exception as e:  # noqa: BLE001
            return {"backend": self.kind, "ready": False, "error": e.__class__.__name__}
