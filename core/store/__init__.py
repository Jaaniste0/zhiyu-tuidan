"""
存储层的入口：选哪个后端、单例、以及给未来的云后端留的注册位。

怎么切后端
    ZY_STORAGE=sqlite      （默认）本地单文件，单机部署够用
    ZY_STORAGE=mysql       预留：接阿里云 RDS
    ZY_STORAGE=oss         预留：把宽表分片扔对象存储，本地只留索引

    新增一个后端只要两步：
        1. 写一个类继承 core.store.base.ReviewStore，实现那五个方法
        2. 在本文件 register("mypg", lambda: MyPgStore(...))
    业务代码（app.py / data_loader / rag / agent）一行都不用改——
    这就是把存储抽出来的全部意义。

为什么默认不是 MySQL
    一个商家一台 ECS 的规模下，RDS 带来的收益（多机上锁、在线扩容）
    还没到需要付运维成本的时候，而 SQLite 让「离线包双击就能跑」这件事成立。
    等真要上多实例了，换后端是一小时的事，现在提前接上只会多一套要连的对象。
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Dict, Optional

from core.settings import DATA_DIR
from core.store.base import ReviewStore
from core.store.sqlite_store import SqliteStore

# 默认落在 data/ 下，和演示集、账号库放一起：整个 data/ 目录就是要备份的东西，
# 部署时挂一块云盘给它即可（见 docs/DEPLOY.md）。
DEFAULT_DB = os.path.join(DATA_DIR, "dataset.db")

#: 后端注册表。第三方（比如以后接 RDS）在这里加一行即可。
BACKENDS: Dict[str, Callable[[], ReviewStore]] = {
    "sqlite": lambda: SqliteStore(os.environ.get("ZY_DB_PATH") or DEFAULT_DB),
}

_LOCK = threading.Lock()
_INSTANCE: Optional[ReviewStore] = None


def register(name: str, factory: Callable[[], ReviewStore]) -> None:
    """注册一个后端。已存在则覆盖，方便测试里替换成内存实现。"""
    with _LOCK:
        BACKENDS[name.lower()] = factory


def get_store() -> ReviewStore:
    """当前后端（单例）。首次调用时按 ZY_STORAGE 决定。"""
    global _INSTANCE
    if _INSTANCE is not None:
        return _INSTANCE
    with _LOCK:
        if _INSTANCE is None:
            name = (os.environ.get("ZY_STORAGE") or "sqlite").strip().lower()
            factory = BACKENDS.get(name)
            if factory is None:
                raise RuntimeError(
                    f"未知的存储后端 ZY_STORAGE={name}；可选：{'、'.join(sorted(BACKENDS))}")
            _INSTANCE = factory()
    return _INSTANCE


def reset_store() -> None:
    """丢掉单例，下次 get_store() 重新建。测试与「切换数据目录」时用。"""
    global _INSTANCE
    with _LOCK:
        _INSTANCE = None


__all__ = ["ReviewStore", "SqliteStore", "BACKENDS", "get_store", "register",
           "reset_store", "DEFAULT_DB"]
