"""
上传前先备份：整份替换是不可逆的，而「不可逆」这件事必须由代码保证，不靠小心。

为什么要有这一层
    上传接口默认是 replace：商家点「重新导入」，上一次的 7,380 行就被整份覆盖，
    中间没有任何一步可以说「等等，那份还没导出来」。真出过一次——一个只有
    表头的 1 行 CSV 顶掉了整份演示集，只能靠重建才回来。所以把「先拷一份」
    写进流程，而不是写进操作规范：规范会被跳过，代码不会。

为什么拷数据库文件而不是导出 CSV
    CSV 是给眼睛看的，不是给回滚用的。宽表里 `归因通道`、`混因` 这类列是
    JSON / list，落成 CSV 就是 Python repr，再传回去解析不出来；而且读回来
    要走一遍完整的列名映射与归因，恢复一次比重新上传还慢。
    直接用 SQLite 的在线备份 API 拷一份 .db，恢复就是把它拷回 data/dataset.db——
    一步、可验证、连索引和 meta 一起回来。WAL 里有未合并的页也没关系，
    备份 API 拿到的是事务一致快照，`shutil.copy` 则可能拷到半截。

保留策略
    只留最近 KEEP 份。商家一周导一次，留二十份够回溯五个月；不清理的话
    每次上传都多一份几十 MB 的文件，最后把磁盘吃满——备份把人救回来的前提
    是它自己别成为事故。
"""

from __future__ import annotations

import os
import sqlite3
import time
from typing import Optional

from core.settings import DATA_DIR

#: 备份落在 data/ 下，和数据集库同一个盘。运维只要挂一块盘给 data/，
#: 备份就跟着走了，不需要第二套配置。
BACKUP_DIR = os.path.join(DATA_DIR, "backup")


def _dir() -> str:
    """实际使用的目录。ZY_BACKUP_DIR 是给测试留的口子：测试的库在临时目录里，
    备份却写进真实的 data/backup/ 的话，跑一次 pytest 就在工作区留一堆快照。"""
    return os.environ.get("ZY_BACKUP_DIR") or BACKUP_DIR

#: 保留份数。除了数量，单份的体积也是要看的——见 prune() 的说明。
KEEP = 20


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def snapshot(store, rows: int, tag: str = "dataset") -> dict:
    """把当前库整份拷到 data/backup/，返回 {path, rows, bytes, at, ok, note}。

    非文件型后端（以后接的 MySQL / OSS）没有文件可拷，退化成 CSV 导出；
    导不出来也不阻断上传——备份失败要如实说，但不能替用户决定「那就不传了」。
    """
    d = _dir()
    os.makedirs(d, exist_ok=True)
    at = time.strftime("%Y-%m-%d %H:%M:%S")
    path = os.path.join(d, f"{tag}-{_stamp()}-{rows}.db")

    src = getattr(store, "path", None)
    if src and os.path.exists(src) and src != ":memory:":
        try:
            _copy_sqlite(src, path)
            out = {"ok": True, "path": path, "rows": int(rows), "at": at,
                   "bytes": os.path.getsize(path), "kind": "sqlite"}
            out["note"] = "整库快照，恢复时拷回 data/dataset.db 即可"
            prune()
            return out
        except Exception as e:  # noqa: BLE001
            # 拷库失败还有一条路：导出 CSV。它恢复不了归因，但至少数据还在。
            return _csv_fallback(store, rows, tag, at, e)

    return _csv_fallback(store, rows, tag, at, None)


def _copy_sqlite(src: str, dst: str) -> None:
    """在线备份，不用 shutil.copy。

    src.backup(dst) 走 SQLite 自己的备份协议：读事务拿到的是一致快照，
    WAL 里未 checkpoint 的页也会被带过去。文件级拷贝在 WAL 模式下
    可能得到一个缺最后几笔的库——备份看起来成功了，回滚时才发现少了数据。
    """
    s = sqlite3.connect(src, timeout=10.0)
    d = sqlite3.connect(dst)
    # 先看原库有多少空闲页：库里删过数据（退回演示集、整份换小表）时会留成片的空页，
    # 拷出来的文件按页数走，实测 2 行的库拷出 3.8 MB，看着像备份坏了。
    # 但 VACUUM 要重写整份副本（7,380 行 93 ms，拷贝本身才 49 ms），
    # 所以只在空闲页够多（>256 页 ≈ 1 MB）时才压——没有空页的库压了也白压。
    try:
        free = int(s.execute("PRAGMA freelist_count").fetchone()[0] or 0)
    except sqlite3.Error:
        free = 0
    try:
        s.backup(d)
        if free > 256:
            try:
                d.execute("VACUUM")
            except sqlite3.Error:
                pass   # 压不动不影响这份备份可用
    finally:
        d.close()
        s.close()


def _csv_fallback(store, rows: int, tag: str, at: str, err: Optional[Exception]) -> dict:
    """拷不了文件就导 CSV。只保证「数据还在」，不保证能一键回滚。"""
    path = os.path.join(_dir(), f"{tag}-{_stamp()}-{rows}.csv")
    try:
        df = store.load()
        if df is None:
            return {"ok": False, "path": "", "rows": 0, "at": at,
                    "note": "存储里没有数据，无需备份"}
        df.to_csv(path, index=False, encoding="utf-8-sig")
        prune()
        out = {"ok": True, "path": path, "rows": int(len(df)), "at": at,
               "bytes": os.path.getsize(path), "kind": "csv"}
        out["note"] = "导出为 CSV（含归因派生列，供核对；回滚请重新上传原始文件）"
        if err is not None:
            out["note"] += f"；整库拷贝失败：{err.__class__.__name__}"
        return out
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "path": "", "rows": int(rows), "at": at,
                "note": f"备份失败：{e.__class__.__name__}，本次上传照常生效"}


def prune(keep: int = KEEP) -> int:
    """只留最近 keep 份，返回删掉的个数。按修改时间倒序，不看文件名。"""
    try:
        files = [os.path.join(_dir(), f) for f in os.listdir(_dir())
                 if f.endswith((".db", ".csv"))]
    except OSError:
        return 0
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    n = 0
    for p in files[keep:]:
        try:
            os.remove(p)
            n += 1
        except OSError:
            pass
    return n


__all__ = ["BACKUP_DIR", "KEEP", "snapshot", "prune"]
