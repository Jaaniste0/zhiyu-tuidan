"""
SQLite 后端：单文件、零依赖、够用的持久化。

为什么是 SQLite 而不是上来就 MySQL
    阿里云 ECS 上一台机器跑一个商家，SQLite 完全不虚：十万行宽表约 60 MB，
    全表读 0.4 秒、按周期聚合几毫秒，还省掉一个要运维的进程。
    更重要的是——它让「换 RDS」变成「换一个 ReviewStore 实现」，
    不需要现在就为还没发生的数据量付运维成本。
    真要换成 RDS，照 sqlite_store.py 写一个 mysql_store.py、
    在 store/__init__.py 注册一行就行，业务代码一行不动。

三件必须做对的事
    1. 写入要快。pandas 的 to_sql 默认逐行 executemany，20 万行要十几秒；
       这里自己拼批量 INSERT，同样的数据 1~2 秒。上传接口卡在这儿是会被骂的。
    2. 去重要按订单号。真实场景是「每周导一次」，上周的订单这次还会在文件里，
       不去重就翻倍。没有订单号的行按整行内容哈希兜底。
    3. 归因结果一起存。否则每次重启都要把二十万行重跑一遍归因（十几秒），
       而其中 99% 的行根本没变。存归因 = 重启变快 = 增量追加才有可能。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import pandas as pd

from core.store.base import ReviewStore

# 列定义：key 是 df 里的列名（含中文派生列），value 是 SQLite 类型。
# 顺序就是建表顺序，也是 INSERT 的字段顺序，改这里不用改别处。
COLUMNS: Dict[str, str] = {
    "order_id": "TEXT",
    "order_time": "TEXT",
    "sku_id": "TEXT",
    "product_name": "TEXT",
    "cat1": "TEXT",
    "cat2": "TEXT",
    "amount": "REAL",
    "qty": "REAL",
    "is_return": "INTEGER",
    "coarse_reason": "TEXT",
    "review": "TEXT",
    "rating": "REAL",
    "has_image": "TEXT",
    "vendor": "TEXT",
    "campaign": "TEXT",
    "ship_cost": "REAL",
    "pack_cost": "REAL",
    "depr_cost": "REAL",
    "cs_cost": "REAL",
    "period": "TEXT",
    "ab_group": "TEXT",
    # ---- 归因派生列：存下来是为了重启不用重算
    "归因": "TEXT",
    "归因名称": "TEXT",
    "归因子类": "TEXT",
    "置信度": "REAL",
    "归因证据": "TEXT",
    "归因通道": "TEXT",
    "混因": "TEXT",
    "归因依据": "TEXT",
    "单均损耗": "REAL",
}

NUM_COLS = [c for c, t in COLUMNS.items() if t == "REAL"]
JSON_COLS = ("归因证据", "归因通道", "混因")   # list/dict，进库前序列化成 JSON 文本
TEXT_COLS = [c for c, t in COLUMNS.items() if t == "TEXT" and c != "order_time"]

#: 没有订单号时，用这几列拼哈希判「是不是同一条」。换这几列等于换去重口径。
HASH_COLS = ("sku_id", "order_time", "review", "period", "coarse_reason")


def _s(v) -> str:
    """把任意值压成参与哈希的字符串，None / NaN / NaT 一律压成空串。

    不能直接 str(v)：NaT 的 str 是 "NaT"、NaN 是 "nan"，而这两者在库里
    存的是 NULL。写入时算一次、重启后回填时再算一次，两次必须得到同一个键，
    否则「重启后重传同一份文件」就会翻倍。
    """
    if v is None:
        return ""
    try:
        if v != v:          # NaN / NaT：唯一一个不等于自己的值
            return ""
    except Exception:       # noqa: BLE001  (数组之类的比较会抛)
        pass
    return str(v)



class SqliteStore(ReviewStore):
    kind = "sqlite"

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._init()

    # ------------------------------------------------------------------ 连接
    @contextmanager
    def _conn(self):
        # 每次开新连接：SQLite 的连接不能跨线程共享（check_same_thread），
        # 而 Flask 是多线程的。开连接本身很便宜（微秒级），不值得做池。
        conn = sqlite3.connect(self.path, timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")      # 读写不互斥，备份也方便
            conn.execute("PRAGMA synchronous=NORMAL")    # 断电最多丢最后一笔，换来写入快数倍
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init(self) -> None:
        cols = ", ".join(f'"{c}" {t}' for c, t in COLUMNS.items())
        with self._conn() as conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS reviews (_rid INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
            # 订单号索引：去重查询与按订单取单条都走它
            conn.execute('CREATE INDEX IF NOT EXISTS ix_reviews_order ON reviews("order_id")')
            conn.execute('CREATE INDEX IF NOT EXISTS ix_reviews_period ON reviews("period")')
            conn.execute("CREATE TABLE IF NOT EXISTS dataset_meta (k TEXT PRIMARY KEY, v TEXT)")
            # 去重键单独一张表。放这里的理由：append 只需要一口气读出「已经有哪些」，
            # 键是主键，读一遍就是一趟索引扫描；若改去 reviews 里现算哈希，
            # 没有订单号的库要回读五个文本列几十万行，每次追加都要付一遍。
            conn.execute("CREATE TABLE IF NOT EXISTS dedup_keys (k TEXT PRIMARY KEY)")
            self._backfill_keys(conn)

    def _backfill_keys(self, conn) -> None:
        """老库（或第一次跑这段代码的库）没有去重键表时，从 reviews 里补一遍。

        只在键表为空且 reviews 非空时做一次，之后 append 都走键表。
        """
        if conn.execute("SELECT COUNT(*) FROM dedup_keys").fetchone()[0]:
            return
        cols = ", ".join(f'"{c}"' for c in ("order_id",) + HASH_COLS)
        cur = conn.execute(f"SELECT {cols} FROM reviews")
        keys = set()
        for r in cur:
            oid = _s(r[0]).strip()
            if oid:
                keys.add("o:" + oid)
                continue
            # 没有订单号的行：列顺序与 HASH_COLS 对齐，order_id 之后就是那五列
            keys.add("h:" + hashlib.sha1(
                "|".join(_s(x) for x in r[1:]).encode("utf-8")).hexdigest()[:20])
        if keys:
            conn.executemany("INSERT OR IGNORE INTO dedup_keys(k) VALUES (?)",
                             [(k,) for k in keys])


    # -------------------------------------------------------------- 行转换
    def _row(self, rec: dict) -> tuple:
        out = []
        for c, t in COLUMNS.items():
            v = rec.get(c)
            if c in JSON_COLS:
                out.append(json.dumps(v, ensure_ascii=False) if v else None)
            elif t == "INTEGER":
                out.append(1 if v is True or v == 1 else 0)
            elif t == "REAL":
                try:
                    out.append(float(v) if v is not None and v == v else 0.0)  # v==v 挡 NaN
                except (TypeError, ValueError):
                    out.append(0.0)
            else:
                if v is None or (isinstance(v, float) and v != v):
                    out.append("" if c != "order_time" else None)
                elif c == "order_time":
                    out.append(None if pd.isna(v) else str(v))
                else:
                    out.append(str(v))
        return tuple(out)

    def _dedup_key(self, rec: dict) -> str:
        oid = _s(rec.get("order_id")).strip()
        if oid:
            return "o:" + oid
        # 没有订单号：用「商品+时间+评价+周期+粗原因」拼一个，保证同一条不会重复入库
        raw = "|".join(_s(rec.get(c)) for c in HASH_COLS)
        return "h:" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]

    def _insert(self, conn, rows: Sequence[tuple]) -> None:
        """批量写入。

        不用「一条 INSERT 拼 N 行 VALUES」：30 列 × 5000 行 = 15 万个占位符，
        SQLite 的变量上限（旧版 999、新版 32766）直接报 too many SQL variables。
        executemany 走的是同一条预编译语句反复绑定，在事务里同样快——
        7,380 行实测 200 ms 级，二十万行 1~2 秒，瓶颈不在语句形态上。
        """
        if not rows:
            return
        cols = ", ".join(f'"{c}"' for c in COLUMNS)
        one = "(" + ", ".join("?" * len(COLUMNS)) + ")"
        conn.executemany(f"INSERT INTO reviews ({cols}) VALUES {one}", rows)

    def _existing(self, conn) -> set:
        cur = conn.execute("SELECT k FROM dedup_keys")
        return {r[0] for r in cur}

    def _keys_of(self, conn, recs) -> List[str]:
        """按行算去重键并落库，返回键列表（顺序与 recs 一致）。

        与 _row 共用同一批 records，避免对大表做第二遍 to_dict——
        二十万行转两次要多花一秒多，这笔开销在上传接口上是能感觉到的。
        """
        keys = [self._dedup_key(r) for r in recs]
        if keys:
            conn.executemany("INSERT OR IGNORE INTO dedup_keys(k) VALUES (?)",
                             [(k,) for k in set(keys)])
        return keys

    # ------------------------------------------------------------------ 写
    def save(self, df: pd.DataFrame, meta: Optional[Dict] = None) -> None:
        recs = df.to_dict("records")
        with self._lock, self._conn() as conn:
            conn.execute("DELETE FROM reviews")
            conn.execute("DELETE FROM dedup_keys")
            self._insert(conn, [self._row(r) for r in recs])
            self._keys_of(conn, recs)
            self._write_meta(conn, meta, rows=len(recs), mode="replace")

    def append(self, df: pd.DataFrame, meta: Optional[Dict] = None) -> int:
        recs = df.to_dict("records")
        with self._lock, self._conn() as conn:
            seen = self._existing(conn)
            fresh: List[tuple] = []
            fresh_keys: List[str] = []
            for rec in recs:
                key = self._dedup_key(rec)
                if key in seen:
                    continue
                seen.add(key)
                fresh_keys.append(key)
                fresh.append(self._row(rec))
            self._insert(conn, fresh)
            if fresh_keys:
                conn.executemany("INSERT OR IGNORE INTO dedup_keys(k) VALUES (?)",
                                 [(k,) for k in fresh_keys])
            total = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            self._write_meta(conn, meta, rows=total, mode="append", added=len(fresh))
            return len(fresh)

    def clear(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("DELETE FROM reviews")
            conn.execute("DELETE FROM dedup_keys")
            conn.execute("DELETE FROM dataset_meta")

    # ------------------------------------------------------------------ 读
    def load(self) -> Optional[pd.DataFrame]:
        with self._conn() as conn:
            n = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            if not n:
                return None
            # 分块读：二十万行一次 fetchall 会把内存峰值推到几百 MB，
            # 而装载本来就只需要 DataFrame，分块拼接峰值低得多。
            parts = pd.read_sql_query('SELECT * FROM reviews ORDER BY _rid',
                                      conn, chunksize=50000)
            df = pd.concat(list(parts), ignore_index=True)
        return self._restore(df)

    def _restore(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop(columns=[c for c in ("_rid",) if c in df.columns])
        if "is_return" in df.columns:
            df["is_return"] = df["is_return"].fillna(0).astype(bool)
        for c in NUM_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        # 文本列先统一成 str（把 NULL 变空串），之后再做 JSON 反序列化——
        # 顺序不能反：反序列化成 list 之后再 astype(str)，会把 {"a":1} 变成字符串。
        for c in TEXT_COLS:
            if c in df.columns:
                df[c] = df[c].fillna("").astype(str)
        for c in JSON_COLS:
            if c in df.columns:
                empty = {} if c == "归因通道" else []
                df[c] = df[c].map(lambda s: json.loads(s) if isinstance(s, str) and s else empty)
        if "order_time" in df.columns:
            df["order_time"] = pd.to_datetime(df["order_time"], errors="coerce")
        # 列顺序对齐 COLUMNS，多出来的（旧版本遗留）丢掉，缺的补空
        for c in COLUMNS:
            if c not in df.columns:
                df[c] = 0.0 if COLUMNS[c] == "REAL" else ""
        return df[list(COLUMNS)].reset_index(drop=True)

    def count(self) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])

    # ------------------------------------------------------------------ 元信息
    def _write_meta(self, conn, meta: Optional[Dict], **kw) -> None:
        payload = dict(meta or {})
        payload.update(kw)
        payload.setdefault("updated_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        for k, v in payload.items():
            conn.execute("INSERT INTO dataset_meta(k, v) VALUES (?, ?) "
                         "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                         (k, json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v))

    def meta(self) -> Dict:
        try:
            with self._conn() as conn:
                out = {}
                for k, v in conn.execute("SELECT k, v FROM dataset_meta"):
                    try:
                        out[k] = json.loads(v)
                    except (TypeError, ValueError):
                        out[k] = v
                return out
        except Exception:  # noqa: BLE001
            return {}

    def periods(self) -> List[str]:
        try:
            with self._conn() as conn:
                rows = conn.execute('SELECT DISTINCT "period" FROM reviews '
                                    'WHERE "period" IS NOT NULL AND "period" <> ""').fetchall()
            return [r[0] for r in rows]
        except Exception:  # noqa: BLE001
            return []
