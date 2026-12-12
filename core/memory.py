"""
按账号隔离的长期记忆：老板交代过的事，下次还要记得；同事登录看不到。

为什么必须按账号分档
    「以后别再给我推物流那条」「我们主要卖羽绒服」——这类话是说给**这个人**
    听的，不是给这家店的数据打标签。存在数据集上，换个人登录就会看到别人的
    交代；而这家店有店主、运营、客服三个岗，谁说了什么必须分得开。
    所以记忆的主键是 `username`，且**只从会话拿**——不接受请求体里传来的
    用户名。接口能传，就等于能越权读别人的记忆，隔离就只是句口号。

为什么不复用 dataset.db
    生命周期不一样。数据集是「一份数据」的状态，上传新表会被整份替换；
    记忆是「一个人」的状态，换三份数据也不该丢。混到一张表里，`clear()`
    一执行，人的记忆跟着没了。所以单独 `data/memory.db`，删数据不动它。

记忆是怎么来的（两条路，都不靠模型）
    1. 用户明说：「记住…」「以后…」「别再…」「我们店…」「这条建议我采纳了」。
       规则命中才记，命中不了就不记——**记错比不记更糟**，因为它会被当事实引用。
    2. 用户手动加（界面上的「记一条」）。
    没有「让模型读全量对话自己总结」这条路：那类功能写出来很好演示，
    但它在真正的商家对话上会把人名、金额、结论记串，而用户看不到是哪一步错的。

记忆是怎么生效的（三处，都可复现）
    1. 回忆：提问时按字面重合度取最相关的几条，回答里摆一行「按你之前交代的」。
    2. 偏好拦截：`别再推物流` → 整改建议里不再出现物流那一类（见 mute_codes）。
    3. 计数：被引用过的记忆 hits +1，界面上按「用得多的」排在前面。
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from typing import Dict, Iterable, List, Optional, Tuple

from core.settings import DATA_DIR

#: 单独一个库。理由见模块开头：记忆是人的状态，不是数据的状态。
DB = os.path.join(DATA_DIR, "memory.db")

KIND_NAME = {"pref": "偏好", "fact": "店铺事实", "decision": "决定", "note": "随手记"}

#: 每人上限。记忆不是日志，超过这个数说明该整理了——旧的、零引用的先清。
MAX_PER_USER = 60

#: 回忆的分数下限（Dice 系数）。低于它的不进回答，宁可少说一句。
RECALL_MIN = 0.18

# 命中规则。顺序即优先级：先认「别再」（最具体），再认「以后」，最后才是陈述。
# 每条都要求「整句以它开头」，不做句中匹配——「我们店里数据多久更新一次」是提问，
# 不是陈述，句中匹配会把它记成一条「店铺事实」。
_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^(?:以后|往后|今后|之后)?\s*(?:别再|不要再|不用再|不用|不要|别)"
                r"(?:给我|再)?\s*(.{2,60})$"), "pref"),
    (re.compile(r"^(?:以后|往后|今后|之后)(?:都|就|再)?\s*(.{2,60})$"), "pref"),
    (re.compile(r"^(?:我们|咱)(?:家|们)?\s*(?:店|公司|工厂|这边)?(?:主要|一般|基本|都是|是|卖|做|在)"
                r"\s*(.{2,60})$"), "fact"),
    (re.compile(r"^(?:这条|这个|该条)(?:建议|方案|话术|整改)?\s*(?:我)?"
                r"(?:采纳|用了|照做|已经改|已改|就按这个)(.{0,60})$"), "decision"),
    (re.compile(r"^(?:请|帮我)?(?:记住|记一下|记下|记着)[：:，,\s]*(.{2,80})$"), "note"),
]

# 「这条算不算在提问」——决定回答是「已记下」还是「记下了，另外回答你的问题」。
_Q_TAIL = ("吗", "呢", "多少", "怎么", "为什么", "为啥", "哪", "几", "什么", "如何", "？", "?")

_PUNCT = re.compile(r"[\s，。,.!！?？~～、；;：:（）()【】\[\]\"“”'‘’]+")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def normalize(text: str) -> str:
    """去重用的归一化：去空白与标点、统一小写。

    只用来判「是不是同一条」，展示仍然用原文——把用户的语气词删掉再展示，
    他会觉得记的不是自己说的话。
    """
    return _PUNCT.sub("", (text or "").strip().lower())


def is_question(q: str) -> bool:
    return any(k in (q or "") for k in _Q_TAIL)


def extract(q: str) -> Optional[Tuple[str, str]]:
    """从一句话里认出「这是要记的事」，返回 (kind, 原文) 或 None。

    只认整句开头的陈述/约定，不做句中猜测：宁可漏记，也不要记错。
    """
    s = (q or "").strip()
    if len(s) < 3:
        return None
    # 疑问句一律不当陈述。「我们店主要卖羽绒服吗」是在确认，不是在交代；
    # 「以后还会涨吗」是预测提问，记成「以后还会涨」就变成一条假事实被引用。
    # 问号与语气词两路都拦，因为人打字经常不带问号。
    if re.search(r"[？?]\s*$", s) or s.endswith(("吗", "呢", "么", "嘛")):
        return None
    for pat, kind in _RULES:
        if pat.match(s):
            return kind, s
    return None


def mute_codes(texts: Iterable[str], reasons: Dict[str, dict]) -> List[str]:
    """从偏好里认出「以后别再推 X」的 X，返回原因 code 列表。

    匹配用 `short`（物流/尺码/色差）而不是全名（物流破损）：商家说的是
    「别再推物流那条」，不会把九类原因的全称念一遍。
    """
    stop_words = ("别", "不要", "不用", "取消", "跳过", "忽略")
    out: List[str] = []
    for t in texts:
        if not any(w in t for w in stop_words):
            continue
        for code, d in reasons.items():
            tokens = [d.get("name", ""), d.get("short", "")]
            if any(tok and len(tok) >= 2 and tok in t for tok in tokens):
                if code not in out:
                    out.append(code)
    return out


def _grams(s: str, n: int = 2) -> set:
    t = normalize(s)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def _dice(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


class MemoryStore:
    """一人一份。所有查询都带 username，且 username 只能来自会话。"""

    kind = "sqlite"

    def __init__(self, path: str = DB):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._init()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _init(self) -> None:
        with self._lock, self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS memory(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                norm TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(username, norm))""")
            # 索引按 (username, id)：列表与回忆都先按人过滤，不建的话
            # 三个账号的数据混在一张表里全表扫，隔离只是逻辑上的。
            c.execute("CREATE INDEX IF NOT EXISTS ix_memory_user ON memory(username, id)")

    # ------------------------------------------------------------------ 写
    def add(self, username: str, text: str, kind: str = "note") -> Optional[dict]:
        """记一条。同一账号下重复内容只更新时间，不新增一行。"""
        u, t = (username or "").strip(), (text or "").strip()
        if not u or len(t) < 2:
            return None
        kind = kind if kind in KIND_NAME else "note"
        n = normalize(t)
        if not n:
            return None
        now = _now()
        with self._lock, self._conn() as c:
            row = c.execute("SELECT id, hits FROM memory WHERE username=? AND norm=?",
                            (u, n)).fetchone()
            if row:
                c.execute("UPDATE memory SET text=?, kind=?, updated_at=? WHERE id=?",
                          (t, kind, now, row["id"]))
                return {"id": row["id"], "kind": kind, "text": t, "dup": True,
                        "kind_name": KIND_NAME[kind]}
            cur = c.execute("""INSERT INTO memory(username, kind, text, norm, hits,
                                created_at, updated_at) VALUES(?,?,?,?,0,?,?)""",
                            (u, kind, t, n, now, now))
            mid = int(cur.lastrowid)
            self._trim(c, u)
            return {"id": mid, "kind": kind, "text": t, "dup": False,
                    "kind_name": KIND_NAME[kind]}

    def _trim(self, c: sqlite3.Connection, username: str) -> int:
        """超上限时删「最久没被引用、且最旧」的那些。调用方持锁。"""
        n = c.execute("SELECT COUNT(*) FROM memory WHERE username=?", (username,)).fetchone()[0]
        over = int(n) - MAX_PER_USER
        if over <= 0:
            return 0
        ids = [r[0] for r in c.execute(
            "SELECT id FROM memory WHERE username=? ORDER BY hits ASC, id ASC LIMIT ?",
            (username, over)).fetchall()]
        if ids:
            c.executemany("DELETE FROM memory WHERE id=? AND username=?",
                          [(i, username) for i in ids])
        return len(ids)

    def delete(self, username: str, mid: int) -> bool:
        with self._lock, self._conn() as c:
            cur = c.execute("DELETE FROM memory WHERE id=? AND username=?", (int(mid), username))
            return cur.rowcount > 0

    def clear(self, username: str) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute("DELETE FROM memory WHERE username=?", (username,))
            return int(cur.rowcount or 0)

    def purge(self, username: str) -> int:
        """删账号时调用。留着孤儿行不会泄漏（查不到），但会变成没人能清的垃圾。"""
        return self.clear(username)

    # ------------------------------------------------------------------ 读
    def list(self, username: str, limit: int = MAX_PER_USER) -> List[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM memory WHERE username=? ORDER BY hits DESC, id DESC LIMIT ?",
                (username, limit)).fetchall()
        return [self._row(r) for r in rows]

    def count(self, username: str) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM memory WHERE username=?",
                                 (username,)).fetchone()[0])

    def search(self, username: str, q: str, topk: int = 3,
               boost_names: Optional[Dict[str, dict]] = None) -> List[dict]:
        """按字面重合度取最相关的几条。

        用的是字符二元组 Dice 系数，和检索层同一套口径。为什么不上向量：
        记忆条目是短句、量小（每人几十条），字面重合已经够用，而向量要建索引、
        要下载模型、还不可解释——这里恰恰最需要「为什么想起这一条」说得清。

        boost_names 是「同主题加分」：光靠字面，一条 9 个字的偏好（「以后别再推
        尺码那条」）问成「尺码这周退货多少」时只共用一个二元组，Dice 只有 0.125，
        会被阈值挡掉——而那恰恰是最该被想起来的一条。所以再给一条路：
        记忆和问句里出现同一个原因名（尺码/物流/色差），直接加一档。
        这不是调低阈值，阈值一降，什么问句都会想起点什么。
        """
        if not username or len(normalize(q)) < 2:
            return []
        qg = _grams(q)
        if not qg:
            return []
        scored = []
        for m in self.list(username, MAX_PER_USER):
            s = _dice(qg, _grams(m["text"]))
            if boost_names and self._same_subject(m["text"], q, boost_names):
                s += 0.3
            if s >= RECALL_MIN:
                scored.append((round(s, 4), m))
        scored.sort(key=lambda x: (-x[0], -x[1]["hits"], -x[1]["id"]))
        hits = [dict(m, score=round(s, 2)) for s, m in scored[:topk]]
        if hits:
            self._touch([m["id"] for m in hits], username)
        return hits

    @staticmethod
    def _same_subject(text: str, q: str, names: Dict[str, dict]) -> bool:
        """记忆和问句是不是在说同一类事（同一个原因短名 / 同一个商品名）。"""
        for d in names.values():
            for tok in (d.get("name", ""), d.get("short", "")):
                if tok and len(tok) >= 2 and tok in text and tok in q:
                    return True
        return False

    def _touch(self, ids: List[int], username: str) -> None:
        """被引用一次就记一次。它决定「哪些记忆真被用上」和 trim 时删谁。"""
        if not ids:
            return
        with self._lock, self._conn() as c:
            c.executemany("UPDATE memory SET hits=hits+1 WHERE id=? AND username=?",
                          [(i, username) for i in ids])

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["kind_name"] = KIND_NAME.get(d["kind"], d["kind"])
        return d

    def health(self) -> dict:
        try:
            with self._conn() as c:
                n = c.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
                u = c.execute("SELECT COUNT(DISTINCT username) FROM memory").fetchone()[0]
            return {"backend": self.kind, "rows": int(n), "users": int(u)}
        except Exception as e:  # noqa: BLE001
            return {"backend": self.kind, "error": e.__class__.__name__}


_LOCK = threading.Lock()
_INSTANCE: Optional[MemoryStore] = None


def store() -> MemoryStore:
    """单例。测试用 ZY_MEMORY_DB 指到临时目录，别把测试记忆写进真实库。"""
    global _INSTANCE
    if _INSTANCE is not None:
        return _INSTANCE
    with _LOCK:
        if _INSTANCE is None:
            _INSTANCE = MemoryStore(os.environ.get("ZY_MEMORY_DB") or DB)
    return _INSTANCE


def reset_store(path: Optional[str] = None) -> None:
    global _INSTANCE
    with _LOCK:
        _INSTANCE = MemoryStore(path or os.environ.get("ZY_MEMORY_DB") or DB)


__all__ = ["DB", "KIND_NAME", "MAX_PER_USER", "MemoryStore", "store", "reset_store",
           "extract", "normalize", "is_question", "mute_codes", "RECALL_MIN"]
