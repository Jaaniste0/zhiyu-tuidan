"""
员工账号库。

为什么从 accounts.json 换成 SQLite：
    1. 老板可以随时加人，两个请求同时写一个 JSON 文件会互相覆盖，把文件写坏；
    2. 一张表能挂唯一约束与事务，「账号不能重复」「不能删掉最后一个店主」
       这类规则交给数据库自己守，比在业务层 if 一遍靠得住；
    3. 员工列表要排序、要判重、要统计店主人数，SQL 两行就能写完。

密码怎么存：
    只落 pbkdf2_hmac(sha256, 120000 轮) 的加盐哈希。明文在生成的那一刻返回一次，
    不写库、不写日志、不进回执——截图丢在群里也不会把别人的密码带出去。
    忘了密码就重置，重置同样只显示一次。

预置的三个演示账号（laoban / yunying / kefu，密码 123456）标了 is_demo=1，
只有它们会出现在登录页的「演示账号」里；老板新加的员工不会在登录页被公开列出来。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data", "staff.db")

# 岗位 → 账号前缀。老板新增员工时按这个规则生成账号，也可自己指定。
PREFIX = {"owner": "laoban", "ops": "yunying", "service": "kefu"}

ROLE_NAME = {"owner": "店主", "ops": "运营专员", "service": "客服主管"}

DEMO = [
    {"username": "laoban", "name": "陈老板", "role": "owner", "password": "123456"},
    {"username": "yunying", "name": "林专员", "role": "ops", "password": "123456"},
    {"username": "kefu", "name": "周主管", "role": "service", "password": "123456"},
]

STORE = "海宁许村 · 眠野家纺直播店"

# 去掉了 0/o/1/l/i 这类看着像的字符：口令是要念给人听、抄给人看的
_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"


def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 120000).hex()


def _new_password(n: int = 8) -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(n))


def _conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = sqlite3.connect(DB, timeout=5)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init() -> None:
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS staff (
                username   TEXT PRIMARY KEY,
                name       TEXT NOT NULL,
                role       TEXT NOT NULL,
                salt       TEXT NOT NULL,
                pw_hash    TEXT NOT NULL,
                store      TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                created_by TEXT NOT NULL DEFAULT '',
                is_demo    INTEGER NOT NULL DEFAULT 0
            )
        """)
        n = c.execute("SELECT COUNT(*) AS k FROM staff").fetchone()["k"]
        if n:
            return
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        if _migrate_json(c, now):
            c.commit()
            return
        for d in DEMO:
            salt = secrets.token_hex(8)
            c.execute(
                "INSERT INTO staff (username,name,role,salt,pw_hash,store,created_at,created_by,is_demo)"
                " VALUES (?,?,?,?,?,?,?,?,1)",
                (d["username"], d["name"], d["role"], salt,
                 _hash(d["password"], salt), STORE, now, "system"),
            )
        c.commit()


def _migrate_json(c: sqlite3.Connection, now: str) -> bool:
    """
    老版本把账号放在 accounts.json 里。哈希格式与这张表一致（同算法同轮数），
    所以能整段搬过来，不需要让老板重新设一遍密码。
    只在表为空时跑一次，跑完不改名、不删除那个文件——搬错了还能回头看。
    """
    path = os.path.join(ROOT, "data", "accounts.json")
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(old, dict) or not old:
        return False
    demo_user = {d["username"] for d in DEMO}
    name_of = {d["username"]: d["name"] for d in DEMO}
    for username, rec in old.items():
        if not isinstance(rec, dict) or "pw" not in rec or "salt" not in rec:
            continue
        role = rec.get("role") if rec.get("role") in ROLE_NAME else "service"
        c.execute(
            "INSERT OR IGNORE INTO staff"
            " (username,name,role,salt,pw_hash,store,created_at,created_by,is_demo)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (username, name_of.get(username, username), role, rec["salt"], rec["pw"],
             rec.get("store") or STORE, now, "v1 迁移", 1 if username in demo_user else 0),
        )
    return c.execute("SELECT COUNT(*) AS k FROM staff").fetchone()["k"] > 0


# --------------------------------------------------------------------- 读
def demo_accounts() -> list:
    """登录页的演示账号。只给三个预置账号，不给员工名册。"""
    with _conn() as c:
        rows = c.execute(
            "SELECT username, name, role FROM staff WHERE is_demo=1 ORDER BY rowid"
        ).fetchall()
    return [{"username": r["username"], "name": r["name"], "role": r["role"],
             "role_name": ROLE_NAME.get(r["role"], r["role"])} for r in rows]


def list_staff() -> list:
    """老板看的名册。哈希字段不出库半步。"""
    with _conn() as c:
        rows = c.execute(
            "SELECT username,name,role,store,created_at,created_by,is_demo"
            " FROM staff ORDER BY CASE role WHEN 'owner' THEN 0 WHEN 'ops' THEN 1 ELSE 2 END,"
            " created_at, username"
        ).fetchall()
    return [{
        "username": r["username"], "name": r["name"], "role": r["role"],
        "role_name": ROLE_NAME.get(r["role"], r["role"]),
        "store": r["store"], "created_at": r["created_at"],
        "created_by": r["created_by"], "is_demo": bool(r["is_demo"]),
    } for r in rows]


def verify(username: str, password: str):
    """登录校验。账号不存在与密码错误都返回 None，具体提示留给上层，避免探测账号。"""
    with _conn() as c:
        r = c.execute("SELECT * FROM staff WHERE username=?", (username,)).fetchone()
    if not r:
        # 账号不存在也走一遍同样的哈希计算：否则「查无此人」会比「密码不对」
        # 快上几个数量级，提示语统一了也没用，时间差照样能探出哪些账号存在。
        _hash(password or "", "0" * 16)
        return None
    # compare_digest 而不是 !=：字符串比较会在第一个不同字节处返回，
    # 响应时间的差异理论上可以一个字符一个字符地把哈希试出来。
    # 这里先算再比，两边长度固定，比较本身是常数时间。
    if not hmac.compare_digest(_hash(password or "", r["salt"]), r["pw_hash"]):
        return None
    return {"username": r["username"], "name": r["name"], "role": r["role"],
            "store": r["store"] or STORE, "is_demo": bool(r["is_demo"])}


def count_owner(except_username: str = "") -> int:
    with _conn() as c:
        r = c.execute("SELECT COUNT(*) AS k FROM staff WHERE role='owner' AND username<>?",
                      (except_username,)).fetchone()
    return r["k"]


# --------------------------------------------------------------------- 写
def _next_username(c: sqlite3.Connection, role: str) -> str:
    prefix = PREFIX.get(role, "staff")
    for i in range(1, 100):
        cand = f"{prefix}{i:02d}"
        if not c.execute("SELECT 1 FROM staff WHERE username=?", (cand,)).fetchone():
            return cand
    return f"{prefix}{secrets.token_hex(2)}"


def create(name: str, role: str, username: str = "", by: str = "") -> dict:
    """新增员工。返回这一次的明文密码——只此一次，库里存的是哈希。"""
    name = (name or "").strip()
    if not name:
        raise ValueError("员工姓名不能为空")
    if role not in ROLE_NAME:
        raise ValueError("岗位只能是店主 / 运营专员 / 客服主管")
    if len(name) > 20:
        raise ValueError("姓名过长（最多 20 字）")

    username = (username or "").strip().lower()
    # isalnum() 对中文也是 True，所以这里要额外限 ascii——
    # 否则「张三」能过校验，而提示语写的是「只能用字母、数字、下划线」。
    if username and not all((ch.isalnum() and ch.isascii()) or ch == "_" for ch in username):
        raise ValueError("账号只能用字母、数字、下划线")
    if username and not (username[0].isascii() and username[0].isalpha()):
        raise ValueError("账号要以字母开头")

    pwd = _new_password()
    salt = secrets.token_hex(8)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as c:
        username = username or _next_username(c, role)
        if c.execute("SELECT 1 FROM staff WHERE username=?", (username,)).fetchone():
            raise ValueError(f"账号 {username} 已被占用")
        c.execute(
            "INSERT INTO staff (username,name,role,salt,pw_hash,store,created_at,created_by,is_demo)"
            " VALUES (?,?,?,?,?,?,?,?,0)",
            (username, name, role, salt, _hash(pwd, salt), STORE, now, by or "店主"),
        )
        c.commit()
    return {"username": username, "name": name, "role": role,
            "role_name": ROLE_NAME[role], "password": pwd, "created_at": now,
            "created_by": by or "店主", "store": STORE}


def reset_password(username: str) -> dict:
    pwd = _new_password()
    salt = secrets.token_hex(8)
    with _conn() as c:
        r = c.execute("SELECT name, role FROM staff WHERE username=?", (username,)).fetchone()
        if not r:
            raise ValueError("账号不存在")
        c.execute("UPDATE staff SET salt=?, pw_hash=? WHERE username=?",
                  (salt, _hash(pwd, salt), username))
        c.commit()
    return {"username": username, "name": r["name"], "role": r["role"],
            "role_name": ROLE_NAME.get(r["role"], r["role"]), "password": pwd}


def delete(username: str, me: str = "") -> dict:
    with _conn() as c:
        r = c.execute("SELECT name, role FROM staff WHERE username=?", (username,)).fetchone()
        if not r:
            raise ValueError("账号不存在")
        if username == me:
            raise ValueError("不能删除当前登录的账号，换一个店主账号来删")
        if r["role"] == "owner" and count_owner(except_username=username) < 1:
            raise ValueError("至少要保留一个店主账号，否则没人能再进员工管理")
        c.execute("DELETE FROM staff WHERE username=?", (username,))
        c.commit()
    return {"username": username, "name": r["name"]}


def stat() -> dict:
    with _conn() as c:
        total = c.execute("SELECT COUNT(*) AS k FROM staff").fetchone()["k"]
        owners = c.execute("SELECT COUNT(*) AS k FROM staff WHERE role='owner'").fetchone()["k"]
    return {"total": total, "owners": owners}
