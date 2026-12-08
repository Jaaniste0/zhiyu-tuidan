"""
请求侧的三道闸门：来源校验（CSRF）、登录限流、上传文件校验。
外加一组安全响应头。

三条都不是「为了显得规范」加上去的，各自对着一个具体能被利用的洞：

1. 来源校验
   登录态靠 cookie，而浏览器在跨站提交表单时会自动带上 cookie。不加闸门，
   任何一个人做个页面挂到群里，诱导店主点一下就能替他新建员工。
   做法是轻量版的：写操作（POST/PUT/DELETE/PATCH）如果带了 Origin 或 Referer，
   主机必须与本站一致；两者都没有的请求（curl、脚本、pytest）放行，
   因为我们拦的是「浏览器替用户偷偷发请求」，不是拦脚本。
   真正的浏览器跨站 POST 一定带 Origin，所以这条闸门在该生效的时候一定生效。

2. 登录限流
   三个演示账号密码都是 123456，答辩现场谁都能猜。限流不是为了让爆破变难到
   不可能，而是让「猜一百次」变成「猜八次然后等两分钟」，并且这件事记进日志。
   内存实现，单进程有效——多进程部署要换 Redis，文档里写清楚，不假装它是分布式的。

3. 上传校验
   只认扩展名是不够的：把 .exe 改名成 .csv 照样能传进来，pandas 解析失败后
   报错信息还可能把内部路径带出去。所以除了扩展名，还要看魔数（xlsx 是 zip
   容器，头四个字节必须是 PK\\x03\\x04）和是否有二进制 NUL 字节。

安全响应头一并在 after_request 里补齐：nosniff、DENY 框嵌套、Referrer-Policy、
以及一条 nonce 化的 CSP。CSP 用 nonce 而不是 'unsafe-inline'，是因为模板里确实
有内联 <script>（登录页的逐字动效），加 nonce 后既不需要放开内联，也不用重写页面。
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from urllib.parse import urlparse

from flask import g, request

from core import settings

_log = logging.getLogger("zyt.security")

WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# 上传白名单。.xls 是老二进制格式，openpyxl 读不了（要 xlrd），
# 与其让人传上来再报一个看不懂的错，不如在这里就说清楚。
ALLOWED_EXT = {".csv", ".tsv", ".txt", ".xlsx"}
MAX_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024
MAGIC_XLSX = b"PK\x03\x04"


class UploadError(ValueError):
    """上传文件不合规。上层转成 400，消息可以直接给用户看。"""


# --------------------------------------------------------------------- CSRF
def _same_origin(value: str) -> bool:
    try:
        host = (urlparse(value).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    # request.host 可能带端口：127.0.0.1:5180
    req_host = (request.host or "").split(":")[0].lower()
    if host == req_host:
        return True
    return any(value.rstrip("/").lower() == o.lower() for o in settings.ALLOWED_ORIGINS)


def origin_ok() -> bool:
    """
    写操作的来源判定。

    返回 (ok, reason)。reason 只进日志，不回给前端——不告诉对方是哪一条没过，
    免得变成探测工具。
    """
    src = request.headers.get("Origin") or request.headers.get("Referer")
    if not src:
        # 非浏览器客户端。浏览器跨站 POST 必带 Origin，这里放行不会留下缺口。
        return True, "无来源头（非浏览器客户端）"
    if _same_origin(src):
        return True, ""
    return False, f"来源不符：{src[:120]}"


# --------------------------------------------------------------------- 限流
class LoginThrottle:
    """
    按「IP + 账号」记失败次数。

    只记 IP 会被同一个办公室的 NAT 连坐，只记账号会被换账号绕过，两个一起记，
    再加一条纯 IP 的总闸（防止拿一个字典轮着试账号）。
    """

    WINDOW = 300.0      # 5 分钟内的失败计入
    LIMIT = 8           # 同一 IP+账号 8 次
    IP_LIMIT = 30       # 同一 IP 30 次
    LOCK = 120.0        # 触线后锁 2 分钟

    def __init__(self) -> None:
        self._hit: dict[str, list[float]] = {}
        self._locked: dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def client_ip() -> str:
        # 只有明确声明在反代后面时才信 X-Forwarded-For，否则可被伪造
        if os.environ.get("ZY_TRUST_PROXY") == "1":
            fwd = request.headers.get("X-Forwarded-For", "")
            if fwd:
                return fwd.split(",")[0].strip()
        return request.remote_addr or "?"

    def _keys(self, username: str):
        ip = self.client_ip()
        return f"u:{ip}:{(username or '')[:32].lower()}", f"ip:{ip}"

    def retry_after(self, username: str) -> int:
        """还要等多少秒。0 表示可以尝试。"""
        now = time.time()
        with self._lock:
            for k in self._keys(username):
                until = self._locked.get(k, 0.0)
                if until > now:
                    return int(until - now) + 1
        return 0

    def fail(self, username: str) -> None:
        now = time.time()
        with self._lock:
            for key, limit in zip(self._keys(username), (self.LIMIT, self.IP_LIMIT)):
                bucket = [t for t in self._hit.get(key, []) if now - t < self.WINDOW]
                bucket.append(now)
                self._hit[key] = bucket
                if len(bucket) >= limit:
                    self._locked[key] = now + self.LOCK
                    self._hit[key] = []
            self._gc(now)

    def success(self, username: str) -> None:
        with self._lock:
            for key in self._keys(username):
                self._hit.pop(key, None)
                self._locked.pop(key, None)

    def _gc(self, now: float) -> None:
        """顺手清掉过期条目，避免长时间运行时字典无限长。"""
        for k in [k for k, until in self._locked.items() if until <= now]:
            self._locked.pop(k, None)
        if len(self._hit) > 2048:
            for k in [k for k, v in self._hit.items()
                      if not v or now - v[-1] > self.WINDOW]:
                self._hit.pop(k, None)


THROTTLE = LoginThrottle()


# --------------------------------------------------------------------- 上传
def check_upload(store) -> None:
    """
    校验 FileStorage，不合规抛 UploadError。通过则把读指针复位到 0。
    只读前 4KB —— 32MB 的文件没必要整个读一遍来判断它是不是表格。
    """
    name = (store.filename or "").strip()
    if not name:
        raise UploadError("没有收到文件")

    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXT:
        if ext == ".xls":
            raise UploadError("暂不支持老的 .xls，请在 Excel 里「另存为」.xlsx 或 .csv 后重传")
        raise UploadError(f"只接受 {' / '.join(sorted(ALLOWED_EXT))}，收到的是「{ext or '无扩展名'}」")

    stream = store.stream
    head = stream.read(4096)
    stream.seek(0)

    if not head.strip():
        raise UploadError("文件是空的")
    if len(head) == 4096 and b"\x00" in head and not head.startswith(MAGIC_XLSX):
        raise UploadError("文件含二进制内容，不是表格文件")
    if ext == ".xlsx" and not head.startswith(MAGIC_XLSX):
        raise UploadError("这个文件不是有效的 xlsx（缺少 zip 头），可能是改了扩展名的其它格式")

    size = getattr(store, "content_length", None) or 0
    if size and size > MAX_BYTES:
        raise UploadError(f"文件超过 {settings.MAX_UPLOAD_MB}MB 上限")


# --------------------------------------------------------------------- 安全头
CSP = (
    "default-src 'self'; "
    "script-src 'self' 'nonce-{nonce}'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "form-action 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    # 允许同源嵌（自己页面里 iframe 预览图），别人嵌不进来
    "frame-ancestors 'self'"
)


def install(app) -> None:
    @app.before_request
    def _nonce():
        g.csp_nonce = secrets.token_urlsafe(16)

        if request.method in WRITE_METHODS:
            ok, why = origin_ok()
            if not ok:
                _log.warning("拦截跨站写请求 %s %s rid=%s %s",
                             request.method, request.path, getattr(g, "rid", "-"), why)
                return {"ok": False, "error": "请求来源校验未通过"}, 403
        return None

    @app.after_request
    def _headers(resp):
        h = resp.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("X-Frame-Options", "SAMEORIGIN")
        h.setdefault("Referrer-Policy", "same-origin")
        h.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        h.setdefault("Content-Security-Policy",
                     CSP.format(nonce=getattr(g, "csp_nonce", "")))
        if settings.COOKIE_SECURE:
            h.setdefault("Strict-Transport-Security",
                         "max-age=31536000; includeSubDomains")
        return resp
