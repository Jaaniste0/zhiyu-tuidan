"""
运行时配置：把散落在 app.py 里的环境变量读取收拢到一处。

三件事值得单独说：

1. SECRET_KEY 不再有「写死的默认值」。
   早先的写法是 `os.environ.get("SECRET_KEY") or "zhiyu-tuidan-dev-key-2026"`，
   演示时确实省事，但等于把「会话可伪造」写进了仓库——看过代码的人都能签出
   一个店主身份的 cookie。现在的顺序是：环境变量 → 本地 `.secret_key` 文件 →
   首次启动随机生成并落盘。重启不掉登录态，同时仓库里没有一把公开的钥匙。

2. Cookie 的四个开关显式写出来，不靠框架默认值。
   HttpOnly 挡 XSS 偷 cookie，SameSite=Lax 挡跨站表单提交顺手带上 session，
   Path=/ 保证三个入口（/、/login、/api）都能用，Secure 只在 HTTPS 下打开
   （本地 http 演示如果置 True，浏览器会直接不存这个 cookie）。

3. 部署模式只有一个开关 ZY_ENV。
   设成 prod 时：日志更严、错误不回显内部信息、要求 HTTPS 才能置 Secure。
   默认 dev 是为了让评委在自己的笔记本上 `python app.py` 就能跑起来。
"""

from __future__ import annotations

import os
import secrets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
SECRET_FILE = os.path.join(ROOT, ".secret_key")

ENV = (os.environ.get("ZY_ENV") or "dev").strip().lower()
IS_PROD = ENV in ("prod", "production")


def _read_secret() -> str:
    """环境变量优先；其次读本地文件；都没有就生成一个并落盘。"""
    env = os.environ.get("SECRET_KEY")
    if env:
        return env

    try:
        with open(SECRET_FILE, "r", encoding="utf-8") as f:
            saved = f.read().strip()
        if len(saved) >= 32:
            return saved
    except OSError:
        pass

    key = secrets.token_urlsafe(48)
    try:
        # 0600：同机其它账号读不到。Windows 上 chmod 语义有限，
        # 这个文件本身已在 .gitignore 里，不会跟着仓库走。
        fd = os.open(SECRET_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(key + "\n")
    except OSError:
        # 只读目录（比如打好的离线包）里落不了盘，就退化成进程内随机：
        # 重启后需要重新登录，但至少不是一把公开的钥匙。
        pass
    return key


SECRET_KEY = _read_secret()

# 32MB：够放下两万行带评价的订单表，又不至于让一次上传把内存吃穿
MAX_UPLOAD_MB = int(os.environ.get("ZY_MAX_UPLOAD_MB", "32"))

# 会话有效期 8 小时：一个班次够用，隔夜要求重新登录
SESSION_HOURS = int(os.environ.get("ZY_SESSION_HOURS", "8"))

# 生产模式下如果挂在 HTTPS 反代后面，置 1 让 cookie 带 Secure
COOKIE_SECURE = os.environ.get("ZY_COOKIE_SECURE", "1" if IS_PROD else "0") == "1"

# 允许的来源（同源已默认放行）。跨域部署时在环境变量里写逗号分隔的完整 origin。
ALLOWED_ORIGINS = {
    o.strip().rstrip("/")
    for o in (os.environ.get("ZY_ALLOWED_ORIGINS") or "").split(",")
    if o.strip()
}

LOG_LEVEL = (os.environ.get("ZY_LOG_LEVEL") or ("INFO" if IS_PROD else "INFO")).upper()
