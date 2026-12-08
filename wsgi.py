"""
生产入口。

    pip install waitress
    waitress-serve --listen=127.0.0.1:5180 wsgi:app

为什么不是 `flask run` / `app.run()`
    Flask 自带的开发服务器是单进程、无并发上限、无超时保护，官方文档明确写了
    不要用于生产。waitress 是纯 Python 的 WSGI 服务器，Windows 上装得上、
    不用编译，对这个项目（评委的笔记本、一台演示机）是最省事的选择。

为什么装载放在模块级
    waitress 拿到 app 之后立刻开始接请求。装载（解析 + 建索引）要 0.6 s，
    放在模块级意味着「进程起来时数据已经就绪」，第一个请求不会撞上冷启动。
    同理这里不开 debug 重载——重载会把这个装载跑很多遍。
"""

from __future__ import annotations

import logging
import time

from core import obs

obs.setup()

from app import STATE, app, bootstrap  # noqa: E402,F401  (app 就是 waitress 要找的对象)

_t0 = time.time()
bootstrap()
logging.getLogger("zyt.app").info(
    "生产入口就绪 · 装载 %d ms · waitress wsgi:app",
    int((time.time() - _t0) * 1000),
)
