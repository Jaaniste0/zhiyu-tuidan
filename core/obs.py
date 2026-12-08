"""
可观测性：一份日志配置、一个请求 ID、一条请求日志。

为什么不用 print
    之前的启动信息用 print，运行期几乎没有服务端日志。出事时（上传解析失败、
    SSE 抛异常、润色超时）只能看到前端的一个红色提示，服务端这边什么都没有。
    竞赛现场如果被问「线上怎么排障」，这是会被问穿的地方。

这里做三件不花哨但管用的事：

1. 统一格式落到 stdout：时间 / 级别 / 模块 / 消息。容器和 Windows 控制台都认。
2. 每个请求一个 request id，回给前端 `X-Request-Id`。用户报「刚才那下卡住了」，
   拿着这个 id 就能在几百行日志里定位到那一次。
3. 只记「方法 路径 状态 耗时 身份 请求号」，**不记请求体**。
   登录接口的请求体里有明文密码，谁也不想让它在日志文件里躺着。
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid

from flask import g, request, session

from core import settings

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)-22s %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 慢请求阈值：SSE 的耗时是流的总时长，不能按这个算，单独排除
SLOW_MS = int(os.environ.get("ZY_SLOW_MS", "800"))

_log = logging.getLogger("zyt.request")


def setup() -> None:
    """配置根 logger。重复调用无害（bootstrap 与测试都会调）。"""
    root = logging.getLogger()
    if any(getattr(h, "_zyt", False) for h in root.handlers):
        root.setLevel(settings.LOG_LEVEL)
        return

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    handler._zyt = True  # 标记自己装的，避免热重载时叠加

    root.handlers = [handler]
    root.setLevel(settings.LOG_LEVEL)

    # werkzeug 的访问日志与我们这条重复，压到 WARNING，只留它自己的错误
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def _identity() -> str:
    u = session.get("user") or {}
    return u.get("username") or "-"


def install(app) -> None:
    @app.before_request
    def _begin():
        g.rid = uuid.uuid4().hex[:12]
        g.t0 = time.perf_counter()

    @app.after_request
    def _end(resp):
        rid = getattr(g, "rid", "-")
        resp.headers["X-Request-Id"] = rid

        ms = (time.perf_counter() - getattr(g, "t0", time.perf_counter())) * 1000
        # SSE 这条是流式的，after_request 在流开始时就触发了，
        # 拿到的毫秒数没有意义，标成 stream 不参与慢请求判定。
        streaming = resp.mimetype == "text/event-stream"
        line = "%s %s → %s %.0fms user=%s rid=%s%s"
        args = (request.method, request.path, resp.status_code, ms,
                _identity(), rid, " stream" if streaming else "")

        if resp.status_code >= 500:
            _log.error(line, *args)
        elif resp.status_code >= 400:
            _log.warning(line, *args)
        elif not streaming and ms >= SLOW_MS:
            _log.warning(line + " (慢)", *args)
        else:
            _log.info(line, *args)
        return resp
