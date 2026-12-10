"""
智愈退单 · 商家端服务。

一个进程同时提供：登录鉴权、诊断看板数据、Agent 对话（SSE 流式）、
数据集上传与重算、利润修复测算、服务端出图。

接口层用 flask-restful 组织
    每条路由是一个 Resource，返回体统一为 {"ok": bool, "data": ..., "error": ...}，
    HTTP 状态码表达结果类别（200/400/401/403/404/500），不再靠 body 里的字段猜。
    SSE 那条是唯一例外：流式响应必须返回原始 Response，交给 flask-restful 时
    它检测到 ResponseBase 会原样透传，不会被 JSON 序列化。

刻意保留的取舍
    1. 鉴权在后端做。前端隐藏按钮不算权限，每个接口都会用 session 里的角色再判一次。
    2. 数据集是全进程共享的（一家店的演示实例），上传后所有人看到的都是新数据；
       /api/dataset/reset 可以退回内置演示集。
    3. 看板与出图结果按「数据集版本号」缓存。数据不变时反复刷新不重算，
       上传新表后版本号自增，旧缓存整体失效。
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta

from flask import (Flask, Response, g, redirect, render_template, request, send_file,
                   session, stream_with_context, url_for)
from flask_restful import Api, Resource
from werkzeug.exceptions import HTTPException

from core import obs, security, settings

log = logging.getLogger("zyt.app")


def _preload_dense_deps():
    """sklearn 冷导入约 3.3 秒，是稠密索引唯一的真实成本。
    在 pandas 装载之前就把它拉起来，两段导入并行，等第一次检索时已经就位。"""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
        from sklearn.preprocessing import normalize  # noqa: F401
    except Exception:  # noqa: BLE001
        pass


threading.Thread(target=_preload_dense_deps, name="preload-sklearn", daemon=True).start()

from core import agent as agent_mod  # noqa: E402  (顺序有意为之：先起预载线程)
from core import charts, data_loader, learned, llm_client, metrics, rag, report, staff
from core import store as store_mod

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

app = Flask(__name__, static_folder="web/static", template_folder="web/templates")
# key 不再有写死的默认值：环境变量 → .secret_key → 首次启动随机生成（见 core/settings.py）
app.secret_key = settings.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = settings.MAX_UPLOAD_MB * 1024 * 1024
# 中文不转义、去掉多余空格：同样的数据，响应体小一截，抓包看也清楚
app.config["RESTFUL_JSON"] = {"ensure_ascii": False, "separators": (",", ":")}

# 会话 cookie 的四个开关显式写出来，不依赖框架默认值：
#   HttpOnly   → XSS 拿不到 document.cookie
#   SameSite   → 跨站表单提交不带 cookie（CSRF 的第一道，core/security.py 是第二道）
#   Secure     → 生产 + HTTPS 时打开，本地 http 演示必须关，否则浏览器直接不存
#   PERMANENT  → 8 小时过期，隔夜要重新登录
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=settings.COOKIE_SECURE,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=settings.SESSION_HOURS),
)

# 本地开发时改了模板不用重启：默认只有 debug 模式才自动重载模板，
# 而这里跑的是普通模式，改一行 HTML 要重启一次太拖节奏。
# 生产（ZY_ENV=prod）保持默认关闭——编译后的模板省掉每次的解析开销。
if not settings.IS_PROD:
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

api = Api(app)

# 请求日志（含 X-Request-Id）与安全头/来源校验。放在路由注册之前，
# 这样连 404 也走同一套日志。
obs.setup()
obs.install(app)
security.install(app)


# --------------------------------------------------------------------- 角色
ROLES = {
    "owner": {
        "name": "店主",
        "who": "陈",
        "caps": ["dashboard", "chat", "finance", "finance_edit", "dataset", "export", "staff"],
        "desc": "看全量数据、改财务假设、导出整改报告",
    },
    "ops": {
        "name": "运营专员",
        "who": "林",
        "caps": ["dashboard", "chat", "finance", "dataset", "export"],
        "desc": "跑归因、拿话术、看利润测算（投入参数只读）",
    },
    "service": {
        "name": "客服主管",
        "who": "周",
        "caps": ["dashboard", "chat", "dataset"],
        "desc": "看退货结构与差评原文，不管财务",
    },
}

# 账号库在 core/staff.py（SQLite 单表）。这里曾经是一个 accounts.json，
# 老板能加人之后就撑不住了：并发写会互相覆盖，唯一约束也没地方挂。


# --------------------------------------------------------------------- 全局状态
class State:
    # 缓存条目上限。键里带数据集版本号，正常使用只有几十条；
    # 上传几十次表之后旧版本会攒起来，这里给一个硬上限，别让它无限长。
    MEMO_MAX = 512

    def __init__(self):
        self.lock = threading.Lock()
        self._ensure_lock = threading.Lock()
        self.df = None
        self.agent = None
        self.retriever = None
        self.report = {}
        self.loaded_at = None
        self.source = ""
        self.gen = 0               # 数据集版本号，换表即自增
        self._memo = {}
        self.load_ms = {}

    def load(self, source=None, filename="reviews_demo.csv", mode="replace"):
        """
        装载数据集。三条来源，优先级从高到低：

            1. source 给了文件      → 解析、归因、写进存储后端（mode=replace/append）
            2. 存储后端里有数据      → 直接读回来（重启恢复，不再重算归因）
            3. 都没有                → 内置演示集

        第 2 条是这次改的重点：早先上传的数据只在内存里，进程一重启就没了，
        运维重启一次服务商家就得重传一遍。现在上传即落库，重启读回。
        """
        with self.lock:
            t0 = time.time()
            store = store_mod.get_store()

            if source is None:
                df, report = self._load_persisted(store)
                t_parse = time.time() - t0
            else:
                ds = data_loader.build_dataset(source, filename)
                t_parse = time.time() - t0
                df, report = self._persist(store, ds, mode)

            t1 = time.time()
            retr = rag.build(df)
            t2 = time.time()
            ag = agent_mod.StoreAgent(df, retr)
            ag.report = report
            ag.recent_confusion = report.get("low_conf", 0)

            self.df = df
            self.retriever = retr
            self.agent = ag
            self.report = report
            self.report["index_ms"] = int((t2 - t1) * 1000)
            self.report["load_ms"] = int(t_parse * 1000)
            self.loaded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.source = report.get("source") or ""
            self.load_ms = {"parse": int(t_parse * 1000), "index": int((t2 - t1) * 1000)}
            self.gen += 1
            self._memo.clear()
            # 出图依赖的 matplotlib 与稠密索引都是「迟早要用」的重活，
            # 放在后台线程里提前做完，主线程继续接请求。
            threading.Thread(target=_warm_charts, name="warm-charts", daemon=True).start()
            return report

    # ------------------------------------------------------------ 存储衔接
    def _load_persisted(self, store):
        """先试存储后端，没有再回演示集。顺带做一次模型版本体检。"""
        try:
            df = store.load()
        except Exception as e:  # noqa: BLE001
            log.warning("存储读取失败，退回演示集：%s: %s", e.__class__.__name__, e)
            df = None

        if df is None:
            ds = data_loader.build_dataset()
            rep = dict(ds["report"])
            rep["storage"] = "demo"
            rep["storage_rows"] = 0
            return ds["df"], rep

        meta = store.meta()
        rep = meta.get("report")
        if not isinstance(rep, dict):
            rep = data_loader.refresh_report(df)
        rep["storage"] = store.kind
        rep["storage_rows"] = int(len(df))
        rep["stored_at"] = meta.get("updated_at", "")

        # 模型换过之后，库里存的是旧模型的判定。不重算的话「界面上的 100%」
        # 和「实际跑出来的结论」会对不上——可复现性是这套系统的立身之本，
        # 宁可多花几秒重算一遍，也不留这种不一致。
        saved_sig = meta.get("model_sig", "")
        now_sig = learned.signature()
        if saved_sig and now_sig and saved_sig != now_sig:
            t = time.time()
            log.warning("模型已更新（%s → %s），重算库内归因…", saved_sig, now_sig)
            data_loader.reclassify(df)
            rep = data_loader.refresh_report(df, base=rep)
            rep["reclassified"] = True
            log.info("归因重算完成 %d 行 · %d ms", len(df), int((time.time() - t) * 1000))
            try:
                store.save(df, {"report": rep, "model_sig": now_sig})
            except Exception as e:  # noqa: BLE001
                log.warning("重算结果回写失败（不影响本次服务）：%s", e)
        return df, rep

    def _persist(self, store, ds, mode):
        """把新数据写进存储。mode=append 时按订单号去重后合并。

        写入 meta 的统一约定：{"report": 完整报表, "model_sig": 模型指纹}。
        报表整块存而不是拆成扁平的 key，是为了读回来能原样交给前端——
        拆开存的话，读的时候还得记得把它拼回去，迟早漏字段。
        """
        df, rep = ds["df"], dict(ds["report"])
        sig = learned.signature()
        try:
            if mode == "append" and store.count() > 0:
                added = store.append(df, {"report": rep, "model_sig": sig})
                merged = store.load()
                if merged is not None:
                    df = merged
                rep = data_loader.refresh_report(df, base=rep)
                rep["mode"] = "append"
                rep["added"] = added
                rep["skipped"] = int(len(ds["df"]) - added)
                # 合并后的报表要覆盖回去，否则下次启动读到的是「本次上传」的统计
                store.save(df, {"report": rep, "model_sig": sig})
            else:
                store.save(df, {"report": rep, "model_sig": sig})
                rep["mode"] = "replace"
            rep["storage"] = store.kind
            rep["storage_rows"] = int(len(df))
        except Exception as e:  # noqa: BLE001
            # 存不下去不能把整个上传打死：本次照样能分析，只是重启后会丢。
            # 这种事必须让人知道，所以写进 report 的 notes，界面上能看到。
            log.warning("写入存储失败（本次仅内存生效）：%s: %s", e.__class__.__name__, e)
            rep.setdefault("notes", []).append(
                f"数据未能持久化（{e.__class__.__name__}），重启服务后需要重新导入")
            rep["storage"] = "memory-only"
        return df, rep

    def ensure(self):
        """
        首次访问时装载。

        双重检查：多个请求同时打进来时，只有第一个真正装载，其余的在
        _ensure_lock 上排队，醒来发现 df 已经有了就直接走。没有这把锁，
        冷启动瞬间的并发请求会各装载一遍（每次 0.6 s，还各自建一遍索引）。
        """
        if self.df is not None:
            return
        with self._ensure_lock:
            if self.df is None:
                self.load()

    # 按版本号缓存：同一份数据只算一次
    def memo(self, key, fn):
        k = (self.gen, key)
        hit = self._memo.get(k, _MISS)
        if hit is not _MISS:
            return hit
        val = fn()
        if len(self._memo) >= self.MEMO_MAX:
            # dict 保序，砍掉最早写进来的那批（换表前留下的旧版本）
            for old in list(self._memo)[: self.MEMO_MAX // 4]:
                self._memo.pop(old, None)
        self._memo[k] = val
        return val


_MISS = object()
STATE = State()


# --------------------------------------------------------------------- 返回体
def ok(data=None, **kw):
    body = {"ok": True}
    if data is not None:
        body["data"] = data
    body.update(kw)
    return body, 200


def err(msg, code=400):
    return {"ok": False, "error": msg}, code


def _user():
    u = session.get("user")
    if not u:
        return None
    role = ROLES.get(u.get("role"))
    if not role:
        return None
    return {"username": u["username"], "role": u["role"], "role_name": role["name"],
            "name": u.get("name") or role["who"],
            "store": u.get("store", ""), "caps": role["caps"], "desc": role["desc"]}


def need(*caps):
    """接口级权限判定。任一 cap 不满足即 403。"""
    u = _user()
    if not u:
        return err("未登录", 401)
    for c in caps:
        if c not in u["caps"]:
            return err(f"当前身份（{u['role_name']}）没有该操作权限", 403)
    return None


_warm_lock = threading.Lock()
_warm_done = False
# 预热真正结束的信号。_warm_done 只表示「有人在做了」，基准脚本要等的是这一件事做完，
# 否则会把 matplotlib 冷导入的开销算进第一个提问里（实测能差出一个数量级）。
_warm_ready = threading.Event()


def _warm_charts():
    """matplotlib 冷导入 1.3 s 左右（含中文字体扫描）。服务起来就预热，
    别等用户点开看板那一刻才付这笔钱。"""
    global _warm_done
    with _warm_lock:
        if _warm_done:
            return
        _warm_done = True
    try:
        charts._pyplot()
    except Exception:  # noqa: BLE001
        pass
    finally:
        _warm_ready.set()


# --------------------------------------------------------------------- 页面
@app.route("/")
def index():
    if not _user():
        return redirect(url_for("login"))
    return render_template("app.html")


@app.route("/login")
def login():
    # 演示账号从库里取，不再写死在模板里；新加的员工不会在这里被公开列出来
    return render_template("login.html", demos=staff.demo_accounts())


# --------------------------------------------------------------------- 鉴权
class LoginResource(Resource):
    def post(self):
        body = request.get_json(silent=True) or {}
        username = (body.get("username") or "").strip()
        password = body.get("password") or ""
        role_want = body.get("role")

        # 限流放在密码校验之前：让「猜一百次」变成「猜八次等两分钟」。
        # 判定按 IP+账号 与 纯 IP 两路，两个都过才放行。
        wait = security.THROTTLE.retry_after(username)
        if wait:
            return ({"ok": False, "error": f"尝试次数过多，请 {wait} 秒后再试"},
                    429, {"Retry-After": str(wait)})

        rec = staff.verify(username, password)
        if not rec:
            security.THROTTLE.fail(username)
            # 账号不存在与密码错误合并成一句：分开说等于送给对方一个账号探测器
            log.warning("登录失败 user=%s ip=%s", username or "-", security.LoginThrottle.client_ip())
            return err("账号或密码不正确", 400)
        if role_want and role_want != rec["role"]:
            security.THROTTLE.fail(username)
            log.warning("身份不符 user=%s 选=%s 实际=%s", username, role_want, rec["role"])
            return err(f"该账号的身份是「{ROLES[rec['role']]['name']}」，与所选身份不一致", 400)

        security.THROTTLE.success(username)
        session.permanent = True
        session["user"] = {"username": username, "name": rec["name"],
                           "role": rec["role"], "store": rec["store"]}
        log.info("登录成功 user=%s role=%s ip=%s",
                 username, rec["role"], security.LoginThrottle.client_ip())
        return ok({"role": rec["role"], "role_name": ROLES[rec["role"]]["name"],
                   "name": rec["name"]})


class LogoutResource(Resource):
    def post(self):
        session.clear()
        return ok()


class MeResource(Resource):
    def get(self):
        u = _user()
        return ok(u) if u else err("未登录", 401)


# --------------------------------------------------------------------- 状态
def _model_info() -> dict:
    """归因模型的构成与成绩。放进 /api/state，界面和答辩都能直接指给人看。

    这里的数字全部来自训练脚本落盘的 model.json（分组交叉验证成绩），
    不是运行时现算的——现算一套、训练一套，迟早对不上。
    """
    from core import learned
    mdl = learned.get()
    if mdl is None:
        return {"available": False}
    info = dict(mdl.info())
    meta = learned.meta()
    # 只统计退货单：非退货行没有归因，算进去会把「规则判定」的条数虚高
    ret = STATE.df[STATE.df["is_return"]] if "is_return" in STATE.df else STATE.df
    by = ret.get("归因依据")
    info.update({
        "available": True,
        "trained_at": meta.get("trained_at"),
        "grouped_cv_acc": meta.get("grouped_cv_acc"),
        "n_train": meta.get("n_train"),
        "by_rule": int((by == "rule").sum()) if by is not None else 0,
        "by_model": int((by == "model").sum()) if by is not None else 0,
    })
    return info


def _state_core() -> dict:
    """与请求者无关的计算部分：进缓存，同一份数据只算一次。"""
    def build():
        ag = STATE.agent
        per = ag.current
        return {
            "periods": ag.periods,
            "current": per,
            "baseline": ag.baseline,
            "kpi": metrics.kpi(STATE.df, per, compare_to=ag.baseline),
            "attribution": metrics.attribution(STATE.df, per),
            "subtypes": metrics.subtype_split(STATE.df, per),
            "products": ag._sku_rows(),
            "ab": ag.ab,
            "report": STATE.report,
            "rag": STATE.retriever.info(),
            "model": _model_info(),
            "compare": metrics.compare_periods(STATE.df, ag.baseline, per),
            "loaded_at": STATE.loaded_at,
        }

    return STATE.memo(("state-core",), build)


def _state_payload() -> dict:
    STATE.ensure()
    body = dict(_state_core())
    body["user"] = _user()
    body["store"] = (session.get("user") or {}).get("store") or STATE.agent.store
    return body


class StateResource(Resource):
    def get(self):
        if not _user():
            return err("未登录", 401)
        return ok(_state_payload())


class PeriodResource(Resource):
    def get(self, name):
        if not _user():
            return err("未登录", 401)
        STATE.ensure()
        if name not in STATE.agent.periods:
            return err("周期不存在", 404)
        return ok(STATE.memo(("period", name), lambda: {
            "period": name,
            "kpi": metrics.kpi(STATE.df, name),
            "attribution": metrics.attribution(STATE.df, name),
            "subtypes": metrics.subtype_split(STATE.df, name),
        }))


# --------------------------------------------------------------------- 对话
def _sse(payload) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


# 块间留一点间隔，让回答是「一条条出来」而不是一次性糊上去。
# 30-45 ms 是试出来的：再快就看不出是流式，再慢就变成等。
# 首块不受影响——第一句永远是立即到的。
STREAM_GAP = float(os.environ.get("STREAM_GAP_MS", "40")) / 1000.0

# 但固定 40 ms 有个毛病：回答越长，末端越慢。一轮 13 个块就是 520 ms 的纯等待，
# 比计算本身（25 ms）贵二十倍，用户最后一条要等到半秒后才出来。
# 所以给每一轮一个总预算，按块数平摊：块多的时候每块间隔变小，
# 观感仍是逐条出现，但整轮的下限被钉在预算上。
STREAM_BUDGET = float(os.environ.get("STREAM_BUDGET_MS", "180")) / 1000.0

# --------------------------------------------------------------------- 润色层
# 规则引擎算完立刻推全部块（首块 0.6 ms），大模型润色走的是「后补一句」的路子：
# 线程在块还没推完时就发出去，块推完再取结果。也就是说那 1 秒的模型往返
# 被藏在了本来就有的流式节奏里，用户感知不到额外等待。
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT_S", "8"))

# 只给「有实打实结论可复述」的意图润色。日常对话、范围外、能力说明不润：
# 这三类没有事实包，让模型张嘴就是给它机会编。
#
# multi（一句话问了好几件事）也不润：单个模块润一次要 N 次模型往返，延迟翻倍；
# 整篇润一次又会把编号标题和分块结构抹平——拆开答的意义就没了。
# 分段标题本身已经由规则拼好，不缺这一步。
LLM_INTENTS = {"overview", "why", "compare", "finance", "advice", "ab",
               "evidence", "dataset"}


class ChatResource(Resource):
    """
    SSE 流式回答。

    先吐一个 start 事件再算答案，是因为浏览器拿到第一个字节才认为响应开始，
    这样 TTFB 只有一次 TCP 往返，而不是「等规则引擎算完再建连」。
    过去每个块之间还 sleep 20-50 ms 假装打字，纯属自伤，已去掉；
    逐块到达的观感改由前端做动画错峰，不再占用网络时间。
    """

    def post(self):
        guard = need("chat")
        if guard:
            return guard
        STATE.ensure()
        body = request.get_json(silent=True) or {}
        q = (body.get("q") or "").strip()
        if not q:
            return err("问题不能为空", 400)
        period = body.get("period")
        if period and period not in STATE.agent.periods:
            period = None

        if body.get("stream") is False:
            # 非流式这条只给脚本和自检用，不讲究延迟，直接同步润色
            out = STATE.agent.ask(q, period=period)
            if out["intent"] in LLM_INTENTS and llm_client.enabled():
                facts = llm_client.facts_from_blocks(
                    out["blocks"], q, out["intent"],
                    period or getattr(STATE.agent, "current", ""))
                out["polish"] = llm_client.polish(facts, timeout=LLM_TIMEOUT)
            return ok(out)

        def gen():
            yield _sse({"type": "start", "ts": int(time.time() * 1000)})
            t_calc = time.perf_counter()
            try:
                res = STATE.agent.ask(q, period=period)
            except Exception as e:  # noqa: BLE001
                log.exception("对话处理失败 q=%s", q[:60])
                yield _sse({"type": "error", "message": "处理失败，请稍后重试"})
                yield _sse({"type": "done"})
                yield "data: [DONE]\n\n"
                return
            calc_ms = int((time.perf_counter() - t_calc) * 1000)
            yield _sse({"type": "meta", "intent": res["intent"],
                        "receipt": res["receipt"], "suggest": res["suggest"]})

            blocks = res["blocks"]
            # 先把润色请求发出去，再慢慢推块——模型往返与流式节奏重叠，不叠加
            box = {}
            th = None
            if res["intent"] in LLM_INTENTS and llm_client.enabled():
                facts = llm_client.facts_from_blocks(
                    blocks, q, res["intent"], period or getattr(STATE.agent, "current", ""))

                def _run():
                    try:
                        box["r"] = llm_client.polish(facts, timeout=LLM_TIMEOUT)
                    except Exception as e:  # noqa: BLE001
                        box["r"] = {"text": "", "accepted": False, "ms": 0,
                                    "model": llm_client.model_name(),
                                    "reason": f"调用失败：{e.__class__.__name__}"}

                th = threading.Thread(target=_run, name="llm-polish", daemon=True)
                th.start()

            # 间隔按块数平摊，避免长回答越拖越久（见 STREAM_BUDGET 的说明）
            gap = STREAM_GAP
            if STREAM_BUDGET > 0 and len(blocks) > 1:
                gap = min(STREAM_GAP, STREAM_BUDGET / (len(blocks) - 1))
            for i, b in enumerate(blocks):
                yield _sse({"type": "block", "index": i, "block": b})
                if i + 1 < len(blocks) and gap > 0:
                    time.sleep(gap)

            # 润色结果作为独立事件后补。超时就不推——少一句话比多等一句好。
            if th is not None:
                th.join(timeout=LLM_TIMEOUT + 1.0)
                r = box.get("r")
                if r:
                    yield _sse({"type": "polish", "text": r["text"],
                                "accepted": r["accepted"], "reason": r["reason"],
                                "ms": r["ms"], "model": r["model"]})
                else:
                    yield _sse({"type": "polish", "text": "", "accepted": False,
                                "reason": f"润色超时（{LLM_TIMEOUT:.0f}s），已跳过",
                                "ms": int(LLM_TIMEOUT * 1000),
                                "model": llm_client.model_name()})

            yield _sse({"type": "done", "elapsed_ms": calc_ms})
            yield "data: [DONE]\n\n"

        resp = Response(stream_with_context(gen()), mimetype="text/event-stream")
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["X-Accel-Buffering"] = "no"
        # 不要自己加 Connection: keep-alive。Werkzeug 开发服务器走 HTTP/1.0，
        # 发完响应就关连接，写着 keep-alive 会让客户端在旧连接上等下一个响应等到超时。
        return resp


# --------------------------------------------------------------------- 行级详情
class DetailResource(Resource):
    """
    点回答里表格的某一行，右侧回执栏展开这一条的来龙去脉。
    与对话走同一套计算函数，数字不会出现两套口径。
    """

    def post(self):
        if not _user():
            return err("未登录", 401)
        STATE.ensure()
        body = request.get_json(silent=True) or {}
        kind = body.get("kind") or "reason"
        code = body.get("code") or ""
        subtype = body.get("subtype") or ""
        period = body.get("period") or STATE.agent.current
        if period not in STATE.agent.periods:
            period = STATE.agent.current
        data = STATE.memo(("detail", kind, code, subtype, period),
                          lambda: STATE.agent.detail(kind, code, subtype, period))
        return ok(data)


# --------------------------------------------------------------------- 数据集
def _upload_reason(e: Exception) -> str:
    """
    把解析异常翻译成商家能照着改的一句话。

    data_loader 抛的 ValueError 是我们自己写的中文说明（「缺少必需列：review」
    这类），原样透出；其余异常（pandas 的 KeyError、openpyxl 的 BadZipFile）
    里面带内部路径与列名，只进日志，不回显。
    """
    msg = str(e or "").strip()
    if isinstance(e, ValueError) and msg and len(msg) <= 200:
        return f"解析失败：{msg}"
    if isinstance(e, UnicodeDecodeError):
        return "编码无法识别，请另存为 UTF-8 或 GBK 再传"
    return "文件解析失败：表头或编码不符合要求。可先下载演示集，对照列名后再试"


class UploadResource(Resource):
    def post(self):
        guard = need("dataset")
        if guard:
            return guard
        f = request.files.get("file")
        if not f:
            return err("没有收到文件", 400)
        # 扩展名 + 魔数 + 空文件：改名成 .csv 的 exe 进不来
        try:
            security.check_upload(f)
        except security.UploadError as e:
            return err(str(e), 400)

        raw = f.read()
        # 替换还是追加：真实商家是「每周导一次」，不是「每次全量重传」。
        # 追加时按订单号去重，上周的订单这次还在文件里也不会入库两遍。
        mode = (request.form.get("mode") or "replace").strip().lower()
        if mode not in ("replace", "append"):
            return err("mode 只能是 replace 或 append", 400)
        t0 = time.time()
        try:
            rep = STATE.load(io.BytesIO(raw), f.filename, mode=mode)
        except Exception as e:  # noqa: BLE001
            # 解析失败的完整堆栈进日志，给用户看的是能照着改的一句话。
            # 我们不把 Exception 原文直接甩到页面上——那里面有 pandas 的内部路径。
            log.warning("上传解析失败 file=%s size=%d err=%s: %s",
                        f.filename, len(raw), e.__class__.__name__, e)
            return err(_upload_reason(e), 400)
        log.info("数据集已更换 file=%s mode=%s rows=%d ms=%d",
                 f.filename, mode, rep["rows"], int((time.time() - t0) * 1000))
        return ok({
            "report": rep,
            "state": _state_payload(),
            "brief": STATE.agent.brief(),
            "elapsed_ms": int((time.time() - t0) * 1000),
        })


class ResetResource(Resource):
    def post(self):
        guard = need("dataset")
        if guard:
            return guard
        # 「退回演示集」要真的退回去：连库一起清，否则重启又回到那份上传的数据，
        # 界面上写着「演示集」、实际跑的是商家数据，这种事没法解释。
        cleared = 0
        try:
            store = store_mod.get_store()
            cleared = store.count()
            store.clear()
        except Exception as e:  # noqa: BLE001
            log.warning("清空存储失败：%s: %s", e.__class__.__name__, e)
        rep = STATE.load()
        rep["cleared_rows"] = cleared
        return ok({"report": rep, "state": _state_payload()})


class SampleResource(Resource):
    """下载内置演示集，商家可对照自己的导出字段。"""

    def get(self):
        if not _user():
            return err("未登录", 401)
        path = os.path.join(DATA, "reviews_demo.csv")
        return send_file(path, as_attachment=True, download_name="reviews_demo.csv",
                         mimetype="text/csv")


# --------------------------------------------------------------------- 财务
def _num(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _fin_args():
    # 拆成两行写：原来那句 `a or {} if cond else {}` 靠运算符优先级，
    # 读的人要多想一秒才知道 cond 为假时连 json 都不解析。
    body = {}
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
    per = body.get("period") or STATE.agent.current
    ab = STATE.agent.ab
    delta = _num(body.get("delta_pt"), abs(ab["delta_pt"]) if ab else 3.0)
    return body, per, ab, delta


class FinanceResource(Resource):
    def get(self):
        return self._handle()

    def post(self):
        return self._handle()

    def _handle(self):
        # 客服主管不看财务：前端会禁用入口，这里再拦一次才是真的拦住了
        guard = need("finance")
        if guard:
            return guard
        STATE.ensure()
        body, per, ab, delta = _fin_args()
        orders = _num(body.get("monthly_orders"))
        aov = _num(body.get("aov"))
        onetime = _num(body.get("onetime"), metrics.DEFAULT_INVEST["onetime"])
        monthly = _num(body.get("monthly"), metrics.DEFAULT_INVEST["monthly"])

        fin = metrics.finance_model(STATE.df, per, delta, monthly_orders=orders, aov=aov,
                                    onetime=onetime, monthly=monthly)
        rows = _sensitivity(per, orders, aov)
        return ok({
            "finance": fin,
            "sensitivity": rows,
            "verdict": metrics.business_verdict(fin, ab),
            "ab": ab,
            "editable": "finance_edit" in (_user()["caps"]),
            "defaults": metrics.DEFAULT_INVEST,
        })


def _sensitivity(per, orders=None, aov=None):
    key = ("sens", per, orders, aov)
    return STATE.memo(key, lambda: metrics.sensitivity(STATE.df, per, monthly_orders=orders,
                                                       aov=aov))


# --------------------------------------------------------------------- 出图
class ChartResource(Resource):
    kind = "bar"

    def get(self):
        if not _user():
            return err("未登录", 401)
        STATE.ensure()
        per = request.args.get("period") or STATE.agent.current
        key = ("png", self.kind, per, request.args.get("kind", ""),
               request.args.get("reason", ""),
               (session.get("user") or {}).get("store", ""))
        png = STATE.memo(key, lambda: self._render(per))
        resp = send_file(io.BytesIO(png), mimetype="image/png")
        resp.headers["Cache-Control"] = "public, max-age=300"
        return resp

    def _render(self, per: str) -> bytes:  # pragma: no cover - 由子类实现
        raise NotImplementedError


class AttributionChart(ChartResource):
    kind = "attr"

    def _render(self, per):
        kind = request.args.get("kind", "bar")
        attr = STATE.memo(("attr", per), lambda: metrics.attribution(STATE.df, per))
        title = f"{per} 期 · 退货原因{'构成' if kind == 'pie' else '归因分布'}"
        return charts.attribution_pie(attr, title) if kind == "pie" \
            else charts.attribution_bar(attr, title)


class FinanceChart(ChartResource):
    kind = "finance"

    def _render(self, per):
        return charts.finance_curve(_sensitivity(per))


class CostChart(ChartResource):
    kind = "cost"

    def _render(self, per):
        labels = [n for _, n, _ in metrics.COST_FIELDS]
        return charts.cost_stack(_sensitivity(per), labels)


class CardChart(ChartResource):
    kind = "card"

    def _render(self, per):
        from core import advice as advice_mod

        code = request.args.get("reason") or "SIZE"
        ad = advice_mod.for_reason(code, STATE.agent.ab)
        eff = ad.get("effect") or {}
        basis = eff.get("note") if eff.get("basis") == "measured" else "该原因未做对照实验，效果待验证"
        return charts.script_card(
            reason_name(code),
            ad["actions"][0]["script"],
            "本店 A/B 实测" if eff.get("basis") == "measured" else "待验证",
            basis or "",
            store=(session.get("user") or {}).get("store", "智愈退单"),
        )


def reason_name(code: str) -> str:
    from core.classifier import REASON_DEFS
    return REASON_DEFS.get(code, {}).get("name", code)


# --------------------------------------------------------------------- 整改清单导出
class ExportPlanResource(Resource):
    """
    `export` 这个权限从第一版就挂在店主和运营身上，界面上却一直没有出口。
    这里补上：导出一张能直接甩进直播团队群的执行表，不是把对话记录打成 txt。

    走 GET 而不是 POST：下载类接口用 GET 才能被浏览器的 <a download> 直接接住，
    也就不需要在前端拼 Blob。
    """

    def get(self):
        guard = need("export")
        if guard:
            return guard
        STATE.ensure()
        per = request.args.get("period") or STATE.agent.current
        if per not in STATE.agent.periods:
            per = STATE.agent.current
        blob = report.plan_csv(STATE.df, per, STATE.agent.ab)
        log.info("导出整改清单 period=%s bytes=%d", per, len(blob))
        return send_file(io.BytesIO(blob), mimetype="text/csv; charset=utf-8",
                         as_attachment=True, download_name=report.filename(per))


# --------------------------------------------------------------------- 图像通道
class AnalyzeImageResource(Resource):
    """
    多模态之图像通道：把商家上传的买家实拍图与商详主图比对，
    用 PIL 算平均色相/亮度/饱和度偏移，作为「色差」这一路证据。
    只做颜色类判定，不假装能识别做工或材质。
    """

    def post(self):
        if not _user():
            return err("未登录", 401)
        f1 = request.files.get("buyer")
        f2 = request.files.get("listing")
        if not f1:
            return err("请上传买家实拍图", 400)
        try:
            from PIL import Image
            import colorsys

            def stat(fp):
                img = Image.open(fp).convert("RGB").resize((96, 96))
                px = list(img.getdata())
                h = s = v = 0.0
                for r, g, b in px:
                    hh, ss, vv = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
                    h += hh
                    s += ss
                    v += vv
                n = len(px)
                return (h / n) * 360, s / n, v / n * 255

            h1, s1, v1 = stat(f1)
            if f2:
                h2, s2, v2 = stat(f2)
            else:
                h2, s2, v2 = h1, s1, v1
            dh = abs(h1 - h2)
            dh = min(dh, 360 - dh)
            feat = {"hue_shift": round(dh, 2), "sat_shift": round(s1 - s2, 4),
                    "bright_shift": round(v1 - v2, 2)}
            from core.classifier import image_scores
            sc = image_scores(feat)
            return ok({
                "features": feat,
                "evidence_score": sc,
                "verdict": "色差证据成立" if sc["COLOR"] >= 1.5
                           else ("色差证据较弱" if sc["COLOR"] > 0 else "未检出色差"),
                "note": "色相阈值 8 度、亮度阈值 18、饱和度阈值 0.10 起算；"
                        "仅作为色差这一路的加分项，不单独定因。",
            })
        except Exception as e:  # noqa: BLE001
            return err(f"图像解析失败：{e}", 400)


# --------------------------------------------------------------------- 员工管理
class StaffResource(Resource):
    """
    老板的员工名册。

    四个接口全部走 need("staff")，而这个 cap 只挂给 owner：
    前端不显示页签只是不给入口，真正的闸门在这里。删人与重置密码尤其不能只靠界面。
    """

    def get(self):
        guard = need("staff")
        if guard:
            return guard
        return ok({
            "staff": staff.list_staff(),
            "stat": staff.stat(),
            "roles": [{"code": k, "name": v["name"], "who": v["who"], "desc": v["desc"]}
                      for k, v in ROLES.items()],
        })

    def post(self):
        """新增员工，返回这一次的明文密码。库里只有加盐哈希，丢了只能重置。"""
        guard = need("staff")
        if guard:
            return guard
        body = request.get_json(silent=True) or {}
        me = _user()
        try:
            rec = staff.create(body.get("name") or "", body.get("role") or "",
                               (body.get("username") or "").strip(), by=me["name"])
        except ValueError as e:
            return err(str(e), 400)
        return ok(rec)


class StaffItemResource(Resource):
    def delete(self, username):
        guard = need("staff")
        if guard:
            return guard
        me = _user()
        try:
            rec = staff.delete(username, me=me["username"])
        except ValueError as e:
            return err(str(e), 400)
        return ok(rec)


class StaffResetResource(Resource):
    def post(self, username):
        guard = need("staff")
        if guard:
            return guard
        try:
            return ok(staff.reset_password(username))
        except ValueError as e:
            return err(str(e), 404)


# --------------------------------------------------------------------- 运行信息
class HealthResource(Resource):
    def get(self):
        STATE.ensure()
        try:
            st = store_mod.get_store().health()
        except Exception as e:  # noqa: BLE001
            st = {"backend": "unknown", "ready": False, "error": e.__class__.__name__}
        return ok({
            "rows": len(STATE.df),
            "loaded_at": STATE.loaded_at,
            "source": STATE.source,
            "load_ms": STATE.load_ms,
            "dense_ready": STATE.retriever.matrix is not None if STATE.retriever else False,
            "storage": st,
            "llm": llm_client.stat(),
        })


class MetaResource(Resource):
    """自描述：把已注册的资源列出来，方便对接口和写文档。"""

    def get(self):
        rows = []
        for rule in sorted(app.url_map.iter_rules(), key=lambda r: str(r)):
            p = str(rule)
            if not (p.startswith("/api") or p == "/healthz"):
                continue
            methods = sorted(m for m in rule.methods
                             if m not in ("HEAD", "OPTIONS"))
            rows.append({"path": p, "methods": methods,
                         "stream": p == "/api/chat"})
        return ok({"endpoints": rows, "count": len(rows)})


# --------------------------------------------------------------------- 注册路由
api.add_resource(LoginResource, "/api/login")
api.add_resource(LogoutResource, "/api/logout")
api.add_resource(MeResource, "/api/me")
api.add_resource(StateResource, "/api/state")
api.add_resource(PeriodResource, "/api/period/<string:name>")
api.add_resource(ChatResource, "/api/chat")
api.add_resource(DetailResource, "/api/detail")
api.add_resource(StaffResource, "/api/staff")
api.add_resource(StaffItemResource, "/api/staff/<string:username>")
api.add_resource(StaffResetResource, "/api/staff/<string:username>/reset")
api.add_resource(UploadResource, "/api/dataset/upload")
api.add_resource(ResetResource, "/api/dataset/reset")
api.add_resource(SampleResource, "/api/dataset/sample")
api.add_resource(FinanceResource, "/api/finance")
api.add_resource(ExportPlanResource, "/api/export/plan")
api.add_resource(AttributionChart, "/api/chart/attribution.png")
api.add_resource(FinanceChart, "/api/chart/finance.png")
api.add_resource(CostChart, "/api/chart/cost.png")
api.add_resource(CardChart, "/api/chart/card.png")
api.add_resource(AnalyzeImageResource, "/api/analyze-image")
api.add_resource(HealthResource, "/healthz")
api.add_resource(MetaResource, "/api/meta")


# --------------------------------------------------------------------- 错误兜底
@api.representation("application/json")
def _json_out(data, code, headers=None):
    resp = app.response_class(json.dumps(data, ensure_ascii=False),
                              mimetype="application/json", status=code)
    resp.headers.extend(headers or {})
    return resp


# 框架自带的这几类描述是英文句子（"The method is not allowed for ..."），
# 换成人话给商家看；400/401/403 则保住我们自己写的中文说明。
_HTTP_MSG = {
    400: "请求格式不正确",
    401: "未登录",
    403: "没有该操作权限",
    404: "接口不存在",
    405: "该方法不被支持",
    413: f"上传文件超过 {settings.MAX_UPLOAD_MB}MB 上限，请拆分后再传",
    429: "请求过于频繁",
}


def _handle_error(e):
    code = getattr(e, "code", 500)
    if not isinstance(code, int):
        code = 500
    msg = getattr(e, "description", None) or str(e) or "服务器内部错误"
    if code in _HTTP_MSG:
        msg = _HTTP_MSG[code]
    if code >= 500:
        # 堆栈进日志（带 request id），页面上只给一句话。
        # 生产模式下连 str(e) 都不回显——异常消息里常有绝对路径与表结构。
        log.exception("未处理异常 rid=%s", getattr(g, "rid", "-"))
        if settings.IS_PROD:
            msg = "服务器内部错误，请联系管理员并提供请求编号"
    payload = json.dumps({"ok": False, "error": msg}, ensure_ascii=False)
    return app.response_class(payload, mimetype="application/json", status=code)


api.handle_error = _handle_error


# 路由层错误（路径不存在、方法不对、上传超限）不走 flask-restful 的 handle_error，
# 默认会吐一页 Werkzeug 的 HTML。接口约定的是「返回体统一为 {ok,error}」，
# 前端 fetch 拿到 HTML 会在 res.json() 那一行炸掉——补上这一层。
@app.errorhandler(HTTPException)
def _http_error(e):
    code = int(getattr(e, "code", 500) or 500)
    if code < 400:
        code = 500
    if code >= 500:
        log.exception("HTTP %s rid=%s", code, getattr(g, "rid", "-"))
    msg = _HTTP_MSG.get(code) or ("服务器内部错误" if code >= 500 else "请求失败")

    if request.path.startswith(("/api", "/healthz")):
        payload = json.dumps({"ok": False, "error": msg}, ensure_ascii=False)
        return app.response_class(payload, mimetype="application/json", status=code)

    # 页面路径给一张能看懂的落地页，不要甩 Werkzeug 的英文调试页
    return app.response_class(
        f"<!doctype html><meta charset=utf-8><title>{code}</title>"
        f"<div style='font:16px/1.7 system-ui;padding:60px;color:#333'>"
        f"<h1 style='font-size:44px;margin:0'>{code}</h1><p>{msg}</p>"
        f"<p><a href='/' style='color:#a33'>回首页</a></p></div>",
        status=code, mimetype="text/html")


# --------------------------------------------------------------------- 启动
def bootstrap():
    staff.init()
    STATE.load()


def _report_runtime(elapsed_ms: int) -> None:
    st = llm_client.stat()
    log.info("数据集就绪 %d 条 · %d 个周期 · 装载 %d ms",
             len(STATE.df), len(STATE.agent.periods), elapsed_ms)
    if st["on"]:
        log.info("润色层已启用：%s（仅改写措辞，数字由规则引擎给出）", st["model"])
    elif st["has_key"]:
        log.info("润色层被 LLM_ON=0 关闭，全程使用模板文案")
    else:
        log.info("未配置 LLM_API_KEY，润色层不启用，模板文案照常可用")
    log.info("运行模式 %s · 会话 %d 小时 · 上传上限 %dMB · 来源校验 %s",
             "生产" if settings.IS_PROD else "开发", settings.SESSION_HOURS,
             settings.MAX_UPLOAD_MB, "开启")


if __name__ == "__main__":
    t = time.time()
    bootstrap()
    _report_runtime(int((time.time() - t) * 1000))
    if settings.IS_PROD:
        log.warning("检测到 ZY_ENV=prod：请用 wsgi.py + waitress 启动，"
                    "Flask 自带服务器只适合开发（单进程、无超时保护）")
    port = int(os.environ.get("PORT", 5180))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
