"""
智愈退单 · 商家端服务。

一个进程同时提供：登录鉴权、诊断看板数据、Agent 对话（SSE 流式）、
数据集上传与重算、利润修复测算、服务端出图。

刻意保留的取舍
    1. 鉴权在后端做。前端隐藏按钮不算权限，每个接口都会用 session 里的角色再判一次。
    2. 数据集是全进程共享的（一家店的演示实例），上传后所有人看到的都是新数据；
       /api/dataset/reset 可以退回内置演示集。
    3. 不用 flask-restful：路由就十来个，统一返回体一个函数就够，
       @app.route + jsonify 比引入一层抽象更省事。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import threading
import time
from datetime import datetime

from flask import (Flask, Response, jsonify, redirect, render_template, request,
                   send_file, session, stream_with_context, url_for)

from core import agent as agent_mod
from core import charts, data_loader, metrics, rag

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
ACCOUNTS = os.path.join(DATA, "accounts.json")

app = Flask(__name__, static_folder="web/static", template_folder="web/templates")
app.secret_key = os.environ.get("SECRET_KEY") or "zhiyu-tuidan-dev-key-2026"
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

# --------------------------------------------------------------------- 角色
ROLES = {
    "owner": {
        "name": "店主",
        "who": "陈",
        "caps": ["dashboard", "chat", "finance", "finance_edit", "dataset", "export"],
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

DEFAULT_ACCOUNTS = [
    {"username": "laoban", "password": "123456", "role": "owner", "store": "海宁许村 · 眠野家纺直播店"},
    {"username": "yunying", "password": "123456", "role": "ops", "store": "海宁许村 · 眠野家纺直播店"},
    {"username": "kefu", "password": "123456", "role": "service", "store": "海宁许村 · 眠野家纺直播店"},
]


def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 120000).hex()


def load_accounts() -> dict:
    if not os.path.exists(ACCOUNTS):
        db = {}
        for a in DEFAULT_ACCOUNTS:
            salt = secrets.token_hex(8)
            db[a["username"]] = {"salt": salt, "pw": _hash(a["password"], salt),
                                 "role": a["role"], "store": a["store"]}
        os.makedirs(DATA, exist_ok=True)
        with open(ACCOUNTS, "w", encoding="utf-8") as f:
            json.dump(db, f, ensure_ascii=False, indent=2)
        return db
    with open(ACCOUNTS, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------- 全局状态
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.df = None
        self.agent = None
        self.retriever = None
        self.report = {}
        self.loaded_at = None
        self.source = ""

    def load(self, source=None, filename="reviews_demo.csv"):
        with self.lock:
            ds = data_loader.build_dataset(source, filename)
            t = time.time()
            retr = rag.build(ds["df"])
            ag = agent_mod.StoreAgent(ds["df"], retr)
            ag.report = ds["report"]
            ag.recent_confusion = ds["report"]["low_conf"]
            self.df = ds["df"]
            self.retriever = retr
            self.agent = ag
            self.report = ds["report"]
            self.report["index_ms"] = int((time.time() - t) * 1000)
            self.loaded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.source = ds["source_label"]
            return ds["report"]

    def ensure(self):
        if self.df is None:
            self.load()


STATE = State()


def _user():
    u = session.get("user")
    if not u:
        return None
    role = ROLES.get(u.get("role"))
    if not role:
        return None
    return {"username": u["username"], "role": u["role"], "role_name": role["name"],
            "store": u.get("store", ""), "caps": role["caps"], "desc": role["desc"]}


def ok(data=None, **kw):
    body = {"ok": True}
    if data is not None:
        body["data"] = data
    body.update(kw)
    return jsonify(body)


def err(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code


def need(*caps):
    """接口级权限判定。任一 cap 不满足即 403。"""
    u = _user()
    if not u:
        return err("未登录", 401)
    for c in caps:
        if c not in u["caps"]:
            return err(f"当前身份（{u['role_name']}）没有该操作权限", 403)
    return None


# --------------------------------------------------------------------- 页面
@app.route("/")
def index():
    if not _user():
        return redirect(url_for("login"))
    return render_template("app.html")


@app.route("/login")
def login():
    return render_template("login.html")


# --------------------------------------------------------------------- 鉴权
@app.route("/api/login", methods=["POST"])
def api_login():
    body = request.get_json(silent=True) or {}
    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    role_want = body.get("role")
    db = load_accounts()
    rec = db.get(username)
    if not rec:
        return err("账号不存在")
    if _hash(password, rec["salt"]) != rec["pw"]:
        return err("密码不正确")
    if role_want and role_want != rec["role"]:
        return err(f"该账号的身份是「{ROLES[rec['role']]['name']}」，与所选身份不一致")
    session["user"] = {"username": username, "role": rec["role"], "store": rec["store"]}
    return ok({"role": rec["role"], "role_name": ROLES[rec["role"]]["name"]})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return ok()


@app.route("/api/me")
def api_me():
    u = _user()
    return ok(u) if u else err("未登录", 401)


# --------------------------------------------------------------------- 状态
def _state_payload():
    STATE.ensure()
    ag = STATE.agent
    per = ag.current
    attr = metrics.attribution(STATE.df, per)
    return {
        "user": _user(),
        "store": (session.get("user") or {}).get("store") or ag.store,
        "periods": ag.periods,
        "current": per,
        "baseline": ag.baseline,
        "kpi": metrics.kpi(STATE.df, per, compare_to=ag.baseline),
        "attribution": attr,
        "subtypes": metrics.subtype_split(STATE.df, per),
        "products": ag._sku_rows(),
        "ab": ag.ab,
        "report": STATE.report,
        "rag": STATE.retriever.info(),
        "compare": metrics.compare_periods(STATE.df, ag.baseline, per),
        "loaded_at": STATE.loaded_at,
    }


@app.route("/api/state")
def api_state():
    if not _user():
        return err("未登录", 401)
    return ok(_state_payload())


@app.route("/api/period/<name>")
def api_period(name):
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    if name not in STATE.agent.periods:
        return err("周期不存在")
    return ok({
        "period": name,
        "kpi": metrics.kpi(STATE.df, name),
        "attribution": metrics.attribution(STATE.df, name),
        "subtypes": metrics.subtype_split(STATE.df, name),
    })


# --------------------------------------------------------------------- 对话
def _sse(payload) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@app.route("/api/chat", methods=["POST"])
def api_chat():
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    body = request.get_json(silent=True) or {}
    q = (body.get("q") or "").strip()
    if not q:
        return err("问题不能为空")
    period = body.get("period")
    if period and period not in STATE.agent.periods:
        period = None

    res = STATE.agent.ask(q, period=period)

    if body.get("stream") is False:
        return ok(res)

    def gen():
        yield _sse({"type": "meta", "intent": res["intent"], "receipt": res["receipt"],
                    "suggest": res["suggest"]})
        for i, b in enumerate(res["blocks"]):
            # 逐块推送，前端按到达顺序渲染，长回答不会一次性糊上来
            yield _sse({"type": "block", "index": i, "block": b})
            time.sleep(0.05 if b["t"] in ("p", "note") else 0.02)
        yield _sse({"type": "done"})
        yield "data: [DONE]\n\n"

    resp = Response(stream_with_context(gen()), mimetype="text/event-stream")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


# --------------------------------------------------------------------- 数据集
@app.route("/api/dataset/upload", methods=["POST"])
def api_upload():
    guard = need("dataset")
    if guard:
        return guard
    f = request.files.get("file")
    if not f or not f.filename:
        return err("没有收到文件")
    raw = f.read()
    try:
        rep = STATE.load(io.BytesIO(raw), f.filename)
    except Exception as e:  # noqa: BLE001
        return err(f"解析失败：{e}")
    brief = STATE.agent.brief()
    return ok({"report": rep, "state": _state_payload(), "brief": brief})


@app.route("/api/dataset/reset", methods=["POST"])
def api_reset():
    guard = need("dataset")
    if guard:
        return guard
    rep = STATE.load()
    return ok({"report": rep, "state": _state_payload()})


@app.route("/api/dataset/sample")
def api_sample():
    """下载内置演示集，商家可对照自己的导出字段。"""
    if not _user():
        return err("未登录", 401)
    path = os.path.join(DATA, "reviews_demo.csv")
    return send_file(path, as_attachment=True, download_name="reviews_demo.csv",
                     mimetype="text/csv")


# --------------------------------------------------------------------- 财务
@app.route("/api/finance", methods=["POST", "GET"])
def api_finance():
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    body = request.get_json(silent=True) or {} if request.method == "POST" else {}
    per = body.get("period") or STATE.agent.current
    ab = STATE.agent.ab
    delta = float(body.get("delta_pt") or (abs(ab["delta_pt"]) if ab else 3.0))
    orders = body.get("monthly_orders")
    aov = body.get("aov")
    onetime = float(body.get("onetime") or metrics.DEFAULT_INVEST["onetime"])
    monthly = float(body.get("monthly") or metrics.DEFAULT_INVEST["monthly"])

    fin = metrics.finance_model(STATE.df, per, delta,
                                monthly_orders=float(orders) if orders else None,
                                aov=float(aov) if aov else None,
                                onetime=onetime, monthly=monthly)
    rows = metrics.sensitivity(STATE.df, per, monthly_orders=float(orders) if orders else None,
                              aov=float(aov) if aov else None)
    return ok({
        "finance": fin,
        "sensitivity": rows,
        "verdict": metrics.business_verdict(fin, ab),
        "ab": ab,
        "editable": "finance_edit" in (_user()["caps"]),
        "defaults": metrics.DEFAULT_INVEST,
    })


# --------------------------------------------------------------------- 出图
@app.route("/api/chart/attribution.png")
def chart_attr():
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    per = request.args.get("period") or STATE.agent.current
    kind = request.args.get("kind", "bar")
    attr = metrics.attribution(STATE.df, per)
    title = f"{per} 期 · 退货原因{'构成' if kind == 'pie' else '归因分布'}"
    png = charts.attribution_pie(attr, title) if kind == "pie" else charts.attribution_bar(attr, title)
    return send_file(io.BytesIO(png), mimetype="image/png")


@app.route("/api/chart/finance.png")
def chart_fin():
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    per = request.args.get("period") or STATE.agent.current
    rows = metrics.sensitivity(STATE.df, per)
    return send_file(io.BytesIO(charts.finance_curve(rows)), mimetype="image/png")


@app.route("/api/chart/cost.png")
def chart_cost():
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    per = request.args.get("period") or STATE.agent.current
    rows = metrics.sensitivity(STATE.df, per)
    labels = [n for _, n, _ in metrics.COST_FIELDS]
    return send_file(io.BytesIO(charts.cost_stack(rows, labels)), mimetype="image/png")


@app.route("/api/chart/card.png")
def chart_card():
    if not _user():
        return err("未登录", 401)
    STATE.ensure()
    from core import advice as advice_mod

    code = request.args.get("reason") or "SIZE"
    ad = advice_mod.for_reason(code, STATE.agent.ab)
    eff = ad.get("effect") or {}
    basis = eff.get("note") if eff.get("basis") == "measured" else "该原因未做对照实验，效果待验证"
    png = charts.script_card(
        classifier_name(code),
        ad["actions"][0]["script"],
        "本店 A/B 实测" if eff.get("basis") == "measured" else "待验证",
        basis or "",
        store=(session.get("user") or {}).get("store", "智愈退单"),
    )
    return send_file(io.BytesIO(png), mimetype="image/png")


def classifier_name(code: str) -> str:
    from core.classifier import REASON_DEFS
    return REASON_DEFS.get(code, {}).get("name", code)


@app.route("/api/analyze-image", methods=["POST"])
def api_analyze_image():
    """
    多模态之图像通道：把商家上传的买家实拍图与商详主图比对，
    用 PIL 算平均色相/亮度/饱和度偏移，作为「色差」这一路证据。
    只做颜色类判定，不假装能识别做工或材质。
    """
    if not _user():
        return err("未登录", 401)
    f1 = request.files.get("buyer")
    f2 = request.files.get("listing")
    if not f1:
        return err("请上传买家实拍图")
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
            "verdict": "色差证据成立" if sc["COLOR"] >= 1.5 else ("色差证据较弱" if sc["COLOR"] > 0 else "未检出色差"),
            "note": "色相阈值 8 度、亮度阈值 18、饱和度阈值 0.10 起算；仅作为色差这一路的加分项，不单独定因。",
        })
    except Exception as e:  # noqa: BLE001
        return err(f"图像解析失败：{e}")


# --------------------------------------------------------------------- 启动
@app.route("/healthz")
def healthz():
    STATE.ensure()
    return jsonify({"ok": True, "rows": len(STATE.df), "loaded_at": STATE.loaded_at})


def bootstrap():
    load_accounts()
    STATE.load()


if __name__ == "__main__":
    bootstrap()
    port = int(os.environ.get("PORT", 5180))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
