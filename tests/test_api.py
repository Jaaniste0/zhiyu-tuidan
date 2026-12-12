"""
接口层测试：鉴权、权限矩阵、来源校验、安全头、上传守卫、SSE 契约、员工 CRUD。

这里不重复 tests/eval.py 已经做的事（归因准确率、检索一致性、意图路由、润色闸门）。
eval.py 测的是「算得对不对」，这份测的是「拦没拦住」——两者不能互相替代：
算法 97% 准确，但某个接口忘了判权限，项目一样不能上。

跑法：
    .venv/Scripts/python -m pytest -q
"""

from __future__ import annotations

import io
import json
import os
import sqlite3

import pytest

DEMO_CSV = (
    "订单编号,是否退货,评价内容,退货原因,商品名称,数据周期\n"
    "A001,是,尺码偏小一码，平时穿 M 这件穿不下,描述不符,皮衣,W1\n"
    "A002,否,挺好的,,\u76ae\u8863,W1\n"
    "A003,是,直播看着是焦糖色收到偏黑,描述不符,皮衣,W1\n"
)


# --------------------------------------------------------------------- 基础
def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True
    assert body["data"]["rows"] > 0


def test_security_headers(client):
    r = client.get("/login")
    h = r.headers
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["X-Frame-Options"] == "SAMEORIGIN"
    assert "default-src 'self'" in h["Content-Security-Policy"]
    # 内联脚本靠 nonce 放行，不是 'unsafe-inline'
    assert "nonce-" in h["Content-Security-Policy"]
    assert h["X-Request-Id"]


def test_requires_login(client):
    for path in ("/api/state", "/api/staff", "/api/finance"):
        r = client.get(path)
        assert r.status_code == 401, path
        assert r.get_json()["ok"] is False


def test_meta_self_describes(client):
    data = client.get("/api/meta").get_json()["data"]
    assert data["count"] >= 20
    assert any(e["path"] == "/api/chat" and e["stream"] for e in data["endpoints"])


# --------------------------------------------------------------------- 鉴权
def test_login_ok_and_me(login, client):
    r = login()
    assert r.status_code == 200
    assert r.get_json()["data"]["role"] == "owner"
    me = client.get("/api/me").get_json()["data"]
    assert me["role_name"] == "店主"
    assert "staff" in me["caps"]


def test_login_wrong_password(login):
    r = login(password="bad")
    assert r.status_code == 400
    # 账号不存在与密码错误必须是同一句话，否则就成了账号探测器
    r2 = login(username="nobody")
    assert r.get_json()["error"] == r2.get_json()["error"]


def test_login_role_mismatch(login):
    r = login(role="service")  # laoban 是 owner
    assert r.status_code == 400
    assert "身份" in r.get_json()["error"]


def test_login_throttle(login):
    for _ in range(security_limit()):
        assert login(password="bad").status_code == 400
    r = login(password="bad")
    assert r.status_code == 429
    assert "Retry-After" in r.headers


def security_limit() -> int:
    from core.security import LoginThrottle
    return LoginThrottle.LIMIT


def test_logout(owner):
    assert owner.post("/api/logout").status_code == 200
    assert owner.get("/api/me").status_code == 401


# --------------------------------------------------------------------- 权限
@pytest.mark.parametrize("path,method", [
    ("/api/staff", "get"),
    ("/api/staff/laoban/reset", "post"),
])
def test_ops_cannot_touch_staff(ops, path, method):
    """员工管理只挂给店主。前端不显示页签不算数，接口必须自己拦。"""
    r = getattr(ops, method)(path, json={})
    assert r.status_code == 403


def test_kefu_cannot_see_finance(kefu):
    r = kefu.get("/api/finance")
    assert r.status_code == 403


def test_ops_can_see_finance(ops):
    r = ops.get("/api/finance")
    assert r.status_code == 200
    assert r.get_json()["data"]["editable"] is False  # 运营看得到、改不了


def test_owner_can_edit_finance(owner):
    r = owner.get("/api/finance")
    assert r.get_json()["data"]["editable"] is True


# --------------------------------------------------------------------- 来源校验
def test_cross_origin_write_blocked(client, login):
    login()
    r = client.post("/api/finance", json={"delta_pt": 5},
                    headers={"Origin": "https://evil.example.com"})
    assert r.status_code == 403
    assert r.get_json()["ok"] is False


def test_same_origin_write_allowed(client, login):
    login()
    r = client.post("/api/finance", json={"delta_pt": 5},
                    headers={"Origin": "http://localhost"})
    assert r.status_code == 200


# --------------------------------------------------------------------- 对话
def test_chat_returns_blocks(client, login):
    login()
    r = client.post("/api/chat", json={"q": "为什么皮衣退货高？", "stream": False})
    assert r.status_code == 200
    data = r.get_json()["data"]
    assert data["intent"] == "why"
    assert len(data["blocks"]) > 0
    assert data["receipt"]


def test_chat_offtopic_calls_nothing(client, login):
    login()
    r = client.post("/api/chat", json={"q": "今天天气怎么样", "stream": False})
    data = r.get_json()["data"]
    assert data["intent"] == "offtopic"
    assert data["receipt"].get("tools") in ([], None, "")


def test_chat_empty_question(client, login):
    login()
    assert client.post("/api/chat", json={"q": "  "}).status_code == 400


def test_chat_sse_contract(client, login):
    login()
    r = client.post("/api/chat", json={"q": "能省多少钱？", "stream": True})
    assert r.status_code == 200
    assert r.mimetype == "text/event-stream"
    raw = r.get_data(as_text=True)
    types = [json.loads(ln[6:])["type"] for ln in raw.splitlines()
             if ln.startswith("data: {")]
    # start 必须第一个到，否则前端要等到算完才建连
    assert types[0] == "start"
    assert "meta" in types and "block" in types and types[-1] == "done"
    assert raw.rstrip().endswith("data: [DONE]")

    done = [json.loads(ln[6:]) for ln in raw.splitlines()
            if ln.startswith("data: {") and '"done"' in ln][-1]
    assert isinstance(done["elapsed_ms"], int) and done["elapsed_ms"] >= 0


def test_stream_done_is_not_blocked_by_polish(client, login, monkeypatch):
    """`done` 必须紧跟末块，不能被润色的模型往返拖住。

    以前 done 是在 polish 线程 join 之后才发的：正文 30 ms 就推完了，输入框却锁到
    1.1-1.7 s，用户以为还在算。这条用例用一个「故意慢 0.4 s」的假润色把这个顺序钉住。
    """
    import time

    from app import llm_client

    monkeypatch.setattr(llm_client, "enabled", lambda: True)
    monkeypatch.setattr(llm_client, "model_name", lambda: "test-model")

    def slow_polish(facts, timeout=8.0):
        time.sleep(0.4)
        return {"text": "假润色", "accepted": True, "reason": "测试",
                "ms": 400, "model": "test-model"}

    monkeypatch.setattr(llm_client, "polish", slow_polish)
    login()

    r = client.post("/api/chat", json={"q": "为什么皮衣退货高？", "stream": True})
    raw = r.get_data(as_text=True)
    seq = [json.loads(ln[6:])["type"] for ln in raw.splitlines() if ln.startswith("data: {")]

    assert "polish" in seq, "假润色应该被调用到，否则这条用例什么都没测"
    assert seq.index("done") < seq.index("polish"), \
        f"done 落在 polish 之后，整轮又被润色拖住了：{seq}"
    assert raw.rstrip().endswith("data: [DONE]")


def test_sse_survives_a_crash_inside_the_agent(client, login, monkeypatch):
    """算到一半抛异常，也必须把流收完整：先给一条 error，再 done，最后 [DONE]。

    流已经开了头（HTTP 200 早就发出去了），这里再抛出去，前端看到的是连接被掐断，
    既没有错误提示也没有「结束」，输入框永远停在「正在算」。
    对接方拿到的会是半截 SSE，比明确报错更难处理。
    """
    import app as app_mod

    login()

    def boom(*a, **kw):
        raise RuntimeError("模拟内部崩溃")

    monkeypatch.setattr(app_mod.STATE.agent, "ask", boom)
    r = client.post("/api/chat", json={"q": "整体情况", "stream": True})
    assert r.status_code == 200
    raw = r.get_data(as_text=True)
    seq = [json.loads(ln[6:])["type"] for ln in raw.splitlines() if ln.startswith("data: {")]
    assert seq[0] == "start"
    assert "error" in seq and "done" in seq, seq
    assert seq.index("error") < seq.index("done"), seq
    assert raw.rstrip().endswith("data: [DONE]")
    # 异常原文只进日志，不进响应
    assert "模拟内部崩溃" not in raw


# --------------------------------------------------------------------- 上传
def _upload(client, filename: str, content: bytes, mode: str = ""):
    form = {"file": (io.BytesIO(content), filename)}
    if mode:
        form["mode"] = mode
    return client.post("/api/dataset/upload", data=form,
                       content_type="multipart/form-data")


@pytest.fixture
def _demo_dataset_restored():
    """数据集是全进程共享的：上传成功会换掉它，用例结束必须退回演示集，
    否则后面测出图、详情的用例读到的就是这份三行测试表。

    注意要先清库：上传会把表写进 store，而 STATE.load() 是「库里有就优先读库」。
    只调 load() 不清库，恢复到的还是刚才那份三行 CSV——这个坑之前被
    「原因名写死成服装」掩盖着，接入行业档案后立刻现形。
    """
    yield
    import app as app_mod
    from core import store as store_mod

    store_mod.get_store().clear()
    app_mod.STATE.load()


def test_upload_rejects_bad_extension(owner):
    r = _upload(owner, "evil.exe", b"MZ\x90\x00")
    assert r.status_code == 400
    assert "只接受" in r.get_json()["error"]


def test_upload_rejects_fake_xlsx(owner):
    r = _upload(owner, "假表格.xlsx", "这其实是一段文本，不是 zip".encode("utf-8"))
    assert r.status_code == 400
    assert "xlsx" in r.get_json()["error"]


def test_upload_rejects_empty(owner):
    assert _upload(owner, "empty.csv", b"   \n").status_code == 400


def test_upload_parses_tab_separated(owner, _demo_dataset_restored):
    """`.tsv` 在允许的扩展名里，就必须真能读。

    以前分隔符按「逗号优先」试，tab 表被逗号切成一列之后**当即返回**，
    于是错误信息长这样：`缺少必需列：is_return（文件里可用的列：订单编号\\t下单时间\\t…）`——
    列名之间全是制表符，一眼能看出切错了，但已经没机会再试下一个分隔符。
    """
    raw = DEMO_CSV.replace(",", "\t").encode("utf-8")
    r = _upload(owner, "shop.tsv", raw)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["report"]["rows"] == 3


def test_upload_parses_gbk(owner, _demo_dataset_restored):
    """商家用 Excel 另存一下，UTF-8 就变成 GBK 了。这是最常见的一种「表打不开」。"""
    r = _upload(owner, "gbk.csv", DEMO_CSV.encode("gb18030"))
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["report"]["rows"] == 3


def test_upload_header_only_is_rejected_without_touching_data(owner, _demo_dataset_restored):
    """只有表头的空表不许以 replace 成功落库。

    以前它会回「替换了 0 条」并把库里原来的数据清空——看板变成一屏零。
    覆盖前有备份能救，但没人会觉得这是正常结局：商家只是想导一份筛选后的数据，
    筛空了，结果整份历史被顶掉。
    """
    before = owner.get("/api/state").get_json()["data"]["report"]["rows"]
    r = _upload(owner, "empty_data.csv", DEMO_CSV.splitlines()[0].encode("utf-8") + b"\n")
    assert r.status_code == 400
    assert "没有数据行" in r.get_json()["error"]
    after = owner.get("/api/state").get_json()["data"]["report"]["rows"]
    assert after == before, "被拒的上传不该动到现有数据"


def test_upload_skips_all_blank_rows(owner, _demo_dataset_restored):
    """整行全空的记录要丢掉：它会被当成一条正常单，把退货率的分母撑大。"""
    head = DEMO_CSV.splitlines()[0]
    raw = (head + "\nA001,是,尺码偏小一码,描述不符,皮衣,W1\n,,,,,\n").encode("utf-8")
    r = _upload(owner, "blank.csv", raw)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["data"]["report"]["rows"] == 1


def test_upload_accepts_csv(owner, _demo_dataset_restored):
    r = _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8"))
    assert r.status_code == 200, r.get_json()
    data = r.get_json()["data"]
    assert data["report"]["rows"] == 3
    assert data["report"]["returns"] == 2
    # 上传后主动开口，不等提问
    assert data["brief"]


def test_upload_backs_up_before_replace(owner, _demo_dataset_restored):
    """整份替换前必须把旧数据备份走，并在响应里说清「替换了几条、旧的在哪」。

    守的是一次真实事故：一个只有表头的 1 行 CSV 顶掉整份 7,380 行演示集，
    中间没有任何一步能停下来说「等等，那份还没导出」。只回「已装载 3 条」
    等于让商家自己猜旧数据去哪了——所以这句话现在由服务端给，不靠前端拼。
    """
    assert _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8")).status_code == 200
    data = _upload(owner, "shop2.csv", DEMO_CSV.encode("utf-8")).get_json()["data"]
    rep = data["report"]

    # 换掉的是 3 条，不是 6 条：只数被覆盖的那份
    assert rep["replaced_rows"] == 3
    assert rep["message"].startswith("替换了 3 条"), rep["message"]
    assert "备份" in rep["message"]

    bak = rep["backup"]
    assert bak["ok"], bak
    assert os.path.exists(bak["path"]), "响应说备份了，文件却不在"
    assert bak["rows"] == 3, "备份的应该是旧数据（3 条），不是新数据"
    assert bak["bytes"] > 0

    # 备份必须真能打开。只看「文件存在」不够——空壳文件也存在。
    conn = sqlite3.connect(bak["path"])
    try:
        assert conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 3
    finally:
        conn.close()


def test_append_does_not_back_up(owner, _demo_dataset_restored):
    """追加不覆盖旧数据，不需要备份——否则每导一次就多一份几十 MB 的快照。"""
    assert _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8")).status_code == 200
    rep = _upload(owner, "more.csv", DEMO_CSV.encode("utf-8"),
                  mode="append").get_json()["data"]["report"]
    assert rep["mode"] == "append"
    assert "backup" not in rep
    assert rep["added"] == 0 and rep["skipped"] == 3   # 同一批重传，按订单号全跳过


def test_reset_backs_up_uploaded_data(owner, _demo_dataset_restored):
    """「退回演示集」清的是商家上传的那份数据，和覆盖导入同样不可逆，同样先备份。"""
    assert _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8")).status_code == 200
    rep = owner.post("/api/dataset/reset").get_json()["data"]["report"]
    assert rep["cleared_rows"] == 3
    assert rep["message"].startswith("已退回演示集"), rep["message"]
    # 备份文件名带 reset：事后能分辨这次是「覆盖」还是「退回演示集」触发的
    assert "reset" in os.path.basename(rep["backup"]["path"])


def test_fingerprint_is_stable(owner, _demo_dataset_restored):
    """可复现不该只是一句话：同一份导出导入两次，数据指纹必须一模一样。
    连行序不同的同内容导出，指纹也应当相同——否则「重跑一遍对一下」
    这件事根本做不了，4-2 的「分析过程可复现」就没有凭据。"""
    a = _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8")).get_json()["data"]
    fa = a["report"]["fingerprint"]
    assert fa and len(fa) == 12

    b = _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8")).get_json()["data"]
    assert b["report"]["fingerprint"] == fa

    # 同样的内容，把数据行倒过来再导一次
    lines = DEMO_CSV.rstrip("\n").splitlines()
    flipped = "\n".join([lines[0]] + list(reversed(lines[1:]))) + "\n"
    c = _upload(owner, "shop_flipped.csv", flipped.encode("utf-8")).get_json()["data"]
    assert c["report"]["fingerprint"] == fa


def test_state_exposes_fingerprint(owner, _demo_dataset_restored):
    """/api/state 要把指纹带出来，前端「可复现核验」卡片才有东西显示。"""
    r = owner.get("/api/state")
    assert r.status_code == 200
    fp = r.get_json()["data"]["report"]["fingerprint"]
    assert fp and len(fp) == 12


def test_upload_missing_required_column(owner):
    r = _upload(owner, "bad.csv", "订单编号,金额\nA1,10\n".encode("utf-8"))
    assert r.status_code == 400
    assert "必需列" in r.get_json()["error"]


def test_upload_too_large(owner):
    import app as app_mod
    old = app_mod.app.config["MAX_CONTENT_LENGTH"]
    app_mod.app.config["MAX_CONTENT_LENGTH"] = 512
    try:
        r = _upload(owner, "big.csv", b"a" * 5000)
        assert r.status_code == 413
        assert r.get_json()["ok"] is False
    finally:
        app_mod.app.config["MAX_CONTENT_LENGTH"] = old


def test_upload_append_is_incremental(owner, _demo_dataset_restored):
    """追加模式：同一份再传一次新增 0 条，多一条新订单只多 1 条。
    这条路径是「每周导一次」的核心，不能只在脚本里验过。"""
    first = _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8"), mode="replace")
    assert first.get_json()["data"]["report"]["rows"] == 3

    again = _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8"), mode="append")
    rep = again.get_json()["data"]["report"]
    assert rep["mode"] == "append"
    assert rep["added"] == 0            # 重复订单不入库
    assert rep["skipped"] == 3
    assert rep["rows"] == 3

    extra = DEMO_CSV.rstrip("\n") + "\nA004,是,毛领掉毛严重,质量问题,皮衣,W1\n"
    more = _upload(owner, "shop_next_week.csv", extra.encode("utf-8"), mode="append")
    rep = more.get_json()["data"]["report"]
    assert rep["added"] == 1
    assert rep["rows"] == 4             # 三条旧的 + 一条新的


def test_upload_rejects_unknown_mode(owner):
    """mode 写错要当场报错，而不是悄悄当成 replace 把数据覆盖掉。"""
    r = _upload(owner, "shop.csv", DEMO_CSV.encode("utf-8"), mode="merge")
    assert r.status_code == 400
    assert "mode" in r.get_json()["error"]


# --------------------------------------------------------------------- 错误兜底
def test_unknown_api_returns_json(client):
    """接口约定「返回体统一为 {ok,error}」。路径不存在时如果吐 HTML，
    前端 res.json() 会在那一行炸掉，用户看到的是白屏而不是错误提示。"""
    r = client.get("/api/definitely-not-here")
    assert r.status_code == 404
    assert r.mimetype == "application/json"
    assert r.get_json() == {"ok": False, "error": "接口不存在"}


def test_wrong_method_returns_json(client):
    r = client.delete("/healthz")
    assert r.status_code == 405
    assert r.get_json()["error"] == "该方法不被支持"


# --------------------------------------------------------------------- 出图与详情
def test_chart_png(client, login):
    login()
    r = client.get("/api/chart/attribution.png")
    assert r.status_code == 200
    assert r.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_detail_returns_evidence(client, login):
    login()
    state = client.get("/api/state").get_json()["data"]
    top = state["attribution"][0]
    r = client.post("/api/detail", json={"kind": "reason", "code": top["code"],
                                         "period": state["current"]})
    assert r.status_code == 200
    data = r.get_json()["data"]
    assert data["title"]
    assert data["blocks"], "详情页不该是空的"
    # 详情与表格同源：单数必须与归因表里那一行一致
    assert str(top["count"]) in json.dumps(data, ensure_ascii=False)


# --------------------------------------------------------------------- 员工
def test_staff_crud(owner):
    r = owner.post("/api/staff", json={"name": "测试员工", "role": "ops"})
    assert r.status_code == 200
    rec = r.get_json()["data"]
    assert rec["password"] and len(rec["password"]) == 8

    names = [s["username"] for s in owner.get("/api/staff").get_json()["data"]["staff"]]
    assert rec["username"] in names
    # 名册不出哈希，也不出密码
    assert "password" not in json.dumps(owner.get("/api/staff").get_json(), ensure_ascii=False)
    assert "pw_hash" not in json.dumps(owner.get("/api/staff").get_json(), ensure_ascii=False)

    assert owner.post(f"/api/staff/{rec['username']}/reset").status_code == 200
    assert owner.delete(f"/api/staff/{rec['username']}").status_code == 200


def test_staff_username_rules(owner):
    assert owner.post("/api/staff", json={"name": "x", "role": "ops",
                                          "username": "张三"}).status_code == 400
    assert owner.post("/api/staff", json={"name": "x", "role": "ops",
                                          "username": "1abc"}).status_code == 400


def test_cannot_delete_self(owner):
    r = owner.delete("/api/staff/laoban")
    assert r.status_code == 400
    assert "当前登录" in r.get_json()["error"]


# --------------------------------------------------------------------- 整改清单
def test_export_plan_csv(owner):
    r = owner.get("/api/export/plan")
    assert r.status_code == 200
    assert r.mimetype.startswith("text/csv")
    # 带 BOM：Excel 双击打开才不是乱码。这条是给真实商家用的，不是给测试看的。
    assert r.data[:3] == b"\xef\xbb\xbf"

    text = r.data.decode("utf-8-sig")
    head = text.splitlines()[0]
    assert "优先级" in head and "可直接念的话术" in head and "责任人" in head
    assert "尺码" in text
    # 态度要诚实：没做过对照实验的原因，不许写一个看起来精确的百分比
    assert "未做对照实验" in text
    assert "filename" in r.headers["Content-Disposition"]


def test_export_denied_for_service(kefu):
    """客服主管的 caps 里没有 export。前端不给按钮只是省事，这里必须 403。"""
    assert kefu.get("/api/export/plan").status_code == 403


def test_export_requires_login(client):
    assert client.get("/api/export/plan").status_code == 401


# --------------------------------------------------------------------- 图像通道
def test_image_channel_detects_hue_shift(owner):
    from PIL import Image

    def png(rgb):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), rgb).save(buf, "PNG")
        buf.seek(0)
        return buf

    r = owner.post("/api/analyze-image", data={
        "buyer": (png((150, 40, 40)), "buyer.png"),      # 偏红
        "listing": (png((40, 40, 150)), "listing.png"),  # 偏蓝
    }, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["features"]["hue_shift"] > 8          # 超过 8 度阈值
    assert d["evidence_score"]["COLOR"] > 0
    assert "色差" in d["verdict"]


def test_image_channel_same_image_no_penalty(owner):
    from PIL import Image

    def png(rgb):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), rgb).save(buf, "PNG")
        buf.seek(0)
        return buf

    r = owner.post("/api/analyze-image", data={
        "buyer": (png((90, 120, 90)), "a.png"),
        "listing": (png((90, 120, 90)), "b.png"),
    }, content_type="multipart/form-data")
    d = r.get_json()["data"]
    assert d["features"]["hue_shift"] < 1
    assert d["verdict"] == "未检出色差"


def test_image_channel_requires_file(owner):
    r = owner.post("/api/analyze-image", data={}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_cannot_delete_last_owner(client, login):
    # 注意：这条会删掉演示账号 laoban，故意放在文件最后。
    # 用的是 tmp 目录里的独立 db，不会碰到 data/staff.db 里那三个演示账号。
    login("laoban")
    r = client.post("/api/staff", json={"name": "二店主", "role": "owner",
                                        "username": "laoban2"})
    assert r.status_code == 200
    pwd = r.get_json()["data"]["password"]      # 明文只在这一次的返回里
    assert pwd != "123456"

    client.post("/api/logout")
    assert login("laoban2", pwd).status_code == 200
    assert client.delete("/api/staff/laoban").status_code == 200
    # 现在只剩 laoban2 自己：删自己会被「不能删当前账号」先挡住
    assert client.delete("/api/staff/laoban2").status_code == 400
    client.post("/api/logout")
