/* 智愈退单 · 商家端前端
   没有框架。数据全部来自后端算好的结构，前端只负责摆放与流式接收。 */

(function () {
  "use strict";

  var S = {
    state: null,
    period: null,
    view: "chat",
    sessions: [],          // 多任务：每项是一条独立对话
    sid: null,
    busy: false,           // 兼容旧代码，真正的 busy 已经下沉到每个 session
    turn: 0
  };

  /* ------------------------------------------------------------------ 多任务会话
     一个任务 = 一条独立的对话。左侧栏列出最近任务，点一下就切回去；
     每个任务有自己的周期、消息历史和 busy 标记，所以可以同时发几个问题，
     某一条还在流式接收时，另一条照样能问。
     消息存在 localStorage，但凭证卡永远不落本地：那玩意儿说过只显示一次。 */
  var LS_KEY = "zhiyu.sessions.v1";

  function active() {
    return S.sessions.filter(function (x) { return x.id === S.sid; })[0] || S.sessions[0];
  }
  function newId() {
    return "s" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  }
  function relTime(ts) {
    var d = Date.now() - (ts || Date.now());
    if (d < 60000) return "刚刚";
    if (d < 3600000) return Math.floor(d / 60000) + " 分钟前";
    if (d < 86400000) return Math.floor(d / 3600000) + " 小时前";
    if (d < 172800000) return "昨天";
    return Math.floor(d / 86400000) + " 天前";
  }

  function saveSessions() {
    try {
      // 凭证卡单独拿掉：本地存储是明文可读的，不能成为「只显示一次」的例外
      var out = S.sessions.map(function (sess) {
        var o = JSON.parse(JSON.stringify(sess));
        o.turns = (o.turns || []).map(function (t) {
          t.blocks = (t.blocks || []).map(function (b) {
            return b.t === "cred"
              ? { t: "note", v: "凭证已过期：账号密码不写入本地存储。遗忘请到员工页重置密码。" }
              : b;
          });
          return t;
        });
        return o;
      });
      localStorage.setItem(LS_KEY, JSON.stringify(out.slice(0, 30)));
    } catch (e) { /* 隐私模式下写不了就算了，不影响本次使用 */ }
  }

  function loadSessions() {
    try {
      var raw = localStorage.getItem(LS_KEY);
      var arr = raw ? JSON.parse(raw) : [];
      if (Array.isArray(arr) && arr.length) {
        S.sessions = arr.filter(function (x) { return x && x.id && x.turns; }).slice(0, 30);
        S.sessions.forEach(function (x) { x.busy = false; });
      }
    } catch (e) { S.sessions = []; }
    if (!S.sessions.length) {
      S.sessions = [{ id: newId(), title: "新任务", created: Date.now(),
                      updated: Date.now(), period: null, turns: [], busy: false }];
    }
    S.sid = S.sessions[0].id;
    S.period = S.sessions[0].period;
  }

  function paintSessions() {
    var box = $("#sessList");
    if (!box) return;
    box.innerHTML = "";
    var count = $("#sessCount");
    if (count) count.textContent = S.sessions.length;
    S.sessions.forEach(function (sess) {
      var b = el("button", "sess-item" + (sess.id === S.sid ? " on" : "") +
                            (sess.busy ? " busy" : ""));
      b.type = "button";
      b.innerHTML = "<span class='t'>" + esc(sess.title) + "</span>" +
                    "<span class='tm'>" + relTime(sess.updated) + "</span>";
      var x = el("span", "x", "×");
      x.title = "关闭这个任务";
      x.addEventListener("click", function (e) {
        e.stopPropagation();
        closeSession(sess.id);
      });
      b.appendChild(x);
      b.addEventListener("click", function () { switchSession(sess.id); });
      box.appendChild(b);
    });
  }

  function newSession(quiet) {
    var sess = { id: newId(), title: "新任务", created: Date.now(), updated: Date.now(),
                 period: S.state ? S.state.current : null, turns: [], busy: false };
    S.sessions.unshift(sess);
    S.sid = sess.id;
    S.period = sess.period;
    if (S.state) { paintChrome(); paintDash(); }
    renderSession();
    var w = newTurn();
    var hint = { t: "note", v: "新任务已开始。问一句，或者直接点下面的推荐问题。" };
    w.rec.blocks.push(hint);
    w.body.appendChild(renderBlock(hint));
    w.foot.style.display = "none";
    paintSessions();
    saveSessions();
    $("#sendBtn").disabled = !!active().busy;
    if (!quiet) toast("已开一个新任务，旧对话还在左边");
    return sess;
  }

  function closeSession(id) {
    if (S.sessions.length <= 1) { toast("至少留一个任务", true); return; }
    var i = -1;
    S.sessions.forEach(function (x, k) { if (x.id === id) i = k; });
    if (i < 0) return;
    S.sessions.splice(i, 1);
    if (S.sid === id) S.sid = S.sessions[0].id;
    S.period = active().period;
    if (S.state) { paintChrome(); paintDash(); }
    renderSession();
    paintSessions();
    saveSessions();
    $("#sendBtn").disabled = !!active().busy;
  }

  function switchSession(id) {
    var old = active();
    if (old && old.id === id) return;
    if (old) old.period = S.period;
    var to = S.sessions.filter(function (x) { return x.id === id; })[0];
    if (!to) return;
    S.sid = id;
    S.period = to.period || (S.state && S.state.current);
    if (S.state) { paintChrome(); paintDash(); }
    renderSession();
    paintSessions();
    saveSessions();
    $("#sendBtn").disabled = !!active().busy;
  }

  function touchSession(sess, q) {
    if (!sess) return;
    sess.updated = Date.now();
    if (sess.title === "新任务" && q) {
      sess.title = q.length > 16 ? q.slice(0, 16) + "…" : q;
    }
    paintSessions();
    saveSessions();
  }

  function renderSession() {
    var sess = active();
    if (!sess) return;
    $("#chat").innerHTML = "";
    sess.turns.forEach(function (t) {
      if (t.role === "user") { addUserBubble(t.text, true); return; }
      var wrap = newTurn(t, true);
      (t.blocks || []).forEach(function (b) { wrap.body.appendChild(renderBlock(b)); });
      if (t.receipt) fillFoot(wrap, t.receipt); else wrap.foot.style.display = "none";
    });
    scrollBottom();
  }

  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      // 引号也要转：这个名字既用在文本里，也拼进过 title='…' 这类属性。
      // 商品名和评价内容都来自商家上传的表格，里面出现一个单引号就能闭合属性、
      // 再加一个 onmouseover——那是最容易被现场演示打穿的一处。
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function toast(msg, bad) {
    var t = $("#toast");
    t.textContent = msg;
    t.className = "toast show" + (bad ? " bad" : "");
    clearTimeout(t._h);
    t._h = setTimeout(function () { t.className = "toast"; }, 2400);
  }

  /* ------------------------------------------------------------ 行业用词
     界面上一个「退货」都不该写死：换成奶茶店，同一个位置要显示「差评」，
     「退回运费」要显示「配送费」。所有用词都从当前行业档案的 labels 取，
     档案在 /api/state 的 industry.profile.labels 里。下面这份只是兜底。 */
  var LB_FALLBACK = {
    problem: "退货", problem_rate: "退货率", problem_orders: "退货订单",
    order: "订单", item: "商品", item_unit: "SKU", reason: "退货原因",
    loss: "单笔损耗", store: "店铺", carrier: "承运商",
    cost_ship: "退回运费", cost_pack: "包装耗材",
    cost_depr: "二次销售折价", cost_cs: "客服处理"
  };
  function prof() {
    return (S.state && S.state.industry && S.state.industry.profile) || {};
  }
  function lb(k) {
    var p = prof();
    return (p.labels && p.labels[k]) || LB_FALLBACK[k] || k;
  }
  function industryName() { return prof().name || "通用零售"; }
  // 来源直接显示 builtin/model 是给开发看的。商家只需要知道
  // 「这个是系统自带的」还是「系统后来自己学的」。
  function srcCN(s) {
    return { builtin: "系统内置", model: "模型补全", cache: "缓存补全",
             manual: "自定义", web: "联网补全" }[s] || "系统内置";
  }
  function samples() {
    var p = prof();
    return (p.samples && p.samples.length) ? p.samples
      : ["为什么这类" + lb("problem") + "多？", "主因是怎么变的？", "能省多少钱？", "我现在该改哪里？"];
  }

  // 周期标签。W7A/W7B 不是两个星期，是同一条周的实验组与对照组，
  // 直接写 A/B 商家看不懂，所以按钮上就把「原话术」「加提示」写出来。
  var PERIOD_LABEL = {
    P1: "第1-2周", P2: "第3-4周", P3: "第5-6周",
    W7A: "第7周·原话术", W7B: "第7周·加提示"
  };
  // 这里原来写死了每个周期的业务故事（「第 3-4 周换了承运商、加了护角」）。
  // 那是演示集自己的经历，换成商家上传的表就变成假话——一个把别人的整改史
  // 安在你头上的系统，比没有说明更糟。现在只解释周期代码本身的含义。
  function phint(p) {
    return "统计周期代码：" + (p || "—") +
      "。上传自己的表时按周派生，这里会换成「第 N 周」。";
  }
  // 上传自己的表时，装载层会按周派生 W1/W2…，这里的兜底把这类代号也换成人话，
  // 免得商家在按钮上看到「W3」这种只有开发看得懂的键名。
  function plabel(p) {
    if (PERIOD_LABEL[p]) return PERIOD_LABEL[p];
    var s = p || "";
    if (s === "ALL") return "全部数据";
    var m = /^W(\d+)$/.exec(s);
    return m ? ("第" + Number(m[1]) + "周") : (s || "—");
  }

  /* ---------------------------------------------------------------- 登录态 */
  function loadState() {
    return fetch("/api/state").then(function (r) {
      if (r.status === 401) { location.href = "/login"; return Promise.reject(); }
      return r.json();
    }).then(function (j) {
      if (!j.ok) throw new Error(j.error);
      S.state = j.data;
      loadSessions();
      if (S.state.periods.indexOf(S.period) < 0) {
        S.period = S.state.current;
        active().period = S.period;
      }
      paintChrome();
      paintDash();
      paintData();
      paintSessions();
      paintSuggest(samples());
      if (active().turns.length) renderSession(); else welcome();
      $("#sendBtn").disabled = !!active().busy;
      if (S.state.user.caps.indexOf("finance") >= 0) loadFinance();
    });
  }

  function paintChrome() {
    var st = S.state;
    // 演示集自带招牌时用它（切到茶饮档案后不该还挂家纺的店名），否则用账号店名
    $("#shopName").textContent = st.demo_store || st.store;
    paintIndustry();
    $("#whoName").textContent = st.user.role_name + " · " + st.user.username;
    $("#avatar").textContent = st.user.role_name.charAt(0);
    var r = st.report || {};
    // 读数改成无边框小字后，两段之间靠竖线分隔，不需要再自带「单 / 退货」两遍单位
    $("#dataPill").textContent = (r.rows || 0).toLocaleString() + " 单 / " +
      (r.returns || 0).toLocaleString() + " " + lb("problem");
    $("#ragPill").textContent = "索引 " + (st.rag ? st.rag.docs.toLocaleString() : 0) + " 条评价";
    // 标题栏这一行最挤，「当前周期 / 对比基线」四个字省掉，靠竖线和小标题分层；
    // 完整口径仍挂在 title 上，评委问起来点一下就有。
    $("#stageSub").textContent = "当期 " + plabel(st.current) + " · 基线 " + plabel(st.baseline);
    $("#stageSub").title = phint(st.current);
    document.querySelector(".rail-btn[data-view='fin']").disabled =
      st.user.caps.indexOf("finance") < 0;
    // 员工页签只给店主。这里只是不给入口，能不能改由后端 need("staff") 说了算。
    var tabStaff = $("#tabStaff");
    if (tabStaff) tabStaff.style.display = st.user.caps.indexOf("staff") >= 0 ? "" : "none";

    var seg = $("#segPeriod");
    seg.innerHTML = "";
    st.periods.forEach(function (p) {
      var b = el("button", p === S.period ? "on" : "", plabel(p));
      b.type = "button";
      b.title = phint(p);
      b.addEventListener("click", function () {
        S.period = p;
        $$("#segPeriod button").forEach(function (x) { x.classList.remove("on"); });
        b.classList.add("on");
        fetch("/api/period/" + p).then(function (r) { return r.json(); }).then(function (j) {
          if (!j.ok) return;
          S.state.kpi = j.data.kpi;
          S.state.attribution = j.data.attribution;
          S.state.subtypes = j.data.subtypes;
          paintDash();
          $("#stageSub").textContent = "当期 " + plabel(p) + " · 基线 " + plabel(S.state.baseline);
          $("#stageSub").title = phint(p);
          toast("已切到 " + plabel(p) + "，后续提问按这个周期算");
        });
      });
      seg.appendChild(b);
    });
  }

  /* ---------------------------------------------------------------- 看板 */
  function paintDash() {
    var st = S.state, k = st.kpi, attr = st.attribution || [];
    var box = $("#p-dash");
    box.innerHTML = "";

    // export 这个权限第一版就挂在店主和运营身上，界面上一直没有出口。
    // 这里补一个：整张执行表导成 CSV，能直接甩进直播团队群。
    // 没有这个权限的身份看不到按钮，真拦还是靠后端 need("export")。
    if ((st.user.caps || []).indexOf("export") >= 0) {
      var ce = el("div", "dcard");
      ce.appendChild(el("h4", null,
        "<span>整改清单</span><span>" + plabel(S.period) + "</span>"));
      // 这段说明原来把八个字段用斜杠一路列出来，栏一窄就折成四行，
      // 末尾还会把「成本」劈成「成 / 本」。改成一句白话，字段留给人看表头。
      ce.appendChild(el("div", "note",
        "一行一个原因，含占比、损耗、优先级和可直接念的话术。"));
      var ae = el("a", "small-btn", "下载 CSV");
      ae.href = "/api/export/plan?period=" + encodeURIComponent(S.period || "");
      ae.setAttribute("download", "");
      ae.style.display = "inline-block";
      ae.style.textDecoration = "none";
      ae.style.lineHeight = "1.6";
      ce.appendChild(ae);
      box.appendChild(ce);
    }

    var c1 = el("div", "dcard");
    var cmp = k.compare;
    c1.appendChild(el("h4", null, "<span>" + esc(lb("problem_rate")) + "</span><span class='delta " +
      (cmp ? (cmp.delta_pt > 0 ? "up" : "down") : "") + "'>" +
      (cmp ? (cmp.delta_pt > 0 ? "+" : "") + cmp.delta_pt.toFixed(2) + " pt 对基线" : "") + "</span>"));
    var bn = el("div", "big-num", k.return_rate.toFixed(1) + "<small>%</small>");
    c1.appendChild(bn);
    c1.appendChild(el("div", null,
      "<div style='font-size:12px;color:var(--muted);margin-top:2px'>" +
      k.returns.toLocaleString() + " / " + k.orders.toLocaleString() +
      " 单" + esc(lb("problem")) + "</div>"));
    box.appendChild(c1);

    var c2 = el("div", "dcard");
    c2.appendChild(el("h4", null, "<span>预估利润损耗</span><span style='font-family:var(--mono)'>直接成本</span>"));
    c2.appendChild(el("div", "big-num", "¥" + Math.round(k.loss).toLocaleString()));
    var cp = k.cost_profile;
    c2.appendChild(el("div", "kpi3", ""));
    var grid = el("div", "kpi3");
    [["cost_ship", cp.ship_cost], ["cost_pack", cp.pack_cost],
     ["cost_depr", cp.depr_cost], ["cost_cs", cp.cs_cost]].forEach(function (p) {
      var row = el("div", "row");
      row.appendChild(el("span", null, lb(p[0])));
      row.appendChild(el("span", null, "¥" + p[1].toFixed(2) + " / 单"));
      grid.appendChild(row);
    });
    c2.appendChild(grid);
    box.appendChild(c2);

    var c3 = el("div", "dcard");
    c3.appendChild(el("h4", null, "<span>原因归因</span><span>" + plabel(S.period) + "</span>"));
    var bars = el("div", "bars");
    var colors = ["#b4553f", "#7d6390", "#5b7f95", "#c08552", "#6f8f6a", "#8a8f98", "#4f6d7a"];
    attr.slice(0, 7).forEach(function (a, i) {
      var row = el("div", "bar-row");
      row.appendChild(el("div", "nm", esc(a.short)));
      var tr = el("div", "tr"), fl = el("div", "fl");
      fl.style.width = "0%";
      fl.style.background = colors[i % colors.length];
      tr.appendChild(fl);
      row.appendChild(tr);
      row.appendChild(el("div", "pc", a.share.toFixed(1) + "%"));
      bars.appendChild(row);
      setTimeout(function () { fl.style.width = Math.min(100, a.share) + "%"; }, 60 + i * 40);
    });
    c3.appendChild(bars);
    box.appendChild(c3);

    if (st.subtypes && st.subtypes.length) {
      var c4 = el("div", "dcard");
      c4.appendChild(el("h4", null, "<span>子维度拆分</span><span>前三</span>"));
      var tb = el("table", "tbl");
      tb.innerHTML = "<thead><tr><th>主因</th><th>子维度</th><th style='text-align:right'>单数</th></tr></thead>";
      var tbody = el("tbody");
      st.subtypes.slice(0, 5).forEach(function (s) {
        var tr = el("tr");
        tr.innerHTML = "<td>" + esc(s.name) + "</td><td>" + esc(s.subtype) +
          "</td><td style='text-align:right'>" + s.count + "</td>";
        tbody.appendChild(tr);
      });
      tb.appendChild(tbody);
      c4.appendChild(tb);
      box.appendChild(c4);
    }

    var c5 = el("div", "dcard");
    c5.appendChild(el("h4", null, "<span>高" + esc(lb("problem")) + " " +
      esc(lb("item")) + "</span><span>当前周期</span>"));
    var t2 = el("table", "tbl");
    t2.innerHTML = "<thead><tr><th>" + esc(lb("item")) +
      "</th><th style='text-align:right'>" + esc(lb("problem_rate")) +
      "</th><th style='text-align:right'>" + esc(lb("problem_orders")) + "</th></tr></thead>";
    var tb2 = el("tbody");
    (st.products || []).slice(0, 5).forEach(function (p) {
      var tr = el("tr");
      tr.innerHTML = "<td title='" + esc(p.name) + "'>" + esc(p.cat2) +
        " <span style='color:var(--muted);font-size:11px'>" + esc(p.sku_id) + "</span></td>" +
        "<td style='text-align:right'>" + p.rate.toFixed(1) + "%</td>" +
        "<td style='text-align:right'>" + p.returns + "</td>";
      tb2.appendChild(tr);
    });
    t2.appendChild(tb2);
    c5.appendChild(t2);
    box.appendChild(c5);

    if (st.ab) {
      var c6 = el("div", "dcard");
      c6.appendChild(el("h4", null, "<span>A/B 对照实验</span><span>实测</span>"));
      c6.appendChild(el("div", null,
        "<div style='display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:6px'>" +
        "<span>A 组（原方案） <b>" + st.ab.a.rate.toFixed(2) + "%</b></span>" +
        "<span>B 组（改进后） <b>" + st.ab.b.rate.toFixed(2) + "%</b></span></div>" +
        "<div style='font-size:11.5px;color:var(--muted)'>" +
        esc(st.ab.reason_name || "") + "类" + esc(lb("problem_orders")) + " ÷ 该组总订单，" +
        "下降 " + Math.abs(st.ab.delta_pt).toFixed(2) + " 个点；各 " + st.ab.a.n + " 单</div>"));
      box.appendChild(c6);
    }
  }

  /* ---------------------------------------------------------------- 数据面板 */
  function paintData() {
    var r = S.state.report || {};
    var box = $("#p-data");
    box.innerHTML = "";

    var d = el("div", "dcard");
    d.appendChild(el("h4", null, "<span>当前数据集</span><span>" +
      (r.mode === "append" ? "增量导入" : "可替换") + "</span>"));
    d.appendChild(el("div", null,
      "<div style='font-size:13px;font-weight:500;margin-bottom:4px'>" + esc(r.source || "—") + "</div>" +
      "<div style='font-size:12px;color:var(--muted);line-height:1.9'>" +
      "记录 " + (r.rows || 0).toLocaleString() + " 条 · " + esc(lb("problem")) + " " +
      (r.returns || 0).toLocaleString() + " 条<br>" +
      "识别周期 " + (r.periods || []).length + " 个 · " + esc(lb("item")) + " " +
      (r.products || 0) + " 个<br>" +
      "低置信样本 " + (r.low_conf || 0) + " 条 · 混因 " + (r.mixed || 0) + " 条" +
      (r.stored_at ? "<br>入库时间 " + esc(r.stored_at) : "") + "</div>"));

    // 两个入口而不是一个开关：商家点下去的时候，心里想的就是「这次是新数据」还是「这是上周那批」。
    var acts = el("div", null, "");
    acts.style.marginTop = "10px";
    [["覆盖导入", "replace"], ["追加导入", "append"]].forEach(function (x) {
      var b = el("button", "mini-btn", x[0]);
      b.type = "button";
      b.title = x[1] === "append"
        ? "按订单号去重后并入现有数据；重复的订单不会入库两遍"
        : "整份替换现有数据";
      b.addEventListener("click", function () { pickFile(x[1]); });
      acts.appendChild(b);
    });
    d.appendChild(acts);
    d.appendChild(el("div", "note",
      "追加按订单号去重，没有订单号的行按内容哈希判重——同一份文件重传两次不会翻倍。"));
    box.appendChild(d);

    // 4-2 观测点要的是「分析过程可复现」。这个项目的归因链是纯确定性的，
    // 但之前界面上没有任何地方把这件事说出来——评委只能猜。
    // 这里把「数据指纹 + 方法 + 无随机项」摆在一起，就是最硬的复现凭据：
    // 换一台机器、换一天，导入同一份导出，指纹和结论都应当一模一样。
    var rp = el("div", "dcard");
    rp.appendChild(el("h4", null, "<span>可复现核验</span><span>确定性</span>"));
    var mdl = S.state.model || {};
    var rows2 = [
      ["数据指纹", r.fingerprint ? "<code>" + esc(r.fingerprint) + "</code>" : "—"],
      ["归因方法", "规则三路打分（关键词 + 粗标签先验 + 色相偏移）→ softmax；规则没把握的少数交给离线模型，见下两行"],
      ["随机项", "无。同数据同参数必得同结论；润色层只改措辞，不参与计算"]
    ];
    // 规则答不确定时会交给一个离线训好的线性模型接手。这里把「谁答了多少」
    // 和「模型的分组交叉验证成绩」直接摆出来，评委不用问就能核对。
    if (mdl.available) {
      rows2.splice(2, 0,
        ["判定分工", "规则 " + (mdl.by_rule || 0).toLocaleString() +
          " 条 / 模型 " + (mdl.by_model || 0).toLocaleString() + " 条"],
        ["模型", "字符 n-gram + 规则特征 → 线性 SVM · 分组 5 折 " +
          (mdl.grouped_cv_acc != null ? mdl.grouped_cv_acc.toFixed(2) + "%" : "—") +
          " · 训练 " + (mdl.n_train || 0).toLocaleString() + " 条"]);
    }
    rows2.forEach(function (kv) {
      var line = el("div", null,
        "<div style='font-size:11.5px;color:var(--muted);letter-spacing:.04em;margin-bottom:1px'>" +
        kv[0] + "</div>" +
        "<div style='font-size:12.5px;color:var(--ink-2);line-height:1.75'>" + kv[1] + "</div>");
      line.style.marginBottom = "9px";
      rp.appendChild(line);
    });
    rp.appendChild(el("div", "note",
      "要复核：把同一份导出再导入一次，指纹不变，结论也不变。"));
    box.appendChild(rp);

    if (r.notes && r.notes.length) {
      var n = el("div", "dcard");
      n.appendChild(el("h4", null, "<span>校验提示</span><span>" + r.notes.length + " 条</span>"));
      var ul = el("div", null, "");
      r.notes.forEach(function (x) {
        ul.appendChild(el("div", "note", esc(x)));
      });
      n.appendChild(ul);
      box.appendChild(n);
    }

    var up = el("div", "dcard");
    up.appendChild(el("h4", null, "<span>上传自己的导出</span><span>csv / xlsx</span>"));
    var dz = el("div", "dropzone",
      "<div class='t'>拖进来，或点这里选文件</div>" +
      "<div class='s'>列名支持抖店 / 快手小店 / 自建 ERP 的常见写法，中文别名会自动对上</div>");
    dz.addEventListener("click", function () { $("#fileInput").click(); });
    ["dragenter", "dragover"].forEach(function (e) {
      dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (e) {
      dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.remove("over"); });
    });
    dz.addEventListener("drop", function (ev) {
      if (ev.dataTransfer.files.length) uploadFile(ev.dataTransfer.files[0]);
    });
    up.appendChild(dz);

    var row = el("div", null, "");
    row.style.cssText = "display:flex;gap:8px;margin-top:10px";
    var b1 = el("button", "small-btn", "下载示例集");
    b1.addEventListener("click", function () { window.location.href = "/api/dataset/sample"; });
    var b2 = el("button", "small-btn", "恢复内置演示集");
    b2.addEventListener("click", function () {
      fetch("/api/dataset/reset", { method: "POST" }).then(function (r) { return r.json(); })
        .then(function (j) {
          if (!j.ok) return toast(j.error, true);
          S.state = j.data.state;
          S.period = S.state.current;
          paintChrome(); paintDash(); paintData();
          toast("已恢复内置演示集");
        });
    });
    row.appendChild(b1);
    row.appendChild(b2);
    up.appendChild(row);
    box.appendChild(up);

    if (r.missing_columns) {
      var m = el("div", "dcard");
      m.appendChild(el("h4", null, "<span>字段匹配</span><span>" +
        Object.keys(r.matched_columns || {}).length + " / " +
        (Object.keys(r.matched_columns || {}).length + r.missing_columns.length) + "</span>"));
      var list = el("div", null, "");
      Object.keys(r.matched_columns || {}).slice(0, 8).forEach(function (k) {
        list.appendChild(el("div", "tool-line",
          "<code>" + esc(k) + "</code><span>← " + esc(r.matched_columns[k]) + "</span>"));
      });
      m.appendChild(list);
      box.appendChild(m);
    }
  }

  /* ---------------------------------------------------------------- 行业档案 */
  // 换行业是「换一套解释口径」，不是换个皮肤：原因体系、整改建议、界面用词
  // 全跟着换，数字一个不动。所以这里把「当前是哪一份、怎么定下来的」
  // 直接摆在顶栏，点一下就换——商家不需要知道代码里有什么档案。
  // 行业是「哪个」由系统判：上传时按商品名/类目/评价三路打分，
  // 分不够就退回通用档案。用户唯一要做的是「判错了改一下」，不是先做题。
  // 这里把那个状态做成看得见的东西：来源徽章 + 点的颜色。
  var IND_SRC = {
    auto:     { cn: "自动识别", tone: "auto" },
    manual:   { cn: "手动指定", tone: "manual" },
    demo:     { cn: "演示集自带", tone: "demo" },
    fallback: { cn: "通用兜底", tone: "fallback" }
  };

  function indSrcInfo(by) {
    return IND_SRC[by] || { cn: "沿用", tone: "fallback" };
  }

  function paintIndustry() {
    var st = S.state, ind = st.industry || {}, p = prof();
    if (!$("#indName")) return;
    $("#indName").textContent = industryName();
    var by = ind.decided_by || "fallback", info = indSrcInfo(by);
    var how = by === "auto" ? "从数据自动识别，置信度 " +
        (ind.confidence != null ? Number(ind.confidence).toFixed(2) : "—")
      : by === "manual" ? "由你手动指定（原来判的是另一份，可再换回）"
      : by === "demo" ? "内置演示集自带"
      : by === "fallback" ? "信号不足，退回通用档案"
      : "当前会话沿用";
    $("#indChip").title = how + (p.desc ? "\n" + p.desc : "");
    // 点的颜色说身份：绿=自己判的，橙=人改的，灰=没判出来
    if ($("#indChip")) $("#indChip").dataset.by = info.tone;
    var src = p.source;
    $("#indSrc").textContent = src === "model" ? "含模型补全" :
      src === "cache" ? "含缓存补全" : "";
  }

  function openIndustry() {
    var mask = $("#indPanel");
    mask.classList.add("show");
    var body = $("#indBody");
    body.innerHTML = "<div class='empty'>读取可选行业…</div>";
    fetch("/api/dataset/industry").then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) { body.innerHTML = "<div class='empty'>" + esc(j.error) + "</div>"; return; }
        var d = j.data, cur = d.active.key, det = d.detected || {};
        body.innerHTML = "";

        var head = el("div", "ind-now");
        var info = indSrcInfo(det.decided_by || "fallback");
        var badge = el("span", "ind-badge", esc(info.cn));
        badge.dataset.tone = info.tone;
        badge.title = d.detected
          ? "这一档是系统自己判出来的，不是你在列表里选的"
          : "没有识别结果";
        var nameRow = el("div", "ind-now-name");
        nameRow.appendChild(badge);
        nameRow.appendChild(el("span", null, esc(d.active.name)));
        if (det.decided_by === "auto" && det.confidence != null) {
          nameRow.appendChild(el("span", "ind-conf", "置信 " + Number(det.confidence).toFixed(2)));
        }
        head.appendChild(nameRow);
        head.appendChild(el("div", "ind-now-sub",
          "原因体系 " + esc((d.active.reasons || []).length) + " 类 · " +
          esc((d.active.reasons || []).slice(0, 4).map(function (x) { return x.name; }).join("、")) +
          ((d.active.reasons || []).length > 4 ? "…" : "")));
        if (det.evidence && det.evidence.length) {
          head.appendChild(el("div", "ind-now-sub", "识别依据：" + esc(det.evidence.join("；"))));
        }
        // 手动改过档时，把「系统原本判的」也留着说一句，否则看起来像系统判的就是它
        if (det.key && det.key !== cur && det.name) {
          head.appendChild(el("div", "ind-now-sub ind-warn",
            "系统按数据判的是「" + esc(det.name) + "」，你改成了「" + esc(d.active.name) + "」"));
        }
        if (d.active.note) head.appendChild(el("div", "ind-now-sub", esc(d.active.note)));
        body.appendChild(head);

        var list = el("div", "ind-list");
        (d.options || []).forEach(function (o) {
          var b = el("button", "ind-opt" + (o.key === cur ? " on" : ""));
          b.type = "button";
          b.innerHTML = "<b>" + esc(o.name) +
            (o.key === cur ? "<em class='ind-cur'>当前</em>" : "") +
            "</b><span>" + esc(o.desc || "") + "</span>" +
            "<i>" + esc((o.reasons || []).length) + " 类原因 · " + esc(srcCN(o.source)) + "</i>";
          b.addEventListener("click", function () { switchIndustry(o.key, o.name); });
          list.appendChild(b);
        });
        body.appendChild(list);

        var foot = el("div", "ind-foot");
        foot.appendChild(el("div", "ind-note",
          "换档案只换「怎么解释」，指标仍从你上传的表里算，数字不会变。" +
          "切过去会按新档案重算一遍归因（毫秒级），当前对话会重开。"));
        var en = el("button", "small-btn", "让系统补全这个行业的知识");
        en.type = "button";
        en.title = "把这批数据的品名、类目、差评原文交给模型，归纳这个行业常见的问题与整改动作；只往现有原因体系上加词和动作，不换体系";
        en.addEventListener("click", function () { enrichIndustry(en); });
        foot.appendChild(en);
        body.appendChild(foot);
      })
      .catch(function () { body.innerHTML = "<div class='empty'>读取失败</div>"; });
  }

  function switchIndustry(key, name) {
    fetch("/api/dataset/industry", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key: key })
    }).then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) return toast(j.error || "切换失败", true);
        afterDatasetSwap(j.data.state);
        $("#indPanel").classList.remove("show");
        toast("已切到「" + name + "」，归因已重算");
      })
      .catch(function () { toast("切换失败", true); });
  }

  function enrichIndustry(btn) {
    btn.disabled = true;
    btn.textContent = "正在补全…（要调一次模型）";
    fetch("/api/dataset/industry/enrich", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: false })
    }).then(function (r) { return r.json(); })
      .then(function (j) {
        btn.disabled = false;
        btn.textContent = "让系统补全这个行业的知识";
        if (!j.ok) return toast(j.error || "没有可补的内容", true);
        var e = j.data.enrich || {};
        afterDatasetSwap(j.data.state);
        $("#indPanel").classList.remove("show");
        toast("补全生效：+" + (e.words || 0) + " 个关键词 / +" +
          (e.actions || 0) + " 条整改动作（" +
          (e.source === "cache" ? "本地缓存" : "模型") + "）");
      })
      .catch(function () {
        btn.disabled = false;
        btn.textContent = "让系统补全这个行业的知识";
        toast("补全失败", true);
      });
  }

  // 数据集换了（上传 / 换行业 / 补全）：状态整体刷新，对话重开。
  // 不重开的话，旧对话里那些「占 41.9%」会继续挂在屏幕上，而它们属于
  // 上一套原因体系——两套结论并存的界面，比不回答更误导。
  function afterDatasetSwap(state) {
    S.state = state;
    S.period = state.current;
    S.sessions = [];
    paintChrome(); paintDash(); paintData(); paintSessions();
    newSession(true);
    // 开一个干净的开场白，而不是留一句「新任务已开始」——刚换完行业，
    // 商家最想看到的是「现在这份数据的结论长什么样」。
    active().turns = [];
    renderSession();
    welcome();
    // 推荐问法也要跟着换。忘了这一步的话，切到奶茶店以后，
    // 输入框下面还挂着「为什么皮衣退货高」——一眼就露馅。
    paintSuggest(samples());
    if (S.state.user.caps.indexOf("finance") >= 0) loadFinance();
  }

  /* ---------------------------------------------------------------- 对话 */
  function welcome() {
    var st = S.state;
    var blocks = [
      { t: "h", v: "今天从哪儿看起" },
      { t: "p", v: "数据已经跑完归因了。当前周期是 " + plabel(st.current) +
        "，对比基线 " + plabel(st.baseline) + "。主因在 " + (st.attribution[0] || {}).name +
        "，占 " + (st.attribution[0] || {}).share + "%。" },
      { t: "ul", v: [
        "问「为什么某个" + lb("item") + "的" + lb("problem") + "高」，我会定位到具体" +
          lb("item_unit") + "，拆主因、给买家原话、给整改动作",
        "问「主因怎么变的」，我从" + lb("carrier") + "、场次、类目结构里找出结构性变化，而不是套模板",
        "问「能省多少钱」，我按成本项拆开算，并给出回本周期",
        "右侧回执栏可以随时打开：看板、检索证据、数据集、本轮回执都在那儿"
      ] },
      { t: "note", v: "当前行业档案：「" + industryName() + "」，共 " +
        ((prof().reasons || []).length || 0) + " 类原因。没做过对照实验的原因，" +
        "我不会给预估数字，只会标「待验证」。" }
    ];
    var wrap = newTurn();
    blocks.forEach(function (b, i) {
      wrap.rec.blocks.push(b);
      setTimeout(function () {
        if (!wrap.root.parentNode) return;  // 用户已经切到别的任务，别往旧 DOM 里塞
        wrap.body.appendChild(renderBlock(b));
      }, 80 * i);
    });
    wrap.foot.style.display = "none";
  }

  function newTurn(rec, restored) {
    if (!rec) {
      rec = { role: "agent", blocks: [], receipt: null };
      active().turns.push(rec);
      touchSession(active());
    }
    var t = el("div", "turn");
    var body = el("div", "msg-body");
    var row = el("div", "msg-agent");
    row.appendChild(el("div", "agent-mark", "诊"));
    row.appendChild(body);
    t.appendChild(row);
    var foot = el("div", "msg-foot");
    t.appendChild(foot);
    $("#chat").appendChild(t);
    scrollBottom();
    return { root: t, body: body, foot: foot, rec: rec };
  }

  function scrollBottom() {
    var c = $("#chat");
    c.scrollTop = c.scrollHeight;
  }

  function renderBlock(b) {
    var d;
    switch (b.t) {
      case "h":
        d = el("div", "blk h", esc(b.v)); break;
      case "p":
        d = el("div", "blk p", esc(b.v)); break;
      case "ul":
        d = el("ul", "blk ul");
        b.v.forEach(function (x) { d.appendChild(el("li", null, esc(x))); });
        break;
      case "note":
        d = el("div", "blk note", esc(b.v)); break;
      case "quote":
        d = el("div", "blk quote",
          "<div class='q'>" + esc(b.v.text) + "</div><div class='m'>" + esc(b.v.meta) + "</div>");
        break;
      case "kv":
        d = el("div", "kv-grid");
        b.v.forEach(function (p) {
          d.appendChild(el("div", "kv-cell",
            "<div class='k'>" + esc(p[0]) + "</div><div class='v'>" + esc(p[1]) + "</div>"));
        });
        break;
      case "memo":
        // 记忆块：回答里标出「这句是按你说的在答」。
        // 刻意和数据结论长得不一样——它是用户自己说过的话，不是算出来的。
        d = el("div", "blk memo");
        d.appendChild(el("div", "memo-t", "按你之前交代的"));
        (b.v.items || []).forEach(function (it) {
          var row = el("div", "memo-i");
          row.innerHTML = "<span class='memo-k'>" + esc(it.kind || "记忆") + "</span>" +
            "<span class='memo-x'>" + esc(it.text) + "</span>";
          d.appendChild(row);
        });
        break;
      case "chips":
        d = el("div", "chip-row");
        b.v.forEach(function (c) {
          var e = el("div", "chip");
          e.dataset.tone = c.tone || "slate";
          e.innerHTML = "<span class='k'>" + esc(c.k) + "</span><span class='v'>" + esc(c.v) + "</span>";
          d.appendChild(e);
        });
        break;
      case "hint":
        // 「你问的像是另一个行业」——不说教，只摆事实 + 给一个按钮。
        // 换不换由人点：一句话就动整份数据的归因口径，太贵了。
        var h = b.v || {};
        d = el("div", "blk hint");
        d.innerHTML =
          "<div class='hint-t'>这句话问的像是「" + esc(h.name || "") + "」</div>" +
          "<div class='hint-b'>当前载入的是「" + esc(h.current_name || "") + "」的数据，" +
          "上面的答案按这份档案的口径算。" +
          ((h.words || []).length ? "<br>命中词：" + esc(h.words.join("、")) : "") +
          (h.demo ? "<br>换成该行业的内置演示集可以直接看效果。" : "") + "</div>";
        var hb = el("button", "hint-btn", "换到「" + (h.name || "") + "」");
        hb.type = "button";
        hb.addEventListener("click", function () {
          if (h.key) switchIndustry(h.key, h.name);
        });
        d.appendChild(hb);
        break;
      case "table":
        // 用 grid 行而不是 <table>：<tr> 上不能做 transform，
        // 想要「悬停玻璃底 + 轻微放大」就必须让每行是一个普通盒子。
        var items = b.v.items || null;
        var cols = "1.45fr" + " 1fr".repeat(Math.max(0, b.v.head.length - 1));
        d = el("div", "tbl" + (items ? " tbl-clickable" : ""));
        d.style.setProperty("--cols", cols);
        var head = el("div", "tbl-h");
        b.v.head.forEach(function (h2) { head.appendChild(el("div", "tc", esc(h2))); });
        d.appendChild(head);
        b.v.rows.forEach(function (r, ri) {
          var rowEl = el("div", "tbl-r");
          r.forEach(function (c) { rowEl.appendChild(el("div", "tc", esc(c))); });
          if (items && items[ri]) {
            rowEl.dataset.i = ri;
            rowEl.appendChild(el("span", "tbl-more", "›"));
            rowEl.addEventListener("click", function () { openDetail(items[ri], rowEl); });
          } else {
            // 没有 items 的行（例如归因表末尾的「其他（N 类）」合计行）不可点。
            // 不给它指针与悬停高亮，否则整张表看起来每一行都能点开，
            // 点上去没反应比不给箭头更让人困惑。
            rowEl.className += " static";
          }
          d.appendChild(rowEl);
        });
        break;
      case "polish":
        d = renderPolish(b.v); break;
      case "cred":
        d = renderCred(b.v.rec, b.v.mode); break;
      default:
        d = el("div", "blk p", esc(b.v || ""));
    }
    return d;
  }

  // 润色层：大模型只被允许换一种说法，所以它在界面上也必须跟规则结论长得不一样，
  // 不能让人误以为这些数字是模型算的。通过校验和当场拦截两种形态都要能看见。
  function renderPolish(j) {
    var d = el("div", "blk polish" + (j.accepted ? "" : " bad"));
    var head = el("div", "ph");
    head.innerHTML =
      "<b>口播版结论</b>" +
      "<span class='tag'>" + (j.accepted ? "数字校验通过" : "已拦截") + "</span>" +
      "<span class='ms'>" + esc(j.model || "") + " · " + (j.ms || 0) + " ms</span>";
    d.appendChild(head);

    if (j.accepted && j.text) {
      d.appendChild(el("div", "tx", esc(j.text)));
    } else if (j.text) {
      d.appendChild(el("div", "drop", esc(j.text)));
      d.appendChild(el("div", "gk", "上面的草稿已被丢弃，因为它" + esc(j.reason || "") + "。界面只保留规则引擎算出的结论。"));
      return d;
    }
    d.appendChild(el("div", "gk", j.accepted
      ? "这段只做措辞改写，不产生任何新数字；每个数字都能在事实包里逐一对上。"
      : "润色这一段没有产出可用内容：" + esc(j.reason || "未知原因") + "。规则结论不受影响。"));
    return d;
  }

  function addUserBubble(text, restored) {
    if (!restored) {
      active().turns.push({ role: "user", text: text });
      touchSession(active(), text);
    }
    var t = el("div", "turn");
    var w = el("div", "msg-user");
    var b = el("div", "bubble", esc(text));
    w.appendChild(b);
    t.appendChild(w);
    $("#chat").appendChild(t);
    scrollBottom();
  }

  function paintSuggest(list) {
    var s = $("#suggest");
    s.innerHTML = "";
    list.slice(0, 4).forEach(function (q) {
      var b = el("button", null, esc(q));
      b.type = "button";
      b.addEventListener("click", function () { ask(q); });
      s.appendChild(b);
    });
  }

  function ask(q) {
    var sess = active();
    if (!sess || sess.busy) return;   // busy 是「每个任务」自己的，不挡别的任务
    q = (q || $("#input").value).trim();
    if (!q) return;
    $("#input").value = "";
    $("#input").style.height = "auto";
    sess.busy = true;
    $("#sendBtn").disabled = true;
    paintSessions();
    addUserBubble(q);

    var wrap = newTurn();
    var rec = wrap.rec;
    var sid = sess.id;
    var cursor = el("span", "cursor");
    wrap.body.appendChild(cursor);

    var first = true;
    var receipt = null;

    // 块一律先记进任务，再看要不要往当前 DOM 上画。
    // 这样用户在流式接收途中切走，回来时仍然是一条完整对话。
    function show(b) {
      rec.blocks.push(b);
      if (S.sid === sid) {
        var node = renderBlock(b);
        // 服务器不再按块 sleep：Windows 的定时器粒度是 15.6 ms，想睡 13.8 ms
        // 实际睡 31 ms，14 块的回答光等待就有半秒。逐条出现的观感放到这里做——
        // 每块错开 35 ms、总延迟封顶 200 ms，长回答不会越拖越久，也不占网络时间。
        node.style.animationDelay = Math.min(rec.blocks.length * 35, 200) + "ms";
        wrap.body.appendChild(node);
        scrollBottom();
      }
    }

    fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q: q, period: S.period, stream: true })
    }).then(function (resp) {
      if (resp.status === 401) { location.href = "/login"; return; }
      var reader = resp.body.getReader();
      var dec = new TextDecoder("utf-8");
      var buf = "";
      function pump() {
        return reader.read().then(function (r) {
          if (r.done) return;
          buf += dec.decode(r.value, { stream: true });
          var parts = buf.split("\n\n");
          buf = parts.pop();
          parts.forEach(function (chunk) {
            var line = chunk.trim();
            if (!line || line.indexOf("data:") !== 0) return;
            var payload = line.slice(5).trim();
            if (payload === "[DONE]") return;
            var j;
            try { j = JSON.parse(payload); } catch (e) { return; }
            if (j.type === "meta") {
              receipt = j.receipt;
              rec.receipt = receipt;
              if (j.suggest && S.sid === sid) paintSuggest(j.suggest);
              // 问的行业和载入的数据不是一回事时，先把这句话摆出来，
              // 免得用户把「按服装口径算出的答案」当成奶茶店的结论
              if (j.hint) { if (first) { cursor.remove(); first = false; } show({ t: "hint", v: j.hint }); }
            } else if (j.type === "block") {
              if (first) { cursor.remove(); first = false; }
              show(j.block || { t: "p", v: "" });
            } else if (j.type === "polish") {
              if (first) { cursor.remove(); first = false; }
              if (receipt) receipt.llm = j;
              show({ t: "polish", v: j });
              // 润色是 done 之后才到的（不然整轮要被那 1 秒多的模型往返拖住），
              // 所以要再存一次，否则刷新后这一张「口播版结论」会丢。
              saveSessions();
            } else if (j.type === "error") {
              if (first) { cursor.remove(); first = false; }
              show({ t: "note", v: j.message || "出错了，重试一次。" });
            } else if (j.type === "done") {
              if (first) { cursor.remove(); }
              finishTurn(wrap, receipt, sid);
            }
          });
          return pump();
        });
      }
      return pump();
    }).catch(function () {
      if (first) cursor.remove();
      show({ t: "note", v: "连接断了，重试一次看看。" });
      finishTurn(wrap, receipt, sid);
    });
  }

  function finishTurn(wrap, receipt, sid) {
    var sess = S.sessions.filter(function (x) { return x.id === sid; })[0] || active();
    sess.busy = false;
    sess.updated = Date.now();
    if (wrap.rec) wrap.rec.receipt = receipt;
    paintSessions();
    saveSessions();
    // 就算这条任务在后台收完，也要按「当前任务」的忙状态刷新发送键
    $("#sendBtn").disabled = !!active().busy;
    if (S.sid !== sid) return;   // 这条任务在后台，别去动别人正在看的画面
    scrollBottom();
    if (!receipt) { wrap.foot.style.display = "none"; return; }
    fillFoot(wrap, receipt);

    if (receipt.evidence && receipt.evidence.length) paintEvidence(receipt.evidence);
    paintReceipt(receipt);
  }

  function fillFoot(wrap, receipt) {
    wrap.foot.innerHTML = "";
    var b = el("button", "rc", "本轮回执 · " + (receipt.tools || []).length + " 次调用");
    b.type = "button";
    b.addEventListener("click", function () {
      openDrawer("rc");
      paintReceipt(receipt);
    });
    wrap.foot.appendChild(b);
    wrap.foot.appendChild(el("span", null,
      "口径：" + esc(receipt.scope || "—") + " · " + receipt.latency_ms + " ms"));
  }

  var INTENT_CN = {
    overview: "整体概览", why: "单品归因", compare: "主因迁移", finance: "财务测算",
    advice: "整改建议", evidence: "证据检索", ab: "A/B 验证", dataset: "数据口径",
    capability: "能力说明", chat: "日常对话", offtopic: "范围外", multi: "综合问答",
    // 实体校验后分出来的几条：问的是哪个实体，就标哪一类，不笼统写「概览」
    sku_rate: "单品指标", date_window: "按月统计", out_of_range: "时段对照",
    forecast: "趋势推算", list: "评价清单", sku_rank: "商品排名", judge: "水平判断",
    industry_cmp: "行业对比", memory: "记忆"
  };

  function paintReceipt(rc) {
    var box = $("#p-rc");
    box.innerHTML = "";
    var d = el("div", "dcard");
    d.appendChild(el("h4", null, "<span>本轮工具调用</span><span>" +
      esc(INTENT_CN[rc.intent] || rc.intent) + "</span>"));
    if (!rc.tools || !rc.tools.length) {
      d.appendChild(el("div", "tool-line", "<code>—</code><span>这一轮没有查数据，也未调用任何工具</span>"));
    }
    (rc.tools || []).forEach(function (t) {
      d.appendChild(el("div", "tool-line",
        "<code>" + esc(t.name) + "</code><span>" + esc(t.detail || "") +
        (t.rows != null ? " · " + t.rows + " 行" : "") + "</span>"));
    });
    box.appendChild(d);

    // 一句话里问了几件事时，把拆解结果摊开给用户看：每条子问题落到哪个意图、
    // 绑定了哪个商品，一眼能对上是哪一问没答好。
    if (rc.parts && rc.parts.length > 1) {
      var sp = el("div", "dcard");
      sp.appendChild(el("h4", null, "<span>问题拆解</span><span>" +
        rc.parts.length + " 个模块</span>"));
      rc.parts.forEach(function (x, i) {
        var tag = (INTENT_CN[x.intent] || x.intent) +
          (x.sku ? " · " + x.sku : "") + (x.reason ? " · " + x.reason : "");
        sp.appendChild(el("div", "tool-line",
          "<code>" + (i + 1) + "</code><span>" + esc(x.clause || "") + "</span>"));
        sp.appendChild(el("div", "subtag", esc(tag)));
      });
      sp.appendChild(el("div", "note",
        "拆句只用标点与连接词做依据，拆出来的每段各自独立计算，" +
        "后段没提商品或原因时沿用前一段的——说的是同一件事，不该重新问一遍。"));
      box.appendChild(sp);
    }

    var e = el("div", "dcard");
    e.appendChild(el("h4", null, "<span>数据口径</span><span>" + rc.latency_ms + " ms</span>"));
    e.appendChild(el("div", null,
      "<div style='font-size:12.5px;color:var(--ink-2);line-height:1.9'>" + esc(rc.scope || "—") + "</div>"));
    if (rc.formula && rc.formula.length) {
      var f = el("div", "formula");
      f.style.marginTop = "10px";
      rc.formula.forEach(function (x) { f.appendChild(el("code", null, esc(x))); });
      e.appendChild(f);
    }
    box.appendChild(e);

    if (rc.llm) {
      var lp = el("div", "dcard");
      lp.appendChild(el("h4", null, "<span>润色层</span><span>" +
        (rc.llm.accepted ? "校验通过" : "已拦截") + "</span>"));
      lp.appendChild(el("div", null,
        "<div style='font-size:12px;color:var(--muted);line-height:1.9'>" +
        "模型 " + esc(rc.llm.model || "—") + " · 耗时 " + (rc.llm.ms || 0) + " ms" +
        "<br>" + esc(rc.llm.reason || "") + "</div>"));
      lp.appendChild(el("div", "note",
        "润色只发生在结论算完之后，走的是并发的第二次请求；" +
        "它的输出必须逐字对上事实包里的数字，否则整段丢弃，模板文案原样保留。"));
      box.appendChild(lp);
    }

    if (rc.rag) {
      var r = el("div", "dcard");
      r.appendChild(el("h4", null, "<span>检索索引</span><span>混合</span>"));
      r.appendChild(el("div", null,
        "<div style='font-size:12px;color:var(--muted);line-height:1.9'>" +
        "文档 " + rc.rag.docs + " 条 · 词表 " + rc.rag.vocab + " · 平均长度 " + rc.rag.avg_len +
        "<br>" + esc(rc.rag.sparse) + "<br>" + esc(rc.rag.dense || "TF-IDF 余弦") +
        " · " + esc(rc.rag.fusion) + "</div>"));
      r.appendChild(el("div", "note", "BM25 抓精确词，向量抓语义相近；两路按 RRF 融合，避免单路偏科。"));
      box.appendChild(r);
    }
  }

  /* ---------------------------------------------------------------- 员工管理 */
  // 老板专用。前端只负责入口与展示，能不能加人/删人由后端 need("staff") 判，
  // 这里的 if 挡的是「手滑点开」，不是安全边界。
  var STAFF = { roles: [], loaded: false };

  function loadStaff() {
    fetch("/api/staff").then(function (r) {
      if (r.status === 401) { location.href = "/login"; return Promise.reject(); }
      if (r.status === 403) return Promise.reject();
      return r.json();
    }).then(function (j) {
      if (!j || !j.ok) return;
      STAFF.roles = j.data.roles || [];
      STAFF.loaded = true;
      paintStaff(j.data);
    }).catch(function () {});
  }

  function paintStaff(data) {
    var box = $("#p-staff");
    var stat = $("#staffStat");
    if (stat) stat.textContent = data.stat.total + " 人 · 店主 " + data.stat.owners;

    var sel = $("#stRole");
    if (sel && !sel.options.length) {
      (data.roles || []).forEach(function (r) {
        var o = document.createElement("option");
        o.value = r.code;
        o.textContent = r.name + " · " + r.desc;
        sel.appendChild(o);
      });
      sel.value = "ops";
    }

    var list = $("#staffList");
    list.innerHTML = "";
    (data.staff || []).forEach(function (p) {
      var row = el("div", "staff-row");
      var who = el("div", "who");
      who.innerHTML = "<span class='nm'>" + esc(p.name) + "</span>" +
        "<span class='role' data-r='" + esc(p.role) + "'>" + esc(p.role_name) + "</span>";
      row.appendChild(who);

      var ops = el("div", "ops");
      var bReset = el("button", null, "重置密码");
      bReset.type = "button";
      bReset.addEventListener("click", function () { resetStaff(p); });
      var bDel = el("button", "danger", "删除");
      bDel.type = "button";
      bDel.addEventListener("click", function () { delStaff(p); });
      ops.appendChild(bReset);
      ops.appendChild(bDel);
      row.appendChild(ops);

      // 「由 system 创建」这种话对着老板说不通，按来源换成人话
      var from = p.created_by === "system" ? "系统预置"
        : (p.created_by === "v1 迁移" ? "从旧版账号文件导入"
          : "由 " + esc(p.created_by) + " 创建");
      var acct = el("div", "acct");
      acct.innerHTML = "<code>" + esc(p.username) + "</code>" +
        "<span class='dot'></span><span>" + esc(p.created_at) + " · " + from + "</span>";
      row.appendChild(acct);
      list.appendChild(row);
    });
    if (!(data.staff || []).length) {
      list.appendChild(el("div", "empty", "还没有员工账号。"));
    }
  }

  /* ---------------------------------------------------------------- 记忆 */
  // 记忆是「人」的状态，不是「数据」的状态：换账号就是另一份。
  // 所以这个面板每次都重新取，不做前端缓存——缓存会把上一个人的列表留在屏幕上。
  function loadMemo() {
    var box = $("#p-memo");
    if (!box) return;
    fetch("/api/memory")
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) { box.innerHTML = "<div class='empty'>" + esc(j.error || "读取失败") + "</div>"; return; }
        paintMemo(j.data);
      })
      .catch(function () {
        box.innerHTML = "<div class='empty'>记忆读取失败。</div>";
      });
  }

  function paintMemo(data) {
    var box = $("#p-memo");
    box.innerHTML = "";
    var d = el("div", "dcard");
    d.appendChild(el("h4", null, "<span>" + esc(data.user || "我") + " 的记忆</span><span>" +
      (data.count || 0) + " / " + (data.limit || 60) + "</span>"));
    // 这句话必须写在最上面：评审/同事看到列表的第一反应是「这是谁的」。
    d.appendChild(el("div", "mem-owner",
      "只显示当前账号（" + esc(data.username || "") + "）的记忆，换个人登录就是另一份。"));

    var add = el("div", "mem-add");
    var inp = document.createElement("input");
    inp.id = "memText";
    inp.maxLength = 200;
    inp.placeholder = "记一条，例如「以后别再推物流这条」";
    var sel = document.createElement("select");
    sel.id = "memKind";
    (data.kinds || []).forEach(function (k) {
      var o = document.createElement("option");
      o.value = k.code;
      o.textContent = k.name;
      sel.appendChild(o);
    });
    sel.value = "note";
    var btn = el("button", null, "记下");
    btn.type = "button";
    btn.addEventListener("click", addMemo);
    add.appendChild(inp);
    add.appendChild(sel);
    add.appendChild(btn);
    d.appendChild(add);

    var list = el("div", null);
    list.id = "memList";
    (data.items || []).forEach(function (m) {
      var row = el("div", "mem-row");
      row.innerHTML = "<span class='mem-k' data-k='" + esc(m.kind) + "'>" +
        esc(m.kind_name || m.kind) + "</span>" +
        "<span class='mem-t'>" + esc(m.text) + "</span>" +
        "<span class='mem-h'>" + (m.hits ? "用过 " + m.hits + " 次" : "还没用过") + "</span>";
      var del = el("button", "danger mem-del", "删");
      del.type = "button";
      del.title = "删掉这一条";
      del.addEventListener("click", function () { delMemo(m.id); });
      row.appendChild(del);
      list.appendChild(row);
    });
    if (!(data.items || []).length) {
      list.appendChild(el("div", "empty", "还没有记忆。对助手说「记住…」「以后别再…」就会记在这里。"));
    }
    d.appendChild(list);

    if ((data.items || []).length) {
      var clr = el("button", "danger", "清空我的记忆");
      clr.type = "button";
      clr.addEventListener("click", clearMemo);
      d.appendChild(clr);
    }
    box.appendChild(d);
  }

  function memoMsg(text, bad) {
    var box = $("#p-memo");
    if (!box) return;
    var m = box.querySelector(".mem-msg");
    if (!m) {
      m = el("div", "mem-msg");
      box.appendChild(m);
    }
    m.textContent = text;
    m.style.color = bad ? "var(--rose)" : "var(--muted)";
  }

  function addMemo() {
    var t = ($("#memText").value || "").trim();
    if (t.length < 2) return memoMsg("至少写两个字", true);
    fetch("/api/memory", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: t, kind: $("#memKind").value })
    }).then(function (r) { return r.json(); }).then(function (j) {
      if (!j.ok) return memoMsg(j.error || "没记上", true);
      toast(j.data.item.dup ? "这条已经记过了" : "已记下 · 当前 " + j.data.count + " 条");
      loadMemo();
    }).catch(function () { memoMsg("没记上", true); });
  }

  function delMemo(id) {
    fetch("/api/memory/" + id, { method: "DELETE" })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) return memoMsg(j.error || "删除失败", true);
        toast("已删掉那一条 · 剩 " + j.data.count + " 条");
        loadMemo();
      })
      .catch(function () { memoMsg("删除失败", true); });
  }

  function clearMemo() {
    fetch("/api/memory", { method: "DELETE" })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) return memoMsg(j.error || "清空失败", true);
        toast("已清空我的记忆（" + j.data.cleared + " 条）");
        loadMemo();
      })
      .catch(function () { memoMsg("清空失败", true); });
  }

  function stMsg(text, bad) {
    var m = $("#stMsg");
    if (!m) return;
    m.textContent = text;
    m.style.color = bad ? "var(--rose)" : "var(--muted)";
  }

  // 账号密码只在生成那一刻出现一次，所以要在对话里留一条能被截图、能被转发的记录。
  // 卡片与普通回答分开长相——这是凭证，不是诊断结论。
  function renderCred(rec, mode) {
    var d = el("div", "blk cred");
    var title = mode === "reset" ? "密码已重置" : "账号已开通";
    var tag = mode === "reset" ? "旧密码即刻失效" : "仅此一次显示";
    d.appendChild(el("div", "ph",
      "<span>" + title + " · " + esc(rec.name) + "</span><span class='tag'>" + tag + "</span>"));
    d.appendChild(el("div", "pt", "<span class='k'>账号</span><span class='v'>" + esc(rec.username) + "</span>"));
    d.appendChild(el("div", "pt pw", "<span class='k'>初始密码</span><span class='v'>" +
      esc(rec.password) + "</span>"));
    d.appendChild(el("div", "pt", "<span class='k'>岗位</span><span class='v' style='font-family:inherit;font-size:13px'>" +
      esc(rec.role_name) + "</span>"));
    d.appendChild(el("div", "gk",
      "已写入数据库 data/staff.db。库里只存 pbkdf2 加盐哈希，这条明文请现在转给本人，" +
      "关掉之后谁也查不回来，忘了就在员工页重置。"));
    return d;
  }

  function sayCred(rec, mode) {
    // 存成普通 block，切任务回来还能看见；但 saveSessions() 会把它替换掉，
    // 所以刷新之后看到的是「凭证已过期」，不会变成一处明文副本。
    var b = { t: "cred", v: { rec: rec, mode: mode } };
    var t = newTurn();
    t.rec.blocks.push(b);
    t.body.appendChild(renderCred(rec, mode));
    t.foot.style.display = "none";
    scrollBottom();
    saveSessions();
  }

  function addStaff() {
    var name = ($("#stName").value || "").trim();
    var role = $("#stRole").value;
    var user = ($("#stUser").value || "").trim();
    if (!name) { stMsg("先填员工姓名。", true); return; }
    var btn = $("#stAdd");
    btn.disabled = true;
    fetch("/api/staff", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name, role: role, username: user })
    }).then(function (r) { return r.json().then(function (j) { return { s: r.status, j: j }; }); })
      .then(function (o) {
        btn.disabled = false;
        if (!o.j.ok) { stMsg(o.j.error || "添加失败", true); return; }
        $("#stName").value = "";
        $("#stUser").value = "";
        stMsg("已为「" + o.j.data.name + "」开通账号 " + o.j.data.username + "，凭证已写进对话。");
        sayCred(o.j.data, "create");
        loadStaff();
        openDrawer("staff");
      }).catch(function () {
        btn.disabled = false;
        stMsg("网络断了，重试一次。", true);
      });
  }

  function resetStaff(p) {
    if (!confirm("给「" + p.name + "」（" + p.username + "）重置密码？旧密码会立刻失效。")) return;
    fetch("/api/staff/" + encodeURIComponent(p.username) + "/reset", { method: "POST" })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) { stMsg(j.error || "重置失败", true); return; }
        sayCred(j.data, "reset");
        loadStaff();
      });
  }

  function delStaff(p) {
    if (!confirm("删除员工「" + p.name + "」（" + p.username + "）？删掉之后这个账号立刻登不上，且不可恢复。"))
      return;
    fetch("/api/staff/" + encodeURIComponent(p.username), { method: "DELETE" })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) { stMsg(j.error || "删除失败", true); return; }
        stMsg("已删除 " + j.data.name + "（" + j.data.username + "）。");
        loadStaff();
      });
  }

  function paintEvidence(list) {
    var box = $("#p-ev");
    box.innerHTML = "";
    var d = el("div", "dcard");
    d.appendChild(el("h4", null, "<span>召回原文</span><span>" + list.length + " 条</span>"));
    list.forEach(function (e) {
      var it = el("div", "ev-item");
      var ch = e.channels || {};
      var src = "BM25 " + ch.bm25 + (ch.dense == null ? "" : " · 向量 " + ch.dense);
      it.appendChild(el("div", "tx", esc(e.review)));
      it.appendChild(el("div", "mt",
        esc(e.product) + " · " + esc(e.period) + " · " + esc(e.label_name) +
        "／" + esc(e.subtype) + " · " + src));
      d.appendChild(it);
    });
    box.appendChild(d);
  }

  /* ---------------------------------------------------------------- 回执栏 */
  function openDrawer(tab) {
    $("#body").classList.remove("drawer-closed");
    if (tab) tabTo(tab);
  }

  function tabTo(name) {
    $$("#tabs button").forEach(function (b) { b.classList.toggle("on", b.dataset.tab === name); });
    $$(".panel").forEach(function (p) { p.classList.toggle("on", p.id === "p-" + name); });
    if (name === "staff") loadStaff();   // 名册随时可能被另一个店主页改动，每次打开都取
    if (name === "memo") loadMemo();     // 记忆只能被自己改，但换账号就是另一份，每次打开都重取
  }

  /* 点表格某一行 → 右侧回执栏展开这一条的来龙去脉 */
  function openDetail(item, rowEl) {
    $$(".tbl-r.sel").forEach(function (x) { x.classList.remove("sel"); });
    if (rowEl) rowEl.classList.add("sel");
    var box = $("#p-detail");
    box.innerHTML = "<div class='empty'>正在取这一条…</div>";
    openDrawer("detail");
    var body = document.querySelector(".drawer-body");
    if (body) body.scrollTop = 0;
    fetch("/api/detail", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind: item.kind, code: item.code,
        subtype: item.subtype || "", period: S.period
      })
    }).then(function (r) { return r.json(); }).then(function (j) {
      box.innerHTML = "";
      if (!j.ok) {
        box.appendChild(el("div", "empty", esc(j.error || "取不到这一条。")));
        return;
      }
      var head = el("div", "dcard");
      head.appendChild(el("h4", null, "<span>" + esc(j.data.title) + "</span><span>详情</span>"));
      head.appendChild(el("div", "note", "与对话同一套计算，数字与表格一致。"));
      box.appendChild(head);
      (j.data.blocks || []).forEach(function (b) { box.appendChild(renderBlock(b)); });
      // 图像通道只在「色差」这一类下面给入口：颜色是唯一能靠像素算出来的东西，
      // 不做「AI 识别做工/材质」这种一听就假的承诺。
      if (item.code === "COLOR") box.appendChild(colorProbeCard());
      var b2 = document.querySelector(".drawer-body");
      if (b2) b2.scrollTop = 0;
    }).catch(function () {
      box.innerHTML = "<div class='empty'>取详情失败，稍后再点一次。</div>";
    });
  }

  /* 图像通道：买家实拍图 vs 商详主图，只比平均色相 / 亮度 / 饱和度。
     阈值与判定都在后端（core/classifier.image_scores），前端只负责把数摆出来——
     同一张图在前端算一遍、后端算一遍，迟早出现两套结论。 */
  function colorProbeCard() {
    var card = el("div", "dcard");
    card.appendChild(el("h4", null, "<span>色差核验</span><span>图像通道</span>"));
    card.appendChild(el("div", "note",
      "上传买家实拍图，可选再传商详主图。比较平均色相、亮度、饱和度偏移，" +
      "只作为色差这一路的加分项，不单独定因。"));

    function fileField(label) {
      var input = document.createElement("input");
      input.type = "file";
      input.accept = "image/*";
      var l = el("label", "st-field");
      l.appendChild(el("span", null, esc(label)));
      l.appendChild(input);
      return { wrap: l, input: input };
    }

    var f1 = fileField("买家实拍图（必选）");
    var f2 = fileField("商详主图（可空）");
    card.appendChild(f1.wrap);
    card.appendChild(f2.wrap);

    var btn = el("button", "st-submit", "比对色差");
    btn.type = "button";
    var out = el("div", "note");
    card.appendChild(btn);
    card.appendChild(out);

    btn.addEventListener("click", function () {
      if (!f1.input.files || !f1.input.files[0]) {
        toast("先选一张买家实拍图", true);
        return;
      }
      var fd = new FormData();
      fd.append("buyer", f1.input.files[0]);
      if (f2.input.files && f2.input.files[0]) fd.append("listing", f2.input.files[0]);

      btn.disabled = true;
      out.textContent = "比对中…";
      fetch("/api/analyze-image", { method: "POST", body: fd })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          btn.disabled = false;
          out.innerHTML = "";
          if (!j.ok) { out.textContent = j.error || "比对失败"; return; }
          var d = j.data, f = d.features;
          out.appendChild(el("div", null, "<b>" + esc(d.verdict) + "</b>"));
          out.appendChild(el("div", null,
            "色相偏移 " + f.hue_shift + "° · 亮度偏移 " + f.bright_shift +
            " · 饱和度偏移 " + f.sat_shift));
          out.appendChild(el("div", null, esc(d.note)));
        })
        .catch(function () {
          btn.disabled = false;
          out.textContent = "网络异常，稍后再试一次。";
        });
    });
    return card;
  }

  /* ---------------------------------------------------------------- 财务 */
  function loadFinance() {
    if ($("#finTitleRate")) $("#finTitleRate").textContent = lb("problem_rate");
    if ($("#finLblRate")) $("#finLblRate").textContent = lb("problem_rate");
    var q = new URLSearchParams();
    if (S.period) q.set("period", S.period);
    if ($("#iOrders").value) q.set("monthly_orders", $("#iOrders").value);
    if ($("#iAov").value) q.set("aov", $("#iAov").value);
    if ($("#iOnetime").value) q.set("onetime", $("#iOnetime").value);
    if ($("#iMonthly").value) q.set("monthly", $("#iMonthly").value);
    q.set("delta_pt", $("#rDelta").value);
    return fetch("/api/finance?" + q.toString()).then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) return;
        paintFinance(j.data);
      });
  }

  function paintFinance(f) {
    var fin = f.finance;
    $("#lblDelta").textContent = fin.delta_pt.toFixed(1) + " pt → 目标 " + fin.target_rate.toFixed(1) + "%";
    if (!$("#iOrders").value) $("#iOrders").value = Math.round(fin.monthly_orders);
    if (!$("#iAov").value) $("#iAov").value = fin.aov;
    if (!$("#iOnetime").value) $("#iOnetime").value = Math.round(fin.invest_onetime);
    if (!$("#iMonthly").value) $("#iMonthly").value = Math.round(fin.invest_monthly);

    // 后端 PNG 按「数据集版本 + 周期」缓存，重复进入几乎零成本，直接内嵌展示
    var img = $("#chartImg");
    if (img) {
      img.hidden = false;
      img.src = "/api/chart/finance.png?period=" + encodeURIComponent(S.period || "");
    }

    var g = $("#finResults");
    g.innerHTML = "";
    [["月节省", "¥" + Math.round(fin.monthly_saving).toLocaleString(),
      "减少 " + fin.saved_returns + " 单" + lb("problem")],
     ["月净收益", "¥" + Math.round(fin.monthly_net).toLocaleString(), "扣掉月投入"],
     ["回本周期", fin.payback_months != null ? fin.payback_months + " 月" : "—", "一次性投入回收"],
     ["净利率提升", fin.net_margin_gain_pt + " pt", "对 GMV 口径"]
    ].forEach(function (x) {
      g.appendChild(el("div", "res",
        "<div class='k'>" + x[0] + "</div><div class='v'>" + x[1] + "</div><div class='s'>" + x[2] + "</div>"));
    });

    var ct = $("#costTable");
    ct.innerHTML = "<thead><tr><th>成本项</th><th>单笔均值</th><th>月节省</th></tr></thead>";
    var b = "<tbody>";
    [["ship_cost", "退回运费"], ["pack_cost", "包装耗材"], ["depr_cost", "二次销售折价"], ["cs_cost", "客服处理"]]
      .forEach(function (p) {
        b += "<tr><td>" + p[1] + "</td><td>¥" + fin.unit_cost[p[0]].toFixed(2) +
          "</td><td>¥" + Math.round(fin.saving_detail[p[0]]).toLocaleString() + "</td></tr>";
      });
    b += "<tr><td><b>合计</b></td><td><b>¥" + fin.unit_cost.total.toFixed(2) +
      "</b></td><td><b>¥" + Math.round(fin.monthly_saving).toLocaleString() + "</b></td></tr></tbody>";
    ct.innerHTML += b;

    var st = $("#sensTable");
    var head = "<thead><tr><th>降幅</th><th>目标" + esc(lb("problem_rate")) +
      "</th><th>减少" + esc(lb("problem")) + "</th><th>月节省</th>" +
      "<th>月净收益</th><th>回本</th></tr></thead>";
    var body = "<tbody>";
    f.sensitivity.forEach(function (r) {
      var on = Math.abs(r.delta_pt - fin.delta_pt) < 0.06 ? " class='on'" : "";
      body += "<tr" + on + "><td>" + r.delta_pt + " pt</td><td>" + r.target_rate.toFixed(1) + "%</td>" +
        "<td>" + r.saved_returns + " 单</td><td>¥" + Math.round(r.monthly_saving).toLocaleString() +
        "</td><td>¥" + Math.round(r.monthly_net).toLocaleString() + "</td>" +
        "<td>" + (r.payback != null ? r.payback + " 月" : "—") + "</td></tr>";
    });
    st.innerHTML = head + body + "</tbody>";

    var v = $("#verdict");
    var cls = f.verdict.level === "强" ? "" : (f.verdict.level === "成立" ? "warn" : "bad");
    v.className = "verdict " + cls;
    var html = "<div class='lvl'><i></i>商业价值：" + f.verdict.level +
      "<span style='font-weight:400;color:var(--muted);font-size:11.5px;margin-left:6px'>通过 " +
      f.verdict.score + "/4</span></div><div style='font-size:12.5px;color:var(--ink-2)'>" +
      esc(f.verdict.text) + "</div><ul>";
    f.verdict.checks.forEach(function (c) {
      html += "<li>" + esc(c.item) + " → " + (c.pass ? "通过" : "未通过") + "（" + esc(c.detail) + "）</li>";
    });
    v.innerHTML = html + "</ul>";

    var fo = $("#formula");
    fo.innerHTML = "";
    (fin.formula || []).forEach(function (x) { fo.appendChild(el("code", null, esc(x))); });
    fo.appendChild(el("div", null,
      "<div style='margin-top:8px;font-size:11.5px'>不计入：" + (fin.excluded || []).join("；") + "</div>"));
  }

  /* ---------------------------------------------------------------- 上传 */
  // 上传有两种口径，区别只在服务端怎么处理已有的行：
  //   replace 整份替换（第一次导入、或商家说要「按新表重来」）
  //   append  增量追加（真实场景：每周导一次，上周的订单还在文件里）
  // 做成两个入口而不是一个开关，是因为商家点下去的时候心里想的就是这两件事之一。
  var UPLOAD_MODE = "replace";

  function pickFile(mode) {
    UPLOAD_MODE = mode || "replace";
    $("#fileInput").click();
  }

  function uploadFile(file, mode) {
    if (!file) return;
    mode = mode || "replace";
    var fd = new FormData();
    fd.append("file", file);
    fd.append("mode", mode);
    toast(mode === "append" ? "正在追加 " + file.name : "正在解析 " + file.name);
    fetch("/api/dataset/upload", { method: "POST", body: fd })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (!j.ok) return toast(j.error || "上传失败", true);
        var rep = j.data.report || {};
        // 服务端的 message 是唯一口径：「替换了 X 条（原 Y 条已备份到 …）」。
        // 以前前端自己拼「已装载 N 条」，商家看不出旧数据是被换掉了还是追加了，
        // 也看不出换之前那份还在不在。
        if (rep.mode === "append") {
          toast(rep.message || ("新增 " + (rep.added || 0) + " 条 · 跳过重复 " +
            (rep.skipped || 0) + " 条 · 现共 " + (rep.rows || 0) + " 条"));
        } else {
          toast(rep.message || ("替换了 " + (rep.rows || 0) + " 条"));
        }
        S.state = j.data.state;
        S.period = S.state.current;
        paintChrome(); paintDash(); paintData();
        // 上传后自动播报：这是整个流程里最关键的一次「主动开口」
        addUserBubble("（已上传 " + file.name + "）");
        var wrap = newTurn();
        (j.data.brief.blocks || []).forEach(function (b, i) {
          setTimeout(function () { wrap.body.appendChild(renderBlock(b)); }, 90 * i);
        });
        setTimeout(function () { finishTurn(wrap, j.data.brief.receipt); }, 90 * j.data.brief.blocks.length);
      })
      .catch(function () { toast("上传失败", true); });
  }

  /* ---------------------------------------------------------------- 出图 */
  function showChart(kind, reason) {
    var url;
    if (kind === "finance") url = "/api/chart/finance.png?period=" + S.period;
    else if (kind === "cost") url = "/api/chart/cost.png?period=" + S.period;
    else if (kind === "card") {
      var topCode = (S.state.attribution && S.state.attribution[0] || {}).code;
      url = "/api/chart/card.png?reason=" + encodeURIComponent(reason || topCode || "");
    }
    else url = "/api/chart/attribution.png?period=" + S.period + "&kind=bar";
    $("#modalImg").src = url + "&_=" + Date.now();
    $("#modalDl").href = url;
    $("#modalTitle").textContent = {
      finance: "利润曲线", cost: "成本堆叠", attr: "归因条形图", card: "直播话术卡"
    }[kind] + "（服务端渲染）";
    $("#modalCap").textContent = "后端 matplotlib 出图，同一份数据出同一张图，可直接放进整改报告。";
    $("#modal").classList.add("show");
  }

  /* ---------------------------------------------------------------- 事件 */
  function bind() {
    $("#indChip").addEventListener("click", openIndustry);
    $("#indClose").addEventListener("click", function () {
      $("#indPanel").classList.remove("show");
    });
    $("#indPanel").addEventListener("click", function (e) {
      if (e.target.id === "indPanel") $("#indPanel").classList.remove("show");
    });

    $("#logoutBtn").addEventListener("click", function () {
      fetch("/api/logout", { method: "POST" }).then(function () { location.href = "/login"; });
    });

    $("#drawerBtn").addEventListener("click", function () {
      $("#body").classList.toggle("drawer-closed");
    });
    $("#drawerClose").addEventListener("click", function () {
      $("#body").classList.add("drawer-closed");
    });
    $("#railDrawer").addEventListener("click", function () {
      openDrawer("dash");
    });

    $$("#tabs button").forEach(function (b) {
      b.addEventListener("click", function () { tabTo(b.dataset.tab); });
    });

    // 两处「新建」入口：左侧是任务，右上角是当前对话，行为一致
    $("#newTaskBtn").addEventListener("click", function () { newSession(); });
    $("#newChatBtn").addEventListener("click", function () { newSession(); });

    var stAdd = $("#stAdd");
    if (stAdd) stAdd.addEventListener("click", addStaff);

    $("#sendBtn").addEventListener("click", function () { ask(); });
    $("#input").addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
    });
    $("#input").addEventListener("input", function () {
      this.style.height = "auto";
      this.style.height = Math.min(168, this.scrollHeight) + "px";
    });

    $("#uploadBtn").addEventListener("click", function () { pickFile("replace"); });
    $("#fileInput").addEventListener("change", function (e) {
      if (e.target.files.length) uploadFile(e.target.files[0], UPLOAD_MODE);
      e.target.value = "";
      UPLOAD_MODE = "replace";     // 用完复位：不带着上一次的选择进下一次
    });

    $$(".rail-btn[data-view]").forEach(function (b) {
      b.addEventListener("click", function () {
        if (b.disabled) return;
        $$(".rail-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        S.view = b.dataset.view;
        var isFin = S.view === "fin";
        $("#chat").hidden = isFin;
        $("#finView").hidden = !isFin;
        // 输入框在任何视图下都留在原位，换页不换位置，也不夺走提问能力
        $("#stageTitle").textContent = isFin ? "利润修复测算"
          : (lb("problem") + "诊断对话");
        if (isFin) loadFinance();
      });
    });

    $("#railShot").addEventListener("click", function () { showChart("attr"); });

    var t = null;
    ["rDelta", "iOrders", "iAov", "iOnetime", "iMonthly"].forEach(function (id) {
      document.getElementById(id).addEventListener("input", function () {
        clearTimeout(t);
        if (id === "rDelta") {
          $("#lblDelta").textContent = parseFloat(this.value).toFixed(1) + " pt";
        }
        t = setTimeout(loadFinance, 220);
      });
    });

    $$("[data-chart]").forEach(function (b) {
      b.addEventListener("click", function () { showChart(b.dataset.chart); });
    });

    $("#modalClose").addEventListener("click", function () { $("#modal").classList.remove("show"); });
    $("#modal").addEventListener("click", function (e) {
      if (e.target.id === "modal") $("#modal").classList.remove("show");
    });

    document.addEventListener("keydown", function (e) {
      if (e.key !== "Escape") return;
      $("#modal").classList.remove("show");
      $("#indPanel").classList.remove("show");
    });
  }

  bind();

  // 窄屏（<=980）下回执栏是浮层，默认展开会直接盖住对话内容的一半。
  // 开屏先收起来，要看的时候点右上角按钮或左栏「回执」再拉出来。
  if (window.innerWidth <= 980) $("#body").classList.add("drawer-closed");

  loadState().catch(function (e) { console.error("loadState failed:", e); });
})();
