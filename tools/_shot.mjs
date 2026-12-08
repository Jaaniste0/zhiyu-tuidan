// 用 CDP 驱动无头 Edge 给商家端截图，用于本地验收。
// 用法: node tools/_shot.mjs <scenario> <out.png> [宽] [高]
// scenario: login | main | chat | fin | drawer

import { spawn } from "node:child_process";
import fs from "node:fs";

const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = 9344;
const PROFILE = "C:/Users/bbmm2/AppData/Local/Temp/zy_cdp_" + Date.now();
const BASE = process.env.ZY_BASE || "http://127.0.0.1:5180";

const scenario = process.argv[2] || "main";
const OUT = process.argv[3] || "out/shot.png";
const W = Number(process.argv[4] || 1500);
const H = Number(process.argv[5] || 940);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const child = spawn(EDGE, [
  "--headless=new", "--disable-gpu", "--no-sandbox",
  "--no-proxy-server", "--no-first-run", "--disable-background-networking",
  "--force-device-scale-factor=1.25",
  `--remote-debugging-port=${PORT}`, `--user-data-dir=${PROFILE}`,
  `--window-size=${W},${H}`, "about:blank",
], { stdio: "ignore" });

async function version() {
  for (let i = 0; i < 100; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/version`);
      if (r.ok) return r.json();
    } catch {}
    await sleep(150);
  }
  throw new Error("CDP 未就绪");
}

class CDP {
  constructor(ws) {
    this.ws = ws; this.id = 0; this.pending = new Map();
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.method === "Runtime.exceptionThrown") {
        const d = m.params.exceptionDetails;
        console.error("PAGE ERROR:", (d.exception && d.exception.description) || d.text);
      }
      if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
        console.error("PAGE CONSOLE:", m.params.args.map(a => a.value || a.description).join(" "));
      }
      if (m.id && this.pending.has(m.id)) {
        const p = this.pending.get(m.id); this.pending.delete(m.id);
        m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result);
      }
    };
  }
  send(method, params = {}, sessionId) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params, sessionId }));
    });
  }
}

function connect(url) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url);
    ws.onopen = () => resolve(new CDP(ws));
    ws.onerror = (e) => reject(e);
  });
}

async function main() {
  const v = await version();
  const cdp = await connect(v.webSocketDebuggerUrl);

  const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
  const S = (m, p) => cdp.send(m, p, sessionId);

  await S("Page.enable");
  await S("Runtime.enable");
  await S("Emulation.setDeviceMetricsOverride", {
    width: W, height: H, deviceScaleFactor: 1.25, mobile: false,
  });

  const go = async (url) => {
    await S("Page.navigate", { url });
    await sleep(1100);
  };

  const ev = async (expr, wait = 500) => {
    const r = await S("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
    await sleep(wait);
    return r.result && r.result.value;
  };

  if (scenario === "wheelcheck") {
    await go(BASE + "/login");
    const op = () => ev(`getComputedStyle(document.getElementById('pitchMore')).opacity`, 120);
    const a = await op();
    await ev(`window.dispatchEvent(new PointerEvent('pointermove', {bubbles:true}))`, 350);
    const b = await op();
    await ev(`window.dispatchEvent(new WheelEvent('wheel', {bubbles:true, deltaY:180}))`, 900);
    const c = await op();
    console.log("WHEELCHECK initial:", a, "after pointermove:", b, "after wheel:", c);
  }

  if (scenario === "chprobe") {
    await go(BASE + "/login");
    console.log("CH count:", await ev(`document.querySelectorAll('#pitchTitle .ch').length`, 150));
    console.log("CH opacity:", await ev(`getComputedStyle(document.querySelector('#pitchTitle .ch')).opacity`, 150));
    const r = await ev(`(() => { const b=document.getElementById('pitchTitle').getBoundingClientRect(); return {x:b.x+b.width/2, y:b.y+b.height/2}; })()`, 150);
    console.log("rect:", r);
    await S("Input.dispatchMouseEvent", { type: "mouseMoved", x: r.x, y: r.y });
    await sleep(1200);
    console.log("CH hovered:", await ev(`(() => { const e=document.querySelector('#pitchTitle .ch'); return getComputedStyle(e).transform + ' / ' + getComputedStyle(e).color; })()`, 150));
  } else if (scenario === "rvcheck") {
    await go(BASE + "/login");
    const before = await ev(`getComputedStyle(document.querySelector('.pitch-foot')).opacity`, 200);
    const canScroll = await ev(`document.documentElement.scrollHeight > window.innerHeight`, 200);
    console.log("RV before:", before, " canScroll:", canScroll);
    await ev(`window.scrollTo(0, document.documentElement.scrollHeight)`, 1100);
    const after = await ev(`getComputedStyle(document.querySelector('.pitch-foot')).opacity`, 200);
    console.log("RV after:", after);
  } else if (scenario === "login") {
    await go(BASE + "/login");
  } else if (scenario === "logindemo") {
    await go(BASE + "/login");
    await ev(`document.getElementById('demoToggle').click()`, 600);
  } else if (scenario === "loginactive") {
    await go(BASE + "/login");
    await ev(`window.dispatchEvent(new WheelEvent('wheel', {bubbles:true, deltaY:180}))`, 1000);
  } else if (scenario === "loginhover") {
    await go(BASE + "/login");
    const r = await ev(`(() => {
      const c = document.querySelectorAll('#pitchTitle .ch')[3];
      const b = c.getBoundingClientRect();
      return {x: b.x + b.width / 2, y: b.y + b.height / 2};
    })()`, 150);
    await S("Input.dispatchMouseEvent", { type: "mouseMoved", x: r.x, y: r.y });
    await sleep(700);
    const probe = `(() => {
      const cs = document.querySelectorAll('#pitchTitle .ch');
      const f = i => getComputedStyle(cs[i]).transform + ' / ' + getComputedStyle(cs[i]).color;
      return {hovered: f(3), neighbor: f(4), far: f(10)};
    })()`;
    console.log("CHAR HOVER:", await ev(probe, 100));
    await S("Input.dispatchMouseEvent", { type: "mouseMoved", x: 20, y: 20 });
    await sleep(600);
    console.log("AFTER LEAVE:", await ev(probe, 100));
    await S("Input.dispatchMouseEvent", { type: "mouseMoved", x: r.x, y: r.y });
    await sleep(700);
  } else {
    await go(BASE + "/login");
    await ev(`(() => {
      document.getElementById('username').value='laoban';
      document.getElementById('password').value='123456';
      document.getElementById('loginForm').dispatchEvent(new Event('submit',{cancelable:true}));
      return 1;
    })()`, 2200);
  }

  if (scenario === "chat") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '为什么皮衣退货高？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 3200);
  }

  if (scenario === "advice") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '我现在该改哪里？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 4600);
  }

  if (scenario === "concurrent") {
    await ev(`(() => {
      document.getElementById('input').value = '为什么皮衣退货高？';
      document.getElementById('sendBtn').click(); return 1;
    })()`, 150);                       // 故意不等它回来
    await ev(`document.getElementById('newChatBtn').click()`, 150);
    await ev(`(() => {
      document.getElementById('input').value = '能省多少钱？';
      document.getElementById('sendBtn').click(); return 1;
    })()`, 3000);
    const n2 = await ev(`document.querySelectorAll('#chat .turn').length`, 100);
    await ev(`document.querySelectorAll('#sessList .sess-item')[1].click()`, 500);
    const n1 = await ev(`document.querySelectorAll('#chat .turn').length`, 100);
    console.log("CONCURRENT turns: task2=", n2, " task1=", n1);
  }

  if (scenario === "reload") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '主因是怎么变的？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2600);
    await ev(`location.reload()`, 2600);
  }

  if (scenario === "multi" || scenario === "multiback") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '为什么皮衣退货高？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2600);
    await ev(`document.getElementById('newChatBtn').click()`, 500);
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '能省多少钱？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2600);
    if (scenario === "multiback") {
      await ev(`(() => {
        const b = document.querySelectorAll('#sessList .sess-item');
        if (b.length > 1) b[1].click();
        return 1;
      })()`, 700);
    }
  }

  if (scenario === "staff" || scenario === "staffadd") {
    await ev(`(() => {
      document.getElementById('body').classList.remove('drawer-closed');
      setTimeout(() => {
        const b = document.querySelector("#tabs button[data-tab='staff']");
        if (b) b.click();
      }, 200);
      return 1;
    })()`, 1200);
    if (scenario === "staffadd") {
      await ev(`(() => {
        document.getElementById('stName').value = '郑小北';
        document.getElementById('stRole').value = 'ops';
        document.getElementById('stUser').value = 'zhengxb';
        document.getElementById('stAdd').click();
        return 1;
      })()`, 1600);
    }
  }

  if (scenario === "fin") {
    await ev(`document.querySelector(".rail-btn[data-view='fin']").click()`, 1400);
  }

  if (scenario === "hover" || scenario === "detail") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '主因是怎么变的？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2800);
    // 用 CDP 强制 :hover，比挪鼠标定位更可靠（不依赖坐标与滚动位置）
    await S("DOM.enable");
    await S("CSS.enable");
    const { root } = await S("DOM.getDocument", { depth: -1 });
    const rowSel = scenario === "hover"
      ? ".tbl-clickable .tbl-r:nth-child(3)"
      : ".tbl-clickable .tbl-r:nth-child(5)";
    const { nodeId } = await S("DOM.querySelector", { nodeId: root.nodeId, selector: rowSel });
    if (nodeId) {
      await S("CSS.forcePseudoState", { nodeId, forcedPseudoClasses: ["hover"] });
    }
    if (scenario === "detail") {
      await ev(`(() => {
        const rows = document.querySelectorAll('.tbl-clickable .tbl-r');
        (rows[2] || rows[0]).click();
        return 1;
      })()`, 1100);
    } else {
      await sleep(500);
    }
  }

  if (scenario === "offtopic") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '今天天气怎么样';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2400);
  }

  if (scenario === "probe") {
    // 量三件事：页面是否还能整体滚、回执栏页签是否钉住、回执栏是否独立滚动
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '为什么皮衣退货高？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2600);
    const before = await ev(`(() => {
      const d = document.scrollingElement || document.documentElement;
      const h = document.querySelector('.drawer-head').getBoundingClientRect();
      const r = document.querySelector('.rail').getBoundingClientRect();
      return JSON.stringify({ docScroll: d.scrollTop, docOverflow: d.scrollHeight - d.clientHeight,
                              headTop: Math.round(h.top), railTop: Math.round(r.top) });
    })()`, 200);
    await ev(`(() => { const c = document.getElementById('chat'); c.scrollTop = 1e6; return 1; })()`, 300);
    await ev(`(() => { const b = document.querySelector('.drawer-body'); b.scrollTop = 1e6; return 1; })()`, 300);
    const after = await ev(`(() => {
      const d = document.scrollingElement || document.documentElement;
      const h = document.querySelector('.drawer-head').getBoundingClientRect();
      const r = document.querySelector('.rail').getBoundingClientRect();
      const b = document.querySelector('.drawer-body');
      return JSON.stringify({ docScroll: d.scrollTop, docOverflow: d.scrollHeight - d.clientHeight,
                              headTop: Math.round(h.top), railTop: Math.round(r.top),
                              drawerScrolled: Math.round(b.scrollTop),
                              drawerScrollable: b.scrollHeight > b.clientHeight });
    })()`, 200);
    console.error('BEFORE ' + before);
    console.error('AFTER  ' + after);
  }

  if (scenario === "pin") {
    // 验证输入框固定：滚到对话底部再截图，输入框位置不应变化
    await ev(`(async () => {
      const i = document.getElementById('input');
      i.value = '为什么皮衣退货高？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 2600);
    await ev(`(() => {
      const c = document.getElementById('chat');
      c.scrollTop = c.scrollHeight;
      const r = document.getElementById('composer').getBoundingClientRect();
      return 'composerTop=' + Math.round(r.top) + ' bottom=' + Math.round(r.bottom) + ' vh=' + window.innerHeight;
    })()`, 700);
  }

  if (scenario === "finchart") {
    await ev(`document.querySelector(".rail-btn[data-view='fin']").click()`, 1600);
    await ev(`(() => {
      const img = document.getElementById('chartImg');
      if (img) img.scrollIntoView({block: 'center'});
      return img ? (img.hidden ? 'hidden' : img.naturalWidth + 'x' + img.naturalHeight) : 'noimg';
    })()`, 900);
  }

  if (scenario === "drawer") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '主因是怎么变的？';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 3400);
    await ev(`(() => { const b=document.querySelectorAll('.msg-foot .rc'); if(b.length) b[b.length-1].click(); return 1; })()`, 800);
  }

  if (scenario === "upload") {
    await ev(`(async () => {
      const blob = await fetch('/api/dataset/sample').then(r => r.blob());
      const fd = new FormData();
      fd.append('file', new File([blob], 'reviews_demo.csv', {type:'text/csv'}));
      const r = await fetch('/api/dataset/upload', {method:'POST', body: fd});
      const j = await r.json();
      if (!j.ok) return 'ERR ' + j.error;
      // 直接复用前端上传后的渲染路径
      return 'OK';
    })()`, 400);
    await ev(`(async () => {
      const blob = await fetch('/api/dataset/sample').then(r => r.blob());
      const dt = new DataTransfer();
      dt.items.add(new File([blob], 'reviews_demo.csv', {type:'text/csv'}));
      const inp = document.getElementById('fileInput');
      inp.files = dt.files;
      inp.dispatchEvent(new Event('change', {bubbles:true}));
      return 1;
    })()`, 4200);
  }

  if (scenario === "evtab") {
    await ev(`(() => {
      const i = document.getElementById('input');
      i.value = '看看尺码的差评原文';
      document.getElementById('sendBtn').click();
      return 1;
    })()`, 3200);
    await ev(`document.querySelector('#tabs button[data-tab="ev"]').click()`, 600);
  }

  await sleep(700);
  const shot = await S("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
  fs.writeFileSync(OUT, Buffer.from(shot.data, "base64"));
  console.log("wrote", OUT, fs.statSync(OUT).size);
  await cdp.send("Target.closeTarget", { targetId });
  child.kill();
  process.exit(0);
}

main().catch((e) => { console.error(e); child.kill(); process.exit(1); });
