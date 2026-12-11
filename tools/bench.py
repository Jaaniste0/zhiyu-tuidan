"""
性能基准。改优化前后各跑一次，只认这里的数字。

    python tools/bench.py          # 全部
    python tools/bench.py quick    # 跳过上传与出图

测的是「应用内部耗时」（Flask test client，不走网络），因此不含 DNS/TLS/浏览器
渲染，纯粹反映服务端处理成本。SSE 首块延迟按「第一个 chunk 到达时间」计。
"""

from __future__ import annotations

import io
import os
import statistics
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

# 跑基准时把请求日志压到 WARNING：否则每个请求一行，把结果表冲得没法看。
os.environ.setdefault("ZY_LOG_LEVEL", "WARNING")

# 润色层默认关掉。基准测的是「规则引擎 + 检索」的真实成本，那是毫秒级的确定性
# 工作量；把一次 1.3-1.9 秒的模型往返混进「整轮计算」，数字只会随网络抖动，
# 不再反映代码改动的效果。要看含润色的时序：python tools/bench.py --llm
if "--llm" not in sys.argv:
    os.environ["LLM_ON"] = "0"


def ms(sec: float) -> str:
    return f"{sec * 1000:7.1f} ms"


def med(fn, n=8, skip=3) -> float:
    rows = []
    for i in range(n):
        t = time.perf_counter()
        fn()
        rows.append(time.perf_counter() - t)
    return statistics.median(rows[skip:] if len(rows) > skip else rows)


def bench_app(quick: bool = False):
    t0 = time.perf_counter()
    import app as m
    t_import = time.perf_counter() - t0

    t0 = time.perf_counter()
    m.STATE.ensure()
    t_boot = time.perf_counter() - t0

    # 装载完会起两个后台线程（matplotlib 冷导入、稠密索引），它们跟请求抢 GIL。
    # 不等它们结束就开测，第一个提问会被算成几十上百毫秒甚至 1.6 s——那不是代码
    # 变慢了，是预热还没做完。基准只认稳态成本，所以这里先把两件事等过去。
    t0 = time.perf_counter()
    m._warm_ready.wait(timeout=30)
    t_warm = time.perf_counter() - t0

    c = m.app.test_client()
    c.post("/api/login", json={"username": "laoban", "password": "123456", "role": "owner"})

    print("=" * 66)
    print("服务端耗时（test client，不含网络）")
    print("=" * 66)
    print(f"  模块导入（含 pandas）      {ms(t_import)}")
    print(f"  首次装载 + 稀疏索引        {ms(t_boot)}   "
          f"解析 {m.STATE.load_ms.get('parse')} ms / BM25 {m.STATE.load_ms.get('index')} ms")
    if not quick:
        # 稠密路默认关（消融没让它挣到工钱）。这里只在真的开着时才计时，
        # 否则「装上开店」那一行会替一个不存在的开销报数。
        if m.STATE.retriever.opt_dense:
            t = time.perf_counter()
            m.STATE.retriever.enable_dense()
            print(f"  稠密索引（后台线程）      {ms(time.perf_counter() - t)}   "
                  f"实际 {m.STATE.retriever.dense_ms} ms（含 sklearn 冷导入）")
        else:
            print("  稠密索引                  默认关（单路 BM25；ZY_RAG_DENSE=1 才建）")
    print(f"  后台预热（出图中文字体）  {ms(t_warm)}   等它结束再计时，否则与请求抢 GIL")
    print()

    print(f"  {'接口':<26}{'首次':>11}{'稳态中位数':>13}")
    print("  " + "-" * 50)

    def row(label, path, method="GET", **kw):
        t = time.perf_counter()
        getattr(c, method.lower())(path, **kw)
        first = time.perf_counter() - t
        rest = med(lambda: getattr(c, method.lower())(path, **kw))
        print(f"  {label:<26}{ms(first):>11}{ms(rest):>13}")
        return first, rest

    row("/api/state", "/api/state")
    row("/api/finance (delta=5)", "/api/finance", "POST", json={"delta_pt": 5.0})
    row("/api/period/P3", "/api/period/P3")
    if not quick:
        row("/api/chart/attribution.png", "/api/chart/attribution.png")
        row("/api/chart/finance.png", "/api/chart/finance.png")

    print()
    print(f"  {'提问':<18}{'意图':<9}{'整轮计算':>11}{'SSE首块':>11}{'SSE完成':>11}")
    print("  " + "-" * 60)
    cases = [("为什么皮衣退货高？", "why"), ("能省多少钱？", "finance"),
             ("主因是怎么变的？", "compare"), ("看看尺码的差评原文", "evidence")]
    for q, want in cases:
        # 整轮计算取稳态中位数：单发一次会被 GC 或缓存淘汰撞出 80 ms 的毛刺，
        # 与接口那几行用同一套口径，才谈得上互相比较。
        r = c.post("/api/chat", json={"q": q, "stream": False})
        intent = (r.get_json() or {}).get("data", {}).get("intent", want)
        total_json = med(lambda: c.post("/api/chat", json={"q": q, "stream": False}),
                         n=11, skip=4)

        t = time.perf_counter()
        resp = c.post("/api/chat", json={"q": q, "stream": True})
        it = iter(resp.response)
        next(it)
        t_first = time.perf_counter() - t
        for _ in it:
            pass
        t_all = time.perf_counter() - t
        print(f"  {q:<18}{intent:<9}{ms(total_json):>12}{ms(t_first):>11}{ms(t_all):>11}")

    if quick:
        return

    # ---- 上传 xlsx：商家最常见的表格形态
    print()
    print("  " + "-" * 60)
    df = m.STATE.df
    small = df.head(1200)
    buf = io.BytesIO()
    small.to_excel(buf, index=False, engine="openpyxl")
    blob = buf.getvalue()
    t = time.perf_counter()
    r = c.post("/api/dataset/upload",
               data={"file": (io.BytesIO(blob), "shop_export.xlsx")},
               content_type="multipart/form-data")
    dt = time.perf_counter() - t
    ok = (r.get_json() or {}).get("ok")
    print(f"  上传 xlsx（{len(small)} 行 / {len(blob)//1024} KB）：{ms(dt)}  ok={ok}")
    t = time.perf_counter()
    c.post("/api/dataset/reset")
    print(f"  重置回演示集：{ms(time.perf_counter() - t)}")


if __name__ == "__main__":
    bench_app(quick="quick" in sys.argv[1:])
