"""
检索消融：现役配置的每一路、每一步各值多少，是留是删由这张表决定。

    python tools/retrieval_ablation.py

为什么要有这个脚本
    「混合检索」这个词听起来比单路高级，但高级不高级要看它挣不挣钱。
    这个脚本把三档语料上六个配置放在同一批 query 上跑，回答四个问题：
      1. 稠密路该不该留？（去掉它，质量变多少、延迟变多少）
      2. 精排该不该留？
      3. 产品名一致加分（元数据信号，不是字面）有没有用？
      4. 短 query 跳过精排有没有用？

    结论（2026-12-11 实测）：
      · 稠密路：质量在噪声内（R@5 ±1 条 / 60 条，MRR 略升），单次检索快 2.9 倍
        → 默认关掉（ZY_RAG_DENSE=1 可开回），代码留着给「换语义向量」那天。
      · 精排：MRR +0.033 / +0.008 / +0.017，三档都为正 → 留。
      · 产品名加分：六个数字一个没动 → 不留，纯属自我安慰。
      · 短 query 跳过精排：一动不动 → 不留，多一个分支只是多一个 bug 面。

口径
    与 retrieval_bench.py 一致：指向性召回（删三分之一字 + 口语前缀）+ 类别纯度，
    top-5、原文去重。延迟是本机单线程实测，只看量级。
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ZY_LOG_LEVEL", "WARNING")

import numpy as np  # noqa: E402

from core import data_loader, industry, rag  # noqa: E402
import tools.retrieval_bench as bench  # noqa: E402

TOP = 5
RRF_K = rag.RRF_K
PRODUCT_BOOST = 1.15

NAMES = set()


def _order(retr, q, label, use_dense, use_rerank, boost=False, short_skip=False):
    """按 _search 的顺序算一遍，通道与后处理可开关。"""
    grams = retr._qgrams(q)
    mask = np.ones(retr.n, dtype=bool)
    if label:
        mask &= (retr.df["归因"] == label).to_numpy()

    terms = retr._expand(label) or []
    if terms:
        base = set(rag._query_terms(q))
        w = {}
        for word in terms:
            for tok in rag._tokens(word):
                if tok not in base and len(tok) >= 2:
                    w[tok] = rag.EXPAND_WEIGHT
        sparse = retr._bm25(q + " " + " ".join(terms), w)
    else:
        sparse = retr._bm25(q)
    sparse = np.where(mask, sparse, -1e9)
    dense = np.where(mask, retr._dense(q), -1e9) if use_dense else np.zeros(retr.n)

    def ranks(sc):
        order = np.argsort(-sc)
        out, r = {}, 0
        for i in order:
            if sc[i] <= 0:
                break
            out[int(i)] = r
            r += 1
        return out

    rs, rd = ranks(sparse), ranks(dense)
    fused = {}
    for i, r in rs.items():
        fused[i] = fused.get(i, 0.0) + retr.opt_w_sparse / (RRF_K + r + 1)
    if use_dense:
        for i, r in rd.items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)

    if boost:
        nq = rag._NORM_RE.sub("", q).lower()
        want = {n for n in NAMES if n in nq}
        if want:
            for i in list(fused):
                if rag._NORM_RE.sub("", str(retr.df.iloc[i]["product_name"])).lower() in want:
                    fused[i] *= PRODUCT_BOOST

    if use_rerank and not (short_skip and len(grams) < 3):
        fused = retr._rerank(fused, grams)
    return [i for i, _ in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)]


def _top_texts(retr, idxs, n=TOP):
    out, seen = [], set()
    for i in idxs:
        t = retr.df.iloc[i]["review"]
        if t in seen:
            continue
        seen.add(t)
        out.append((i, t))
        if len(out) >= n:
            break
    return out


def run(retr, exact_qs, cat_qs, cfg):
    lat, hits, rr = [], 0, []
    for q, gold in exact_qs:
        t0 = time.perf_counter()
        idxs = _order(retr, q, None, *cfg)
        lat.append((time.perf_counter() - t0) * 1000)
        texts = [t for _, t in _top_texts(retr, idxs)]
        if gold in texts:
            hits += 1
        pos = next((i for i, t in enumerate(texts) if t == gold), None)
        rr.append(1.0 / (pos + 1) if pos is not None else 0.0)

    purity = []
    for q, want in cat_qs:
        idxs = _order(retr, q, want, *cfg)
        codes = [retr.df.iloc[i]["归因"] for i, _ in _top_texts(retr, idxs)]
        purity.append(sum(1 for c in codes if c == want) / max(1, len(codes)))

    lat.sort()
    return (hits / len(exact_qs) * 100, float(np.mean(rr)),
            float(np.mean(purity)) * 100, lat[len(lat) // 2])


CONFIGS = [
    ("双路 + 扩展 + 精排（旧默认）", (True, True, False, False)),
    ("单路 + 扩展 + 精排（现默认）", (False, True, False, False)),
    ("双路 + 扩展（去精排）", (True, False, False, False)),
    ("单路 + 扩展（去精排）", (False, False, False, False)),
    ("双路 + 扩展 + 精排 + 产品名加分", (True, True, True, False)),
    ("双路 + 扩展 + 精排 + 短query跳过", (True, True, False, True)),
]


def main():
    industry.activate("apparel")
    full = data_loader.build_dataset()["df"]
    global NAMES
    NAMES = {rag._NORM_RE.sub("", str(n)).lower() for n in full["product_name"].dropna().unique()}
    NAMES = {n for n in NAMES if len(n) >= 2}

    for size in (300, 1500, 0):
        rets = full[full["is_return"]].reset_index(drop=True)
        df = rets.sample(size, random_state=bench.SEED).reset_index(drop=True) if size else full
        retr = rag.build(df)
        retr.enable_dense()          # 消融要比「有稠密」那几档，先把索引建好
        exact_qs, cat_qs = bench.build_queries(retr.df, retr.df["归因"].to_numpy(), retr.n)

        print(f"\n── 语料 {retr.n} 条 · {len(exact_qs)} 指向 + {len(cat_qs)} 类别")
        print(f"   {'配置':<34}{'R@5':>8}{'MRR':>8}{'纯度':>8}{'P50':>8}")
        print("   " + "-" * 66)
        for name, cfg in CONFIGS:
            r5, mrr, pur, p50 = run(retr, exact_qs, cat_qs, cfg)
            print(f"   {name:<34}{r5:>7.1f}%{mrr:>8.3f}{pur:>7.1f}%{p50:>7.2f}")

    print()
    print("  读表提醒：")
    print("   · R@5 每档只有 60 条 query，±1 条 = ±1.7 pt，1.5 那一格的摆动不算差别。")
    print("   · P50 是单次检索，不是问答整轮；稠密路的开销就藏在这一次 matrix @ vector 里。")
    print("   · 「产品名加分」六个数字全不动，说明命中的候选本来就同产品，这是负结果。\n")


if __name__ == "__main__":
    main()
