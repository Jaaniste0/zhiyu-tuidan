"""
检索横评：三档语料 × 五种方案，同时看质量与延迟。

跑法：
    python tools/retrieval_bench.py

为什么要有这个脚本
    上一轮的 retrieval_ab.py 只能用「归因标签一致」当相关性，那是循环论证
    （BM25 与规则引擎共享同一套关键词直觉）。这一版换了一个不循环的标准：
    **指向性召回**——从一条真实差评出发，把它的字删掉三分之一、加一句
    口语前缀，然后要求检索把它找回来。金标准是那条评价本身，与规则无关。
    另外保留「类别召回」（生产形态 query + 标签金标准），用于和历史数字对齐。

三类问题
    E1 指向性   「帮我看看 这件皮衣 穿了一次就 掉毛」→ 找回原句。考的是模糊召回。
    E2 类别      「尺码预期偏差 差评 原因」→ 前 5 条里同原因的比例。考的是分层能力。
    E3 小库      同样两套 query，语料缩到 300 条，单独看质量与延迟。

五种方案
    BM25 / 字符 TF-IDF / RRF（原现役）/ RRF+扩展 / RRF+扩展+精排 / 小库直读

口径说明（别把它当绝对水平）
    1. 数据是仿真集，3,011 条差评只对应 1,556 条不同原文，重复句式会让
       「指向性」偏高——同义句多，找回任意一条同义的也算对。
    2. E2 的标签来自规则引擎，仍有循环成分，只用于横向比较，不用于对外报数。
    3. 延迟是本机 SSD / Windows 上的单线程实测，绝对值不可搬，量级可参考。
"""

from __future__ import annotations

import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ZY_LOG_LEVEL", "WARNING")

import numpy as np  # noqa: E402

from core import classifier, data_loader, industry, rag  # noqa: E402

QUERIES = 60
TOPK = 5
SIZES = (300, 1500, 0)          # 0 = 全部
SEED = 20261211

SCHEMES = [
    # (名字, mode, 扩展, 精排, 只跑单路, BM25 权重)
    ("BM25 单路（原始）",      "hybrid", False, False, "bm25", 1.0),
    ("字符 TF-IDF 单路",      "hybrid", False, False, "dense", 1.0),
    ("双路 RRF（原现役）",     "hybrid", False, False, None,   1.0),
    ("BM25 + 扩展（单路）",    "hybrid", True,  False, "bm25", 1.0),
    ("RRF + 扩展",           "hybrid", True,  False, None,   1.0),
    ("RRF + 扩展 + 精排",     "hybrid", True,  True,  None,   1.0),
    ("加权 RRF 1.5 + 扩展 + 精排", "hybrid", True, True, None, 1.5),
    ("加权 RRF 2.0 + 扩展 + 精排", "hybrid", True, True, None, 2.0),
    ("小库直读（scan）",       "scan",   False, False, None,   1.0),
]


def _degrade(text: str, rnd: random.Random, drop: float = 0.33) -> str:
    """把原句删掉约三分之一，模拟「用户记不全原话」。保留一个连续片段，别删成乱码。"""
    chars = list(text)
    keep = max(3, int(len(chars) * (1 - drop)))
    start = rnd.randint(0, max(0, len(chars) - keep))
    piece = "".join(chars[start:start + keep])
    prefix = rnd.choice(["帮我看看 ", "有没有 ", "找一下 ", "我记得有句 "])
    return prefix + piece


def build_queries(df, labels, corpus_size: int) -> list:
    rnd = random.Random(SEED)
    idxs = list(range(len(df)))
    rnd.shuffle(idxs)

    exact = []
    for i in idxs[:QUERIES]:
        text = str(df.iloc[i]["review"])
        exact.append((_degrade(text, rnd), text))

    cat = []
    for code in classifier.REASON_ORDER:
        name = classifier.REASON_DEFS[code]["name"]
        cat.append((f"{name} 差评 原因", code))
        cat.append((f"{name}", code))
    for pname in df["product_name"].dropna().unique()[:3]:
        for code in ("SIZE", "COLOR", "SHED"):
            if code in classifier.REASON_DEFS:
                cat.append((f"{pname} {classifier.REASON_DEFS[code]['name']}", code))
    return exact, cat


def _run(retr, q, label, mode, expand, rerank, only, w_sparse=1.0, topk=TOPK):
    retr.mode = mode
    retr.opt_expand = expand
    retr.opt_rerank = rerank
    retr.opt_w_sparse = w_sparse
    if only == "bm25":
        return _single(retr, q, label, "bm25", topk, expand)
    if only == "dense":
        return _single(retr, q, label, "dense", topk, expand)
    return retr._search(q, topk=topk, label=label)


def _single(retr, q, label, which, topk, expand=False):
    """单路：直接按一路的分数取前 k，复用同一套过滤与去重规则。"""
    if which == "bm25":
        terms = retr._expand(label) if (expand and label) else []
        if terms:
            base = set(rag._query_terms(q))
            w = {}
            for word in terms:
                for tok in rag._tokens(word):
                    if tok not in base and len(tok) >= 2:
                        w[tok] = rag.EXPAND_WEIGHT
            sc = retr._bm25(q + " " + " ".join(terms), w)
        else:
            sc = retr._bm25(q)
    else:
        retr.ensure_dense(timeout=90)
        sc = retr._dense(q)
    if label:
        sc = np.where((retr.df["归因"] == label).to_numpy(), sc, -1e9)
    order = [int(i) for i in np.argsort(-sc) if sc[i] > 0][:topk * 3]
    out, seen = [], set()
    for i in order:
        text = retr.df.iloc[i]["review"]
        if text in seen:
            continue
        seen.add(text)
        out.append({"review": text, "order_id": retr.df.iloc[i]["order_id"]})
        if len(out) >= topk:
            break
    return out


def evaluate(retr, exact_qs, cat_qs, scheme) -> dict:
    name, mode, expand, rerank, only, w_sparse = scheme
    labels = retr.df["归因"].to_numpy()

    hits5, rr, lat = 0, [], []
    for q, gold in exact_qs:
        t0 = time.perf_counter()
        got = _run(retr, q, None, mode, expand, rerank, only, w_sparse, topk=10)
        lat.append((time.perf_counter() - t0) * 1000)
        texts = [g["review"] for g in got]
        if gold in texts[:TOPK]:
            hits5 += 1
        pos = next((i for i, t in enumerate(texts) if t == gold), None)
        rr.append(1.0 / (pos + 1) if pos is not None else 0.0)

    purity, miss = [], 0
    for q, want in cat_qs:
        t0 = time.perf_counter()
        got = _run(retr, q, want, mode, expand, rerank, only, w_sparse, topk=TOPK)
        lat.append((time.perf_counter() - t0) * 1000)
        # 直接用返回里的 label 字段更稳（_single 没带，就从 df 反查 order_id）
        codes = []
        for g in got:
            if "label" in g:
                codes.append(g["label"])
            else:
                row = retr.df[retr.df["order_id"] == g["order_id"]]
                codes.append(row.iloc[0]["归因"] if len(row) else "?")
        ok = [c == want for c in codes]
        purity.append(sum(ok) / max(1, len(codes)))
        if not any(ok):
            miss += 1

    lat_sorted = sorted(lat)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    return {
        "name": name,
        "recall5": hits5 / max(1, len(exact_qs)) * 100,
        "mrr": float(np.mean(rr)) if rr else 0.0,
        "purity": float(np.mean(purity)) * 100 if purity else 0.0,
        "miss": miss,
        "p50": p50,
        "max": max(lat) if lat else 0.0,
    }


def main():
    industry.activate("apparel")
    full = data_loader.build_dataset()["df"]
    print(f"  源语料 {len(full)} 行 · 差评 {int(full['is_return'].sum())} 行 · "
          f"query {QUERIES} 条 + 类别 {len(classifier.REASON_ORDER) * 2 + 9} 条\n")

    for size in SIZES:
        rets = full[full["is_return"]].reset_index(drop=True)
        if size and size < len(rets):
            df = rets.sample(size, random_state=SEED).reset_index(drop=True)
        else:
            df = full

        t0 = time.perf_counter()
        retr = rag.build(df)
        build_ms = (time.perf_counter() - t0) * 1000
        retr.ensure_dense(timeout=120)
        exact_qs, cat_qs = build_queries(retr.df, retr.df["归因"].to_numpy(), retr.n)

        tag = "全部" if not size else f"{size}"
        print(f"── 语料 {retr.n} 条（{tag}）· 建索引 {build_ms:.0f} ms · "
              f"词表 {len(retr._idf)} · 稠密 {retr.dense_ms} ms")
        print(f"   {'方案':<22}{'指向 Recall@5':>14}{'指向 MRR':>10}"
              f"{'类别纯度@5':>12}{'全落空':>8}{'P50 ms':>9}{'最慢 ms':>9}")
        print("   " + "-" * 86)
        for scheme in SCHEMES:
            r = evaluate(retr, exact_qs, cat_qs, scheme)
            print(f"   {r['name']:<22}{r['recall5']:>13.1f}%{r['mrr']:>10.3f}"
                  f"{r['purity']:>11.1f}%{r['miss']:>6}/{len(cat_qs)}"
                  f"{r['p50']:>9.2f}{r['max']:>9.1f}")
        print()

    print("  读表提醒：")
    print("   · 指向 Recall@5 是「删掉三分之一后还能把它找回来」，重复句式会抬高这个数。")
    print("   · 类别纯度依赖规则标签，含循环成分，只看方案间相对高低，别当对外指标。")
    print("   · scan 只在小库上有意义：大库全量扫描的延迟会线性爆掉，表里照实列出来。\n")


if __name__ == "__main__":
    main()
