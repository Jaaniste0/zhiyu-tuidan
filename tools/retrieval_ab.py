"""
检索方案横评：单路 BM25 / 单路稠密 / 双路 RRF / 双路加权。

跑法：
    python tools/retrieval_ab.py

为什么要有这个脚本
    README 与 core/rag.py 的注释里写了「双路 RRF 没有跑赢 BM25 单路」这个反直觉的
    结论。结论写在文档里，就必须有东西能复现它，否则和拍脑袋没区别。

相关性怎么判（这是这个实验最弱的一环，先说清楚）
    没有人工标注的相关性，只有 data/_ground_truth.csv 的归因标签。于是把
    「检索结果里与该 query 目标类同归因的比例」当相关性判断，指标是：
        同类占比@5  前 5 条里属于目标原因的比例
        MRR         第一条同类结果名次的倒数
    这个口径有两个已知偏差，读数字时得扣掉：
        1. 标签本身是规则算出来的，不是人标的 —— 有循环论证的成分；
           BM25 与规则引擎共享同一套关键词直觉，天然占便宜。
        2. 同一类不代表语义相关。九类原因里「尺码」有 1,066 条，
           它们彼此之间未必比跨类更相近。
    所以这张表适合比较「同一口径下谁更好一点」，不适合当绝对水平。

query 用的是生产里真实会发出去的那几种形态（见 core/agent.py 的检索调用），
不是自己编的漂亮问句 —— 编问句容易编出对某一方有利的样本。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ZY_LOG_LEVEL", "WARNING")

import numpy as np  # noqa: E402

from core import classifier, data_loader, rag  # noqa: E402

TOPK = 5
RRF_K = 60


def build_queries() -> list:
    """生产形态的 query：类别名、「类别名 差评 原因」、类目+类别名。"""
    qs = []
    for code in classifier.REASON_ORDER:
        name = classifier.REASON_DEFS[code]["name"]
        qs.append((name, code))
        qs.append((f"{name} 差评 原因", code))
    for cat in ("皮衣", "四件套", "毛毯"):
        for code in ("SIZE", "COLOR", "SHED"):
            qs.append((f"{cat} {classifier.REASON_DEFS[code]['name']}", code))
    return qs


def _top_idx(scores: np.ndarray, k: int = TOPK) -> list:
    out = []
    for i in np.argsort(-scores):
        if scores[i] <= 0:
            break
        out.append(int(i))
        if len(out) >= k:
            break
    return out


def _rank_map(scores: np.ndarray, cap: int = 400) -> dict:
    order = np.argsort(-scores)[:cap]
    return {int(i): r for r, i in enumerate(order) if scores[i] > 0}


def wrrf(sparse: np.ndarray, dense: np.ndarray,
         w_sparse: float = 1.0, k: int = RRF_K) -> dict:
    """加权 RRF。w_sparse=1 就是现役配置。"""
    fused = {}
    for src, w in ((sparse, w_sparse), (dense, 1.0)):
        for i, r in _rank_map(src).items():
            fused[i] = fused.get(i, 0.0) + w / (k + r + 1)
    return fused


def _norm(x: np.ndarray) -> np.ndarray:
    m = float(x.max())
    return x / m if m > 0 else x


def _pick(sc, k: int = TOPK) -> list:
    if isinstance(sc, dict):
        return [i for i, _ in sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:k]]
    return _top_idx(sc, k)


def evaluate(retr, queries, labels, pick) -> tuple:
    purity, mrr, miss = [], [], 0
    for q, want in queries:
        spare = _bm25_cached(retr, q)
        dense = retr._dense(q)
        top = _pick(pick(spare, dense))
        hit = [labels[i] == want for i in top]
        purity.append(sum(hit) / max(1, len(top)))
        first = next((j for j, h in enumerate(hit) if h), None)
        if first is None:
            miss += 1
            mrr.append(0.0)
        else:
            mrr.append(1.0 / (first + 1))
    return float(np.mean(purity) * 100), float(np.mean(mrr)), miss


_BM25_CACHE: dict = {}


def _bm25_cached(retr, q: str) -> np.ndarray:
    hit = _BM25_CACHE.get(q)
    if hit is None:
        hit = retr._bm25(q)
        _BM25_CACHE[q] = hit
    return hit


def main():
    ds = data_loader.build_dataset()
    retr = rag.build(ds["df"])
    retr.ensure_dense(timeout=90)
    labels = retr.df["归因"].to_numpy()
    queries = build_queries()
    print(f"  语料 {retr.n} 条 · 词表 {len(retr._idf)} · 稠密索引 {retr.dense_ms} ms · "
          f"query {len(queries)} 条")

    print(f"\n  {'方案':<30}{'同类占比@5':>11}{'MRR':>8}{'前5全落空':>10}")
    print("  " + "-" * 60)
    schemes = [
        ("BM25 单路", lambda s, d: s),
        ("字符 TF-IDF 单路", lambda s, d: d),
        (f"双路 RRF (k={RRF_K})", wrrf),
        ("双路分数归一 0.5/0.5", lambda s, d: 0.5 * _norm(s) + 0.5 * _norm(d)),
        ("双路取 max（并集）", lambda s, d: np.maximum(_norm(s), _norm(d))),
    ]
    for name, fn in schemes:
        p, m, miss = evaluate(retr, queries, labels, fn)
        print(f"  {name:<30}{p:>10.1f}%{m:>8.3f}{miss:>7}/{len(queries)}")

    # 互补性：两路各自能不能单独找到同类结果
    both = only_s = only_d = none = 0
    for q, want in queries:
        hs = any(labels[i] == want for i in _top_idx(_bm25_cached(retr, q)))
        hd = any(labels[i] == want for i in _top_idx(retr._dense(q)))
        if hs and hd:
            both += 1
        elif hs:
            only_s += 1
        elif hd:
            only_d += 1
        else:
            none += 1
    print(f"\n  两路互补性：都命中 {both} · 只有 BM25 命中 {only_s} · "
          f"只有稠密命中 {only_d} · 都没命中 {none}")
    print(f"  → 互补命中 {only_s + only_d}/{len(queries)}，两路冗余度高，"
          f"融合的收益上限就在这儿")

    print(f"\n  扫参（看单调性，不非单调就说明还在噪声里）：")
    print(f"  {'BM25 权重':<14}{'同类占比@5':>11}{'MRR':>8}")
    print("  " + "-" * 34)
    for w in (1.0, 1.5, 2.0, 3.0, 5.0):
        p, m, _ = evaluate(retr, queries, labels, lambda s, d, ww=w: wrrf(s, d, ww))
        print(f"  {w:<14.1f}{p:>10.1f}%{m:>8.3f}")
    print(f"\n  {'k（越小越看重头部）':<18}{'MRR':>8}")
    for k in (10, 30, 60, 120):
        _, m, _ = evaluate(retr, queries, labels, lambda s, d, kk=k: wrrf(s, d, 1.0, kk))
        print(f"  k={k:<16}{m:>8.3f}")
    print("\n  注：27 条 query 上，上述差异大半在噪声里（一条 query 换位次就能让 MRR 动 0.02）。")
    print("      要据此调参，先把 query 集扩到几百条并做人工相关性标注。\n")


if __name__ == "__main__":
    main()
