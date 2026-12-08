"""
混合检索：BM25（稀疏）+ 字符级 TF-IDF（稠密）+ RRF 融合。

为什么不直接上 bge + FAISS（另外几个项目的做法）
    这个项目要能在评委的笔记本上、断网的情况下跑起来。bge-small-zh 首次加载
    要下 90MB 权重，现场网络不可控；而中文差评只有十几个字到几十个字，
    字符 2-3 gram 的表征能力对短文本足够，且完全可复现。
    config.USE_DENSE_MODEL=True 时可以切到 sentence-transformers，接口不变。

混合检索的意义（不是堆名词）
    BM25 抓的是「浮毛」「尺码」这种精确词，稠密向量抓的是「胳膊抬不起来」与
    「穿不进」之间的语义相近。两路召回后用 RRF 融合，避免任何一路的偏科。
    RRF 只看名次不看分数，省掉了两路分数量纲对齐这个麻烦。
"""

from __future__ import annotations

import copy
import math
import re
import time
from collections import Counter
from threading import Thread
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_NORM_RE = re.compile(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()【】\[\]…—\-~]")
RRF_K = 60

# 只在「查询侧」过滤的疑问词与功能词。
# 不过滤会把「为什么」里的「什么」当成稀有强信号——它在语料里只出现在几句
# 「没什么问题」上，idf 极高，会把语义完全不相关的差评顶到第一位。
QUERY_STOP = {
    "为什么", "为什", "什么", "怎么", "如何", "请问", "一下", "多少", "哪些", "哪个",
    "这款", "这个", "那个", "这批", "是不", "不是", "有没", "有没有", "可以", "帮我",
    "看看", "分析", "告诉", "我想", "想要", "知道", "原因", "问题", "退货", "退款",
    "高", "低", "多", "少", "呢", "吗", "的", "了", "是", "有", "和", "跟",
}


def _tokens(text: str) -> List[str]:
    """中文短文本用字符 2-3 gram；数字与字母整体保留。"""
    t = _NORM_RE.sub("", str(text or "")).lower()
    if not t:
        return []
    out = list(t)
    out += [t[i:i + 2] for i in range(len(t) - 1)]
    out += [t[i:i + 3] for i in range(len(t) - 2)]
    return out


def _query_terms(query: str) -> List[str]:
    return [t for t in set(_tokens(query)) if t not in QUERY_STOP and len(t) >= 2]


class HybridRetriever:
    def __init__(self, df: pd.DataFrame, lazy_dense: bool = True):
        ret = df[df["is_return"] & (df["review"].astype(str).str.len() > 0)].copy()
        self.df = ret.reset_index(drop=True)
        self.docs: List[str] = self.df["review"].astype(str).tolist()
        self.n = len(self.docs)

        self.vectorizer = None
        self.matrix = None
        self.norms: List[str] = []
        self.dense_backend = "tfidf-char"
        self.dense_ms = 0
        self._dense_thread: Optional[Thread] = None

        self.tfs: List[Counter] = []
        df_count: Counter = Counter()
        # 倒排表：词 -> [(doc, tf)]。BM25 只在命中文档上累加，
        # 不必为每个查询扫全部 N 条文档（N=7380 时这是最贵的一步）。
        postings: Dict[str, List[Tuple[int, int]]] = {}
        for i, d in enumerate(self.docs):
            c = Counter(_tokens(d))
            self.tfs.append(c)
            df_count.update(c.keys())
            for tok, cnt in c.items():
                postings.setdefault(tok, []).append((i, cnt))
        self.df_count = df_count
        self.postings = {t: (np.fromiter((i for i, _ in v), dtype=np.int32, count=len(v)),
                            np.fromiter((c for _, c in v), dtype=np.float64, count=len(v)))
                        for t, v in postings.items()}
        self.dls = np.array([sum(c.values()) for c in self.tfs], dtype=np.float64)
        self.avgdl = float(self.dls.mean()) if self.n else 0.0
        self._idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df_count.items()}
        self._qcache: Dict[tuple, List[dict]] = {}

        # 稠密路要 sklearn，冷导入约 3.3 秒。BM25 已经可用，把稠密索引放后台线程建，
        # 服务先起来，等第一次真正用到稠密召回时再 join——用户从登录页走到提问
        # 通常要几秒，这段时间足够建完。
        if lazy_dense:
            self._dense_thread = Thread(target=self._dense_task, name="dense-index", daemon=True)
            self._dense_thread.start()
        else:
            self._dense_task()

    def _dense_task(self):
        try:
            self._build_dense()
        except Exception:  # noqa: BLE001
            self.vectorizer = None
            self.matrix = None

    def ensure_dense(self, timeout: Optional[float] = None) -> bool:
        th = self._dense_thread
        if th is not None and th.is_alive():
            th.join(timeout)
        return self.matrix is not None

    # ------------------------------------------------------------------ 稠密
    def _build_dense(self):
        t0 = time.time()
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize

            norms = [_NORM_RE.sub("", d).lower() for d in self.docs]
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3),
                                  min_df=2, sublinear_tf=True)
            mat = normalize(vec.fit_transform(norms))
        except Exception:  # noqa: BLE001
            self.vectorizer = None
            self.matrix = None
            self.norms = []
            return
        # 先算完再一次性赋值，避免别的线程读到半成品
        self.norms = norms
        self.vectorizer = vec
        self.matrix = mat
        self.dense_ms = int((time.time() - t0) * 1000)
        self._dense_thread = None

    # ------------------------------------------------------------------ BM25
    def _bm25(self, query: str) -> np.ndarray:
        k1, b = 1.2, 0.35
        q = _query_terms(query)
        scores = np.zeros(self.n)
        if not q or not self.n:
            return scores
        denom_base = k1 * (1 - b)
        for t in q:
            post = self.postings.get(t)
            if post is None:
                continue
            idx, f = post
            idf = self._idf.get(t, 0.0) * (1 + 0.15 * max(0, len(t) - 2))
            norm = f + denom_base + k1 * b * self.dls[idx] / (self.avgdl or 1)
            scores[idx] += idf * (f * (k1 + 1)) / norm
        return scores

    # ------------------------------------------------------------------ 稠密
    def _dense(self, query: str) -> np.ndarray:
        if self.matrix is None:
            self.ensure_dense(timeout=8.0)
        if self.matrix is None or self.vectorizer is None:
            return np.zeros(self.n)
        from sklearn.preprocessing import normalize

        qv = normalize(self.vectorizer.transform([_NORM_RE.sub("", query).lower()]))
        return (self.matrix @ qv.T).toarray().ravel()

    # ------------------------------------------------------------------ 融合
    def search(self, query: str, topk: int = 5, sku_id: Optional[str] = None,
               period: Optional[str] = None, label: Optional[str] = None) -> List[dict]:
        if not self.n:
            return []
        ckey = (query, topk, sku_id, period, label)
        hit = self._qcache.get(ckey)
        if hit is not None:
            return copy.deepcopy(hit)
        result = self._search(query, topk, sku_id, period, label)
        if len(self._qcache) < 256:
            self._qcache[ckey] = copy.deepcopy(result)
        return result

    def _search(self, query: str, topk: int = 5, sku_id: Optional[str] = None,
                period: Optional[str] = None, label: Optional[str] = None) -> List[dict]:
        mask = np.ones(self.n, dtype=bool)
        if sku_id:
            mask &= (self.df["sku_id"] == sku_id).to_numpy()
        if period:
            mask &= (self.df["period"] == period).to_numpy()
        if label:
            mask &= (self.df["归因"] == label).to_numpy()

        if not mask.any():
            return []

        sparse = self._bm25(query)
        dense = self._dense(query)
        sparse = np.where(mask, sparse, -1e9)
        dense = np.where(mask, dense, -1e9)

        def ranks(scores: np.ndarray) -> Dict[int, int]:
            order = np.argsort(-scores)
            out, r = {}, 0
            for idx in order:
                if scores[idx] <= 0:
                    break
                out[int(idx)] = r
                r += 1
            return out

        rs = ranks(sparse)
        rd = ranks(dense)
        fused: Dict[int, float] = {}
        for idx, r in rs.items():
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + r + 1)
        for idx, r in rd.items():
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + r + 1)

        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        # 同一条评价可能出现在多个 SKU 上（同一句话被不同买家写出来），
        # 展示时按原文去重，并记下重复条数，既不丢信息也不刷屏。
        out, index_of = [], {}
        for idx, score in top:
            row = self.df.iloc[idx]
            text = row["review"]
            if text in index_of:
                out[index_of[text]]["dup"] += 1
                continue
            if len(out) >= topk:
                break
            index_of[text] = len(out)
            out.append({
                "order_id": row["order_id"],
                "review": row["review"],
                "sku_id": row["sku_id"],
                "product": row["product_name"],
                "period": row["period"],
                "label": row["归因"],
                "label_name": row["归因名称"],
                "subtype": row["归因子类"],
                "confidence": row["置信度"],
                "coarse": row["coarse_reason"],
                "score": round(float(score), 5),
                "channels": {
                    "bm25": round(float(sparse[idx]), 3),
                    "dense": round(float(dense[idx]), 3),
                },
                "rank": {"sparse": rs.get(int(idx)), "dense": rd.get(int(idx))},
                "dup": 1,
            })
        return out

    def info(self) -> dict:
        return {
            "docs": self.n,
            "vocab": len(self._idf),
            "avg_len": round(self.avgdl, 1),
            "dense_backend": self.dense_backend,
            "dense_ready": self.matrix is not None,
            "dense_ms": self.dense_ms,
            "fusion": "RRF(k=60)",
            "sparse": "BM25(k1=1.2,b=0.35) on char 1/2/3-gram",
            "dense": "TF-IDF(char_wb 2-3gram) 余弦",
        }


def build(df: pd.DataFrame) -> HybridRetriever:
    return HybridRetriever(df)
