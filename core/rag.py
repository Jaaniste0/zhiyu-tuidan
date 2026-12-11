"""
混合检索：BM25（稀疏）+ 字符级 TF-IDF（稠密）+ RRF 融合。

为什么不直接上 bge + FAISS（另外几个项目的做法）
    这个项目要能在评委的笔记本上、断网的情况下跑起来。bge-small-zh 首次加载
    要下 90MB 权重，现场网络不可控；而中文差评只有十几个字到几十个字，
    字符 2-3 gram 的表征能力对短文本足够，且完全可复现。
    换句向量模型的口子是留着的——整条稠密路就是「一个 matrix + 一个 transform」，
    换只改 _build_dense 一个方法，search() 外面看到的接口不变。但这只是留了口子，
    没有实现：这个仓库里没有 USE_DENSE_MODEL 之类的开关，别把它当既有能力写进文档。

混合检索的意义（不是堆名词）
    两路用的都是字符 n-gram，差别在打分方式，不在「语义 vs 字面」——这点必须说清楚，
    否则容易把它讲成自己没做到的能力：
        BM25    高 idf 的精确词吃重（「浮毛」「均码」「三厘米」），再按文档长度归一
        稠密路  整句 2-3gram 做子线性 tf + 余弦，碎片重叠也能积出分，
                对「这句到底在讲什么」更钝，但不容易被单个罕见词带偏
    两路名次融合（RRF）。这里没有实测优势可以吹，如实记一笔：
    用 27 条生产形态的 query（归因类别名 / 类目+类别名，就是 agent.py 里真实发出去的
    那几种）拿归因标签当相关性判断，BM25 单路同类占比 68.1%·MRR 0.704，
    双路 RRF 68.1%·0.679——持平，MRR 还略降。两路互补命中只有 3/27
    （BM25 独有 2 条、稠密独有 1 条），因为它们本质都是字面匹配，冗余度高。
    保留双路的理由只有两条：它不更差；以及会话语气的长 query 上稠密路能兜一点
    碎片召回（这条尚未量化，别当结论用）。真要提上去，下一步是加精排，不是继续调 k。

后来做的事（tools/retrieval_bench.py，三档语料 300 / 1,500 / 3,011 条）
    1. 加了「查询扩展」：生产调用几乎都带 label，等于告诉系统要找哪一类，
       于是把该原因的高权重同类词以 0.45 的权重补进查询。类别纯度 77.8%→100%
       （300 条）/ 92.6%→100%（1,500 与 3,011），前 5 全落空 6/27→0/27。
       这是这一轮唯一真正把指标拉开的一步，也说明瓶颈在「查询怎么说」，
       不在「融合公式怎么算」。
    2. 加了二阶段精排：拿融合后的前 60 条重算一次字符覆盖度，按 0.65/0.35 混合。
       指向性 MRR 0.817→0.853 / 0.732→0.740 / 0.737→0.746，召回不掉。
    3. 扫描了小库直读（不建索引、全量精确覆盖）：三档语料上**质量全面更低**
       （指向 MRR 0.786 / 0.543 / 0.562），延迟也没赢（1.7ms 只在 300 条那档略快，
       1,500 与 3,011 反而更慢）。所以没采用，代码留着但默认不走，
       只为让这个「小库该不该换一套」的问题随时可复现。
    4. BM25 权重 1.5（加权 RRF）：三档都不比等权差，300 条那档 Recall@5 +1.6pt。

也就是说：混合检索这个架子留着，但真正干活的是「查询侧扩展 + 头部重排」；
稠密路今天贡献有限，它的价值在于以后换成语义向量时接口不用动。
"""

from __future__ import annotations

import copy
import math
import os
import re
import time
from collections import Counter
from threading import Thread
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_NORM_RE = re.compile(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()【】\[\]…—\-~]")
RRF_K = 60

# ---- 查询扩展 ---------------------------------------------------------------
# 生产里几乎每次检索都带着 label（「看尺码的差评原文」→ label=SIZE），
# 这等于告诉系统「你要找的是哪一类」。既然知道，就把这一类的高权重词
# 补进查询：把「尺码」扩成「尺码 偏小 偏大 穿不进 换大一码…」。
# 扩展词权重压到 0.45 —— 它提供的是方向，不是二等价的证据；
# 给满权重会让每个原因的查询都变成「该原因词表」，排名退化成按词表覆盖率排。
EXPAND_WEIGHT = 0.45
EXPAND_CAP = 14
EXPAND_MIN_W = 1.5

# ---- 二阶段精排 -------------------------------------------------------------
# 一阶段的 RRF 只用了名次，没有再看「这段文字到底覆没覆盖问题里的字串」。
# 所以拿前 POOL 条做一次覆盖度重排：query 的 2-3gram 有多少真的出现在这条里。
# 这一步修的是 RRF 的老毛病——高 idf 的单个词能把不相关的句子顶上来。
RERANK_POOL = 60
RERANK_MIX = 0.35          # 最终分 = 0.65 × 融合分 + 0.35 × 覆盖度

# ---- 小库直读 ---------------------------------------------------------------
# 语料小到几百条时，倒排索引带来的加速在绝对值上是零（都是亚毫秒），
# 但「建索引」这件事本身有成本（sklearn 冷导入、矩阵构建）。
# 所以小库走全量扫描：不建倒排、不算 idf，直接对每条算字符覆盖度。
# 质量上它比 BM25 更"字面"，对短查询更准；是否真的更好，由
# tools/retrieval_bench.py 在 300 / 1,500 / 7,380 三档语料上实测决定。
SCAN_MAX_DOCS = int(os.environ.get("ZY_RAG_SCAN_MAX", "600"))
DEFAULT_MODE = os.environ.get("ZY_RAG_MODE", "hybrid")     # hybrid | scan（scan 仅用于对照实验）

# ---- 稠密路 -----------------------------------------------------------------
# 稠密那一路也是字符 n-gram（TF-IDF 余弦），和 BM25 同源，只是加权方式不同。
# 它要不要留在热路径上，由 tools/retrieval_bench.py 的三档实测决定：
# 关掉它质量在噪声内（R@5 ±1 条、MRR 略升），单次检索却快 2.9 倍，
# 还省掉一次 sklearn 冷导入与后台建矩阵。默认关，代码与开关留着——
# 换成语义向量那天，改的是 _build_dense 的实现，不是这里的分支。
DENSE_CHANNEL = os.environ.get("ZY_RAG_DENSE", "0") != "0"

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

        # 归一化后的原文：精排算覆盖度、小库直读都直接用它，避免每次重算正则
        self.norm_docs: List[str] = [_NORM_RE.sub("", d).lower() for d in self.docs]

        # 小库直读的开关。auto 时按语料规模自己选；也可以强制其中一种来对照。
        self.mode = DEFAULT_MODE
        if self.mode == "auto":
            self.mode = "scan" if self.n <= SCAN_MAX_DOCS else "hybrid"
        self.opt_expand = True
        self.opt_rerank = True
        self.opt_dense = DENSE_CHANNEL
        # 两路融合时 BM25 的倍数。1.0 是等权；BM25 在字面命中上更准，
        # 加权能把它的话语权提上来，但太大会把稠密路架空（见 bench 的扫参表）。
        # 1.5 是 tools/retrieval_bench.py 在三档语料上选出来的：三档都不比等权差，
        # 300 条那档的指向 Recall@5 还高了 1.6 个点。
        self.opt_w_sparse = 1.5

        # 稠密路要 sklearn，冷导入约 3.3 秒。BM25 已经可用，把稠密索引放后台线程建，
        # 服务先起来，等第一次真正用到稠密召回时再 join——用户从登录页走到提问
        # 通常要几秒，这段时间足够建完。稠密路关掉时这两件事都不做。
        if not self.opt_dense:
            return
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
        if not getattr(self, "opt_dense", True):
            return False
        th = self._dense_thread
        if th is not None and th.is_alive():
            th.join(timeout)
        return self.matrix is not None

    def enable_dense(self) -> bool:
        """打开稠密路并同步建索引。只给对照实验用——生产默认不开这条路。"""
        self.opt_dense = True
        if self.matrix is None:
            self._dense_task()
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
    def _bm25(self, query: str, weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """BM25。weights 给某个词单独的倍数（查询扩展用：原词 1.0、扩展词 0.45）。"""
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
            w = 1.0 if not weights else float(weights.get(t, 1.0))
            if w <= 0:
                continue
            idx, f = post
            idf = self._idf.get(t, 0.0) * (1 + 0.15 * max(0, len(t) - 2))
            norm = f + denom_base + k1 * b * self.dls[idx] / (self.avgdl or 1)
            scores[idx] += w * idf * (f * (k1 + 1)) / norm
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
    def _expand(self, label: Optional[str]) -> List[str]:
        """按 label 取该原因的高权重同类词，用于查询扩展。

        只认当前档案（换行业就换词表），拿不到就返回空——扩展是加分项，
        不该成为依赖项：档案缺失、label 不在体系里，检索照常跑。
        """
        if not label:
            return []
        try:
            from core import industry
            lex = (industry.active().lexicon or {}).get(label) or {}
        except Exception:  # noqa: BLE001
            return []
        words = [w for w, wt in sorted(lex.items(), key=lambda kv: (-kv[1], kv[0]))
                 if wt >= EXPAND_MIN_W and 2 <= len(w) <= 8]
        return words[:EXPAND_CAP]

    def _qgrams(self, query: str) -> List[str]:
        """查询的 2-3gram（去掉疑问词），精排与直读都用这一份。

        注意是先按「整词」删再加单字过滤：QUERY_STOP 里既有「什么」这样的双字词，
        也有「的」这样的单字。只做单字过滤删不掉「为什么」，覆盖度会被功能词
        占掉一大截，精排就变成了「谁的语气词多谁靠前」。
        """
        t = _NORM_RE.sub("", str(query or "")).lower()
        for w in sorted(QUERY_STOP, key=len, reverse=True):
            if len(w) >= 2 and w in t:
                t = t.replace(w, "")
        t = "".join(ch for ch in t if ch not in QUERY_STOP)
        if len(t) < 2:
            return []
        grams = [t[i:i + 2] for i in range(len(t) - 1)]
        if len(t) >= 3:
            grams += [t[i:i + 3] for i in range(len(t) - 2)]
        return list(dict.fromkeys(grams))

    def _coverage(self, grams: List[str], idx: int) -> float:
        if not grams:
            return 0.0
        d = self.norm_docs[idx]
        hit = sum(1 for g in grams if g in d)
        return hit / len(grams)

    def _rerank(self, fused: Dict[int, float], grams: List[str],
                pool: int = RERANK_POOL) -> Dict[int, float]:
        """对融合后的前 pool 条做覆盖度重排，其余保持原分（分数已很小，不影响头部）。

        为什么要重排而不是把覆盖度直接加进 RRF：RRF 的分数是 1/(k+rank) 这种
        人工尺度，两者相加得先归一化，而归一化会随查询变化漂移。只在头部
        做一次线性混合，比改融合公式好控。
        """
        if not grams or not fused:
            return fused
        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:pool]
        if not top:
            return fused
        mx = max(s for _, s in top) or 1.0
        out = dict(fused)
        for idx, s in top:
            cov = self._coverage(grams, idx)
            out[idx] = (1 - RERANK_MIX) * (s / mx) + RERANK_MIX * cov
        return out

    def _scan_all(self, query: str) -> np.ndarray:
        """小库直读：不建倒排、不算 idf，对每条原文直接算字符覆盖度。

        分数 = 0.75 × 2-3gram 覆盖率 + 0.25 × 整串命中（0/1）。
        整串命中给的是「用户原话确实在这一条里」的强信号，覆盖率负责兜模糊。
        """
        grams = self._qgrams(query)
        scores = np.zeros(self.n)
        if not grams:
            return scores
        needle = _NORM_RE.sub("", query or "").lower()
        for i, d in enumerate(self.norm_docs):
            hit = 0
            for g in grams:
                if g in d:
                    hit += 1
            s = 0.75 * (hit / len(grams))
            if needle and len(needle) >= 4 and needle in d:
                s += 0.25
            scores[i] = s
        return scores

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

        grams = self._qgrams(query)
        if self.mode == "scan":
            # 小库直读：不建倒排、不碰稠密索引，全量精确算覆盖度
            sparse = self._scan_all(query)
            dense = np.zeros(self.n)
        else:
            terms = self._expand(label) if self.opt_expand else []
            if terms:
                base = set(_query_terms(query))
                weights: Dict[str, float] = {}
                for w in terms:
                    for tok in _tokens(w):
                        if tok not in base and len(tok) >= 2:
                            weights[tok] = EXPAND_WEIGHT
                sparse = self._bm25(query + " " + " ".join(terms), weights)
            else:
                sparse = self._bm25(query)
            dense = self._dense(query) if self.opt_dense else np.zeros(self.n)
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
            fused[idx] = fused.get(idx, 0.0) + self.opt_w_sparse / (RRF_K + r + 1)
        if self.opt_dense:
            for idx, r in rd.items():
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + r + 1)

        if self.mode != "scan" and self.opt_rerank:
            fused = self._rerank(fused, grams)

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
                "channels": self._channels(idx, sparse, dense),
                "rank": {"sparse": rs.get(int(idx)), "dense": rd.get(int(idx))},
                "dup": 1,
            })
        return out

    def _channels(self, idx: int, sparse, dense) -> Dict[str, float]:
        """两路各自打的分。稠密路关掉时干脆不给这个键——给个 0.0 会被读成「算了但是零分」。"""
        out = {"bm25": round(float(sparse[idx]), 3)}
        if getattr(self, "opt_dense", True):
            out["dense"] = round(float(dense[idx]), 3)
        return out

    def info(self) -> dict:
        dense_on = getattr(self, "opt_dense", True)
        return {
            "docs": self.n,
            "vocab": len(self._idf),
            "avg_len": round(self.avgdl, 1),
            "dense_backend": self.dense_backend if dense_on else "off",
            "dense_ready": bool(dense_on and self.matrix is not None),
            "dense_ms": self.dense_ms,
            "mode": self.mode,
            "fusion": (f"加权 RRF(k={RRF_K}, w_sparse={self.opt_w_sparse})"
                       if dense_on else f"名次倒数和加权(k={RRF_K}, w={self.opt_w_sparse})"),
            "sparse": "BM25(k1=1.2,b=0.35) on char 1/2/3-gram",
            "dense": "TF-IDF(char_wb 2-3gram) 余弦" if dense_on else None,
            "expand": self.opt_expand,
            "rerank": f"覆盖度重排(pool={RERANK_POOL}, mix={RERANK_MIX})" if self.opt_rerank else None,
        }


def build(df: pd.DataFrame) -> HybridRetriever:
    return HybridRetriever(df)
