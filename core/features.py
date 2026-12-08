"""
字符 n-gram 的哈希向量化（训练与推理共用这一份实现）。

为什么不直接用 sklearn 的 TfidfVectorizer
    用 sklearn 就要把 vocabulary 和 coef 一起 pickle，推理端也必须能 import sklearn。
    sklearn 冷导入在这台机器上是 3.3 秒——而这 3.3 秒会卡在「登录后第一次取数据」上，
    正是最不该卡的时刻。所以这里自己实现一份最小的哈希向量化：
      · 训练端（tools/train_model.py）和推理端（core/learned.py）调的是同一批函数，
        不存在「导出权重后两边分词规则对不上」这类静默错误；
      · 推理端只依赖 numpy + 一个 crc32，加载模型 5 ms 级；
      · 哈希桶固定，模型文件里只需存「用到的桶」的权重，体积可控。

一个刻意的取舍
    特征用「一/二/三字连续片段」，不做 char_wb 那种按空白切词。
    中文差评本来就没有空格，char_wb 退化成整句一个「词」，两种做法等价；
    而直接按字符切，对「尺码偏小」「偏小一码」这类跨词片段更稳。
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# 桶数取 2^18。演示集实际命中的桶在 3 万上下，冲突率不足千分之一；
# 再多就只是把模型文件撑大。
BUCKETS = 1 << 18
NGRAM_RANGE = (1, 2, 3)

# 与 core/rag.py 保持一致的清洗口径：标点、空白都不带信息
_STRIP_RE = re.compile(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()【】\[\]…—\-~·]+")


def normalize(text: str) -> str:
    return _STRIP_RE.sub("", str(text or "")).lower()


def _segments(text: str) -> List[str]:
    return [s for s in _STRIP_RE.split(str(text or "").lower()) if s]


def grams(text: str) -> List[str]:
    """先按标点断句，再在每句内部取一/二/三字连续片段。

    为什么不在整段上取 n-gram
        标点被抹掉之后会切出「小了掉」这种跨从句的片段——它既不是任何人
        说得出的话，也把两句本来无关的抱怨粘成了一个特征。断句后再取，
        特征干净，解释的时候报出来的片段也就都是原文里真实的说法。
    """
    out: List[str] = []
    for seg in _segments(text):
        out.extend(seg)
        for n in (2, 3):
            out.extend(seg[i:i + n] for i in range(len(seg) - n + 1))
    return out


def bucket(gram: str) -> int:
    """稳定哈希：crc32 不随进程变化，Python 内置 hash() 会。"""
    return zlib.crc32(gram.encode("utf-8")) & (BUCKETS - 1)


def bucket_counts(text: str) -> Dict[int, int]:
    c: Dict[int, int] = {}
    for g in grams(text):
        b = bucket(g)
        c[b] = c.get(b, 0) + 1
    return c


def analyze(text: str) -> Tuple[Dict[int, int], Dict[int, List[str]]]:
    """一次遍历同时给出「桶频次」和「桶里的原始片段」。

    推理链路本来要把同一句话拆三遍：算覆盖率一遍、算特征一遍、找解释片段一遍。
    三遍都在跑 grams() + crc32，是模型路径上一半的开销。合成一次即可。
    """
    counts: Dict[int, int] = {}
    by_bucket: Dict[int, List[str]] = {}
    for g in grams(text):
        b = bucket(g)
        counts[b] = counts.get(b, 0) + 1
        seg = by_bucket.get(b)
        if seg is None:
            by_bucket[b] = [g]
        elif len(seg) < 4 and g not in seg:
            seg.append(g)
    return counts, by_bucket


class Hasher:
    """极简 tf-idf：sublinear tf + idf + l2 归一化。

    fit 只统计「文档频次」，落在桶上；transform 用同一套桶号算权重。
    用到的桶会压成紧凑列号，导出时只存这些列，模型文件才不至于几十 MB。
    """

    def __init__(self, min_df: int = 2, buckets: int = BUCKETS):
        self.min_df = min_df
        self.buckets = buckets
        self.used: np.ndarray = np.empty(0, dtype=np.int32)   # 用到的桶号（升序）
        self._col: Dict[int, int] = {}                         # 桶号 -> 列号
        self.idf: np.ndarray = np.empty(0, dtype=np.float32)

    # ------------------------------------------------------------------ 训练
    def fit(self, texts: Sequence[str]) -> "Hasher":
        df: Dict[int, int] = {}
        for t in texts:
            for b in bucket_counts(t):
                df[b] = df.get(b, 0) + 1
        keep = sorted(b for b, n in df.items() if n >= self.min_df)
        self.used = np.asarray(keep, dtype=np.int32)
        self._col = {int(b): i for i, b in enumerate(keep)}
        n = len(texts)
        self.idf = np.asarray(
            [math.log((1 + n) / (1 + df[b])) + 1.0 for b in keep], dtype=np.float32
        )
        return self

    # ------------------------------------------------------------------ 推理
    def transform_dense(self, text: str) -> np.ndarray:
        """返回长度为 len(used) 的稠密向量。短文本上稠密比稀疏更快。"""
        v = np.zeros(len(self.used), dtype=np.float32)
        if not self._col:
            return v
        for b, c in bucket_counts(text).items():
            j = self._col.get(b)
            if j is not None:
                v[j] = (1.0 + math.log(c)) if c > 1 else 1.0
        v *= self.idf
        nrm = float(np.linalg.norm(v))
        if nrm > 0:
            v /= nrm
        return v

    def load(self, used: np.ndarray, idf: np.ndarray) -> "Hasher":
        self.used = np.asarray(used, dtype=np.int32)
        self._col = {int(b): i for i, b in enumerate(self.used)}
        self.idf = np.asarray(idf, dtype=np.float32)
        return self

    def info(self) -> dict:
        return {"buckets": int(self.buckets), "used": int(len(self.used)),
                "min_df": int(self.min_df), "ngram": list(NGRAM_RANGE)}
