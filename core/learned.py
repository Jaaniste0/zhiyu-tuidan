"""
学习层：在规则引擎之上加一层判别式模型，只用来「接手规则没把握的那部分」。

分工（这是本项目的一个关键设计，不是随便拼的）
    规则引擎的关键词证据可读、可复算，但它是「各类关键词权重相加取最大」——
    碰到「尺码跟详情页对不上，掉毛也厉害」这种一句里塞了两个抱怨的评论，
    后面那句套话常常分更高，主诉就被抢走了。实测 77 条判错的样本几乎全是这一类。
    要修这个毛病，靠继续手调权重没用：问题不在单个词的权重，而在「哪种搭配
    会出现在哪个类里」这种共现统计上。这正好是判别式模型擅长、规则不擅长的。

    所以这里不做「用模型替换规则」，而是做选择性预测：
        规则置信 ≥ GATE  → 用规则（可解释、有逐词证据）
        规则置信 <  GATE  → 交给模型（模型给出靠哪些片段判的）
    实测规则在置信 ≥0.75 的 70% 样本上零误判，剩下 30% 才是模型的活。

为什么不装 sentence-transformers / bge
    见 core/rag.py 的同类说明：要能在评委笔记本上断网跑。这里的模型是
    字符 n-gram 上的线性 SVM，模型文件几百 KB，加载 5 ms，单条推理 0.05 ms。

模型文件从哪来
    tools/train_model.py 训练后导出 data/model.npz，随仓库一起走。
    文件不存在时本模块整体降级：available() 返回 False，classifier 退回纯规则。
"""

from __future__ import annotations

import json
import math
import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from core import classifier, features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "data", "model.npz")
META = os.path.join(ROOT, "data", "model.json")

# 规则开口的置信阈值。取值依据见 tools/experiment.py 第 3 节：
# τ=0.75 时规则覆盖 70.2%、该子集准确率 100%；再往上覆盖下降但准确率不再涨。
GATE = 0.75

_COARSE_KEYS = sorted(classifier.COARSE_PRIOR.keys())
_CATS = ["家纺", "服饰", "配饰"]
N_RULE = len(classifier.REASON_ORDER) * 4 + 1 + len(_COARSE_KEYS) + len(_CATS)


def rule_vector(text: str, coarse: str, cat1: str,
                pre: Optional[Tuple[Dict[str, float], Dict[str, list]]] = None) -> np.ndarray:
    """把规则引擎的中间量摊平成定长向量。

    训练与推理都必须调这一个函数，否则特征错位是静默的、查不出来。
    四组数分别是：该类关键词权重之和 / 命中词个数 / 单词最大权重 / 粗标签先验。
    pre 用来复用调用方已经算好的 text_scores，避免同一条文本跑两遍自动机。
    """
    ts, hits = pre if pre is not None else classifier.text_scores(text)
    prior = classifier.COARSE_PRIOR.get(coarse or "", {})
    R = classifier.REASON_ORDER
    v = np.empty(N_RULE, dtype=np.float32)
    i = 0
    for r in R:
        v[i] = ts.get(r, 0.0)
        i += 1
    for r in R:
        v[i] = float(len(hits.get(r) or ()))
        i += 1
    for r in R:
        ws = [classifier.LEXICON[r].get(w, 0.0) for w in (hits.get(r) or ())]
        v[i] = max(ws) if ws else 0.0
        i += 1
    for r in R:
        v[i] = float(prior.get(r, 0.0))
        i += 1
    v[i] = min(len(text or ""), 120) / 60.0
    i += 1
    for c in _COARSE_KEYS:
        v[i] = 1.0 if coarse == c else 0.0
        i += 1
    for c in _CATS:
        v[i] = 1.0 if cat1 == c else 0.0
        i += 1
    return v


class LearnedModel:
    """线性 SVM 的推理封装。所有运算在 numpy 里，不依赖 sklearn。"""

    def __init__(self, path: str = ARTIFACT):
        z = np.load(path, allow_pickle=False)
        self.hasher = features.Hasher(min_df=1).load(z["used"], z["idf"])
        self.coef = z["coef"].astype(np.float32)          # (C, F)
        self.intercept = z["intercept"].astype(np.float32)
        self.classes = [str(c) for c in z["classes"]]
        self.temperature = float(z["temp"])
        self.gate = float(z["gate"]) if "gate" in z else GATE
        self.n_features = self.coef.shape[1]
        # 这份模型是为哪个行业训的。老版本的 model.npz 里没有这个字段，
        # 那时只有服装一套表，所以缺省就是 apparel。
        meta = {}
        try:
            with open(META, "r", encoding="utf-8") as f:
                meta = json.load(f) or {}
        except Exception:  # noqa: BLE001
            meta = {}
        self.profile = str(meta.get("profile") or "apparel")
        self._spec: Dict[int, np.ndarray] = {}     # 每类的「特异性」权重表，按需算一次

    # ------------------------------------------------------------------ 推理
    def margins(self, text: str, coarse: str = "", cat1: str = "",
                ctx: Optional[dict] = None) -> np.ndarray:
        """九类的判别分数（未过温度）。

        试过只在命中桶上算（gather 出非零列，做 9×k 的乘，省掉整行扫描），
        实测反而慢 10–70%：一条文本的非零桶只有几十个，Python 侧建列表、
        fancy index、再乘一次的开销，比 numpy 一次 9×1,881 的 BLAS 点乘还贵。
        整行点乘留在原地，热点不在这一层。
        """
        ctx = ctx or self.analyze(text)
        x = np.empty(self.n_features, dtype=np.float32)
        n = len(self.hasher.used)
        v = np.zeros(n, dtype=np.float32)
        for b, c in ctx["counts"].items():
            j = self.hasher._col.get(b)
            if j is not None:
                v[j] = (1.0 + math.log(c)) if c > 1 else 1.0
        v *= self.hasher.idf
        nrm = float(np.linalg.norm(v))
        if nrm > 0:
            v /= nrm
        x[:n] = v
        x[n:] = rule_vector(text, coarse, cat1, pre=(ctx["ts"], ctx["hits"]))
        return self.coef @ x + self.intercept

    def analyze(self, text: str) -> dict:
        """一条文本只跑一遍：桶分析 + 规则自动机，两边共用。"""
        counts, by_bucket = features.analyze(text)
        ts, hits = classifier.text_scores(text)
        return {"counts": counts, "by_bucket": by_bucket, "ts": ts, "hits": hits}

    def coverage(self, ctx: dict) -> float:
        """这条文本里有多大比例的 n-gram 是训练时见过的。

        用途是「敢不敢让模型说话」：模型只认识演示集里的片段，
        碰上完全没见过的措辞，它的文本特征会全空、只剩规则特征在起作用，
        那还不如直接听规则的。覆盖率太低就退回规则，这是一个安全闸。
        """
        bc = ctx["counts"]
        if not bc:
            return 0.0
        col = self.hasher._col
        return sum(1 for b in bc if b in col) / len(bc)

    def text_coverage(self, text: str) -> float:
        return self.coverage(self.analyze(text))

    def predict(self, text: str, coarse: str = "", cat1: str = "",
                ctx: Optional[dict] = None) -> dict:
        ctx = ctx or self.analyze(text)
        m = self.margins(text, coarse, cat1, ctx=ctx)
        # 温度缩放：一个标量，不改变 argmax，只把「边际」翻译成不那么虚高的概率。
        # 训练时已把 T 约束在 ≥1（只调软不调硬），这里再按项目口径封顶 0.95：
        # 这个数字是「相对强度」，不是校准过的概率，界面上不该出现 0.999。
        z = m / max(self.temperature, 1e-3)
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        k = int(np.argmax(m))
        label = self.classes[k]
        conf = min(float(p[k]), 0.95)
        # 与规则引擎同一套口径：第二名逼近时不装作很确定
        order = np.sort(m)
        if len(order) > 1 and order[-2] >= order[-1] * 0.72:
            conf = min(conf, 0.72)
        return {
            "label": label,
            "name": classifier.REASON_DEFS[label]["name"],
            "confidence": round(conf, 3),
            "probs": {c: round(float(v), 3) for c, v in zip(self.classes, p)},
            "margin": round(float(order[-1] - order[-2]), 3),
            "terms": self._terms(ctx["by_bucket"], k),
        }

    def _terms(self, by_bucket: Dict[int, List[str]], k: int, top: int = 5) -> List[str]:
        """模型判成第 k 类时，是原文里哪几个片段把它推上去的。

        不能存「桶 → 代表片段」的表去反查：哈希会把不同片段落到同一个桶上，
        反查出来的词可能压根不在这一句里，那就成了编证据。
        所以从**本条原文**出发，看每个片段落在哪个桶、该桶对第 k 类有多特异。
        """
        if not by_bucket or not self.hasher._col:
            return []
        # 证据按「对第 k 类的特异性」排，不按绝对权重排。
        # 绝对权重最高的片段未必能说明这个类——比如判「尺码」时，
        # 「掉毛」这种词的权重也很大（它经常和尺码一起出现），
        # 拿它当尺码的证据是误导。特异性 = 本类权重 − 其余类最大权重。
        # 这张表只跟类别有关，跟文本无关，算一次存着：9 类共 9×1835 个浮点，
        # 比每次重新 delete+max 一遍 8×1835 便宜得多。
        spec = self._spec.get(k)
        if spec is None:
            spec = self.coef[k] - np.max(np.delete(self.coef, k, axis=0), axis=0)
            if len(self._spec) >= len(self.classes):
                self._spec.clear()
            self._spec[k] = spec
        scored = []
        for b, gs in by_bucket.items():
            j = self.hasher._col.get(b)
            if j is None:
                continue
            w = float(spec[j])
            if w > 0:
                cand = [g for g in gs if len(g) >= 2] or gs
                scored.append((w, max(cand, key=len)))
        scored.sort(reverse=True)
        out: List[str] = []
        for _w, g in scored:
            if g not in out:
                out.append(g)
            if len(out) >= top:
                break
        return out

    def info(self) -> dict:
        return {"classes": len(self.classes), "features": int(self.n_features),
                "text_features": int(len(self.hasher.used)),
                "temperature": round(self.temperature, 3), "gate": self.gate}


# ------------------------------------------------------------------ 单例
_LOCK = threading.Lock()
_MODEL: Optional[LearnedModel] = None
_TRIED = False
#: 学习层没参与时的原因（行业不匹配 / 没模型 / 被开关关掉），由 get() 维护
_SKIP_REASON = ""
# ZY_MODEL=0 关掉学习层，整套系统退回纯规则。
# 这不是调试开关放着好看：README 里「规则 97.4% / 两段式 100%」那组对比就是靠它
# 在同一台机器、同一份数据上前后各跑一次得到的，别处复不出来的数字没资格写进文档。
_OFF = os.environ.get("ZY_MODEL", "1").strip().lower() in ("0", "off", "false", "no")


def get() -> Optional[LearnedModel]:
    global _MODEL, _TRIED, _SKIP_REASON
    if _OFF:
        _SKIP_REASON = "ZY_MODEL=0，强制纯规则"
        return None
    if _MODEL is None and not _TRIED:
        with _LOCK:
            if _MODEL is None and not _TRIED:
                _TRIED = True
                try:
                    _MODEL = LearnedModel()
                except Exception:  # noqa: BLE001
                    _MODEL = None      # 没有模型文件、或版本不匹配 → 静默退回纯规则

    # 行业门控：这份模型是在某个行业的语料上训的，特征布局与标签空间都绑死那个行业。
    # 换到奶茶店还用它，轻则特征错位抛异常，重则把「太甜」判成「色差」——
    # 后者不报错、最难查，所以这里必须挡死，宁可退回纯规则。
    if _MODEL is not None and _MODEL.profile != classifier.PROFILE_KEY:
        _SKIP_REASON = (f"模型训练于「{_MODEL.profile}」，当前行业是「{classifier.PROFILE_KEY}」"
                        f"，已退回纯规则")
        return None
    _SKIP_REASON = "" if _MODEL is not None else "未找到可用模型"
    return _MODEL


def skip_reason() -> str:
    """学习层为什么没参与。回执栏要如实显示，不能让人以为一直在用模型。"""
    return _SKIP_REASON


def available() -> bool:
    return get() is not None


def meta() -> dict:
    try:
        with open(META, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def signature() -> str:
    """模型指纹：训练时间 + 特征数 + 温度。

    用途是「库里的归因结果是哪个模型算的」。数据落库之后，模型一旦重训，
    库里存的判定就和当前模型不一致了——不比对的话，界面写着 100%、
    库里躺着旧模型的结论，两边谁也说不清哪个对。
    """
    m = meta()
    if not m:
        return ""
    return f"{m.get('trained_at', '')}|{m.get('features', '')}|{m.get('temperature', '')}"
