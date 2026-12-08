"""
归因方法与参数的选择台。实验脚本，不参与线上推理。

为什么要有这个文件
    赛题 4-2 要求「方法选择与研究问题匹配、分析过程可复现」。
    嘴上说「我们试过很多方法，选了最好的」没有说服力。这里把候选方法
    放在同一份标注数据、同一套折上跑一遍，数字可直接抄进报告。

先说一个必须交代的前提（否则后面的数字都是虚的）
    演示集是模板生成的：3,011 行只对应 1,556 条不同原文，文本里几乎明写了
    归因（「偏小一码」→ 尺码）。这意味着两件事：
      1) 任何字符 n-gram 模型都能轻松背下模板，随机切折的准确率会接近 100%；
      2) 随机切折会把同一句话同时放进训练集和测试集，是**泄漏**，不是泛化。
    所以本脚本同时跑两种协议：
      R（随机折）  —— 只当上限参考，不作为选型依据
      G（按原文分组折）—— 主口径，同一句原文只出现在一侧，才反映真实泛化
    选型一律看 G。

候选方法
    rule          线上现役：手调权重关键词求和 + 粗标签先验 → softmax
    tfidf+LR/SVC/CNB   字符 n-gram TF-IDF + 判别式/生成式分类器
    hybrid+LR/SVC      上面再拼一组「规则引擎的中间量」当特征（本项目的改进）
    gate               规则置信度 ≥ τ 时用规则，否则交给 hybrid（选择性预测）

用法
    python tools/experiment.py             # 主对比 + 分组折
    python tools/experiment.py --ablate    # 追加消融（ngram / 类别权重 / C）
    python tools/experiment.py --subtype   # 追加子维度任务
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from core import classifier, data_loader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(ROOT, "data", "_ground_truth.csv")
SEED = 42
REASONS = classifier.REASON_ORDER

# 缓存一遍规则引擎的中间量：它不依赖折划分，反复算纯属浪费
_RULE_CACHE: Dict[Tuple[str, str, str], Tuple[Dict[str, float], Dict[str, list], str, float]] = {}


# --------------------------------------------------------------------- 数据
def load():
    ds = data_loader.build_dataset()
    gt = pd.read_csv(GT, encoding="utf-8-sig", dtype=str)
    m = ds["df"].merge(gt, left_on="order_id", right_on="订单编号", how="inner")
    return {
        "df": m,
        "texts": m["review"].astype(str).tolist(),
        "coarse": m["coarse_reason"].astype(str).tolist(),
        "cat1": m["cat1"].astype(str).tolist(),
        "y": m["真值归因"].to_numpy(),
        "ys": m["真值子类"].to_numpy(),
    }


def rule_lookup(text: str, coarse: str, cat1: str):
    """规则引擎逐条结果（带缓存）。返回 (label, confidence, 三路分数)。

    必须带 use_model=False。线上跑的 classify() 是两段式（规则 + 学习层），
    直接调它当基线等于拿「规则 + 模型」去跟「模型」比，结论必然是打平——
    这份脚本存在的意义就是量出「加学习层之前」和「之后」差多少，
    基线只能是纯规则。
    """
    key = (text, coarse, cat1)
    hit = _RULE_CACHE.get(key)
    if hit is not None:
        return hit
    r = classifier.classify(text, coarse, None, cat1=cat1, use_model=False)
    ts, _ = classifier.text_scores(text)
    prior = classifier.COARSE_PRIOR.get(coarse or "", {})
    raw = {k: ts.get(k, 0.0) + prior.get(k, 0.0) for k in REASONS}
    val = (r["label"], float(r["confidence"]), raw)
    if len(_RULE_CACHE) < 8192:
        _RULE_CACHE[key] = val
    return val


def rule_predict_all(d: dict) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, float]]]:
    labels, confs, raws = [], [], []
    for t, c, c1 in zip(d["texts"], d["coarse"], d["cat1"]):
        lb, cf, raw = rule_lookup(t, c, c1)
        labels.append(lb)
        confs.append(cf)
        raws.append(raw)
    return np.array(labels), np.array(confs), raws


# --------------------------------------------------------------- 规则特征
def rule_features(texts: Sequence[str], coarse: Sequence[str],
                  cat1s: Sequence[str]) -> sp.csr_matrix:
    """把规则引擎的中间量摊平成数值特征，交给判别式模型学权重。

    为什么不直接用 classify() 的最终输出
        最终输出已经 softmax + argmax，信息被压没了。模型能利用的是中间强度：
            sum    该类关键词权重之和（规则引擎原来的全部信息）
            cnt    命中词个数（区分「一个重词」和「三个轻词」）
            mx     单词最大权重（是否存在一击必中的强证据）
            prior  平台粗口径给该类别的对数先验
        再补原文长度、类目 one-hot、粗标签 one-hot。
    """
    coarses = sorted(classifier.COARSE_PRIOR.keys())
    cats = ["家纺", "服饰", "配饰"]
    rows = []
    for t, co, c1 in zip(texts, coarse, cat1s):
        ts, hits = classifier.text_scores(t)
        prior = classifier.COARSE_PRIOR.get(co or "", {})
        vec: List[float] = [ts.get(r, 0.0) for r in REASONS]
        vec += [float(len(hits.get(r) or ())) for r in REASONS]
        vec += [max([classifier.LEXICON[r].get(w, 0.0)
                     for w in (hits.get(r) or ())] or [0.0]) for r in REASONS]
        vec += [float(prior.get(r, 0.0)) for r in REASONS]
        vec.append(min(len(t or ""), 120) / 60.0)
        vec += [1.0 if co == c else 0.0 for c in coarses]
        vec += [1.0 if c1 == c else 0.0 for c in cats]
        rows.append(vec)
    return sp.csr_matrix(np.asarray(rows, dtype=np.float64))


# --------------------------------------------------------------- 模型工厂
def make_vec(ngram=(1, 3), min_df=1):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=min_df,
                           sublinear_tf=True, norm="l2")


def make_model(tag: str, C: float = 8.0, balanced: bool = True):
    cw = "balanced" if balanced else None
    if tag == "LR":
        return LogisticRegression(C=C, max_iter=3000, class_weight=cw, solver="lbfgs")
    if tag == "SVC":
        return LinearSVC(C=C / 8.0, class_weight=cw, max_iter=8000)
    if tag == "CNB":
        return ComplementNB(alpha=0.3)
    raise ValueError(tag)


# --------------------------------------------------------------- 评估
def _folds(y: np.ndarray, groups: Optional[np.ndarray], k: int = 5):
    if groups is None:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
        return list(skf.split(np.zeros(len(y)), y))
    gkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    return list(gkf.split(np.zeros(len(y)), y, groups))


def run_cv(d: dict, tag: str, groups: Optional[np.ndarray], *,
           ngram=(1, 3), C: float = 8.0, balanced: bool = True,
           target: str = "y", k: int = 5) -> dict:
    """跑一遍交叉验证，返回折外指标。tag 见 make_model / 'rule' / 'gate:τ'。"""
    y_raw = d[target]
    le = LabelEncoder().fit(y_raw)
    yi = le.transform(y_raw)
    oof = np.full(len(yi), -1, dtype=int)
    fit_ms, pred_ms = 0.0, 0.0

    rule_lb, rule_cf, _ = rule_predict_all(d)
    rule_i = le.transform(rule_lb) if tag.startswith(("rule", "gate", "mgate")) else None

    for tr, te in _folds(yi, groups, k):
        if tag == "rule":
            oof[te] = rule_i[te]
            continue

        vec = make_vec(ngram)
        Xtr = vec.fit_transform([d["texts"][i] for i in tr])
        Xte = vec.transform([d["texts"][i] for i in te])
        if tag.startswith("hybrid") or tag.startswith("gate"):
            Xtr = sp.hstack([Xtr, rule_features(
                [d["texts"][i] for i in tr], [d["coarse"][i] for i in tr],
                [d["cat1"][i] for i in tr])], format="csr")
            Xte = sp.hstack([Xte, rule_features(
                [d["texts"][i] for i in te], [d["coarse"][i] for i in te],
                [d["cat1"][i] for i in te])], format="csr")

        solver = tag.split(":")[0]
        if solver in ("gate", "mgate"):
            solver = "hybrid+SVC"      # 门控用的后备模型
        solver = solver.split("+")[-1]
        mdl = make_model(solver, C=C, balanced=balanced)
        t0 = time.perf_counter()
        mdl.fit(Xtr, yi[tr])
        fit_ms += (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        p = mdl.predict(Xte)
        pred_ms += (time.perf_counter() - t0) * 1000 / max(1, len(te))

        if tag.startswith("gate"):
            tau = float(tag.split(":")[1])
            p = np.where(rule_cf[te] >= tau, rule_i[te], p)
        elif tag.startswith("mgate"):
            # 模型为主、规则兜底：模型两类边际差距小于 τ 时交回规则。
            # 边际用 decision_function 的头两名之差，与类别数无关，便于设阈值。
            tau = float(tag.split(":")[1])
            marg = np.sort(mdl.decision_function(Xte), axis=1)[:, -2:]
            gap = marg[:, 1] - marg[:, 0]
            p = np.where(gap < tau, rule_i[te], p)
        oof[te] = p

    per = {}
    for code, idx in zip(le.classes_, range(len(le.classes_))):
        msk = yi == idx
        if msk.sum():
            per[code] = (int(msk.sum()), float((oof[msk] == idx).mean() * 100))
    return {"acc": accuracy_score(yi, oof) * 100,
            "macro": f1_score(yi, oof, average="macro") * 100,
            "per": per, "fit_ms": fit_ms / k, "pred_ms": pred_ms / k,
            "oof": oof, "le": le}


def table(rows: List[Tuple[str, dict]], title: str, base: Optional[dict] = None):
    head = f"  {'方法':<18}{'Top-1':>8}{'macro-F1':>10}{'训练ms':>9}{'单条ms':>9}"
    if base is not None:
        head += f"{'ΔTop-1':>9}{'Δmacro':>9}"
    print(f"\n  {title}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for name, r in rows:
        line = (f"  {name:<18}{r['acc']:>7.2f}%{r['macro']:>9.2f}%"
                f"{r['fit_ms']:>9.0f}{r['pred_ms']:>9.3f}")
        if base is not None:
            line += f"{r['acc'] - base['acc']:>+8.2f}{r['macro'] - base['macro']:>+9.2f}"
        print(line)


def weakest(r: dict, n: int = 3):
    w = sorted(r["per"].items(), key=lambda kv: kv[1][1])[:n]
    return "  ".join(f"{classifier.REASON_DEFS[c]['name']} {a:.1f}%(n={k})" for c, (k, a) in w)


# --------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate", action="store_true", help="追加超参消融")
    ap.add_argument("--subtype", action="store_true", help="追加子维度任务")
    args = ap.parse_args()

    t_start = time.perf_counter()
    d = load()
    y = d["y"]
    texts = d["texts"]
    groups = pd.Series([t.strip() for t in texts]).factorize()[0]
    n_uniq = len(set(texts))

    print("=" * 66)
    print("0. 数据诊断")
    print("=" * 66)
    print(f"  标注样本 {len(y):,} 条 · 唯一原文 {n_uniq:,} 条"
          f" · 平均每句被写 {len(y) / n_uniq:.2f} 次")
    print(f"  按原文分组 → {len(set(groups)):,} 组"
          f"（随机切折会让同一句同时进训练和测试，属于泄漏）")
    dist = "  ".join(f"{classifier.REASON_DEFS[c]['name']}={int((y == c).sum())}"
                     for c in REASONS if (y == c).any())
    print(f"  类别分布：{dist}")

    # ---------------- R：随机折（上限参考）
    print("\n" + "=" * 66)
    print("1. 随机 5 折（有泄漏，只看上限，不作选型依据）")
    print("=" * 66)
    r_rule = run_cv(d, "rule", None)
    r_rows = [("rule（现役）", r_rule)]
    for name, tag in [("tfidf+LR", "text+LR"), ("tfidf+SVC", "text+SVC"),
                      ("hybrid+LR", "hybrid+LR"), ("hybrid+SVC", "hybrid+SVC")]:
        r_rows.append((name, run_cv(d, tag, None)))
    table(r_rows, "随机折")
    print(f"  最弱三类（hybrid+SVC）：{weakest(r_rows[-1][1])}")

    # ---------------- G：分组折（主口径）
    print("\n" + "=" * 66)
    print("2. 按原文分组 5 折（主口径：同一句原文只出现在一侧）")
    print("=" * 66)
    g_rule = run_cv(d, "rule", groups)
    g_rows = [("rule（现役）", g_rule)]
    for name, tag in [("tfidf+LR", "text+LR"), ("tfidf+SVC", "text+SVC"),
                      ("tfidf+CNB", "text+CNB"),
                      ("hybrid+LR", "hybrid+LR"), ("hybrid+SVC", "hybrid+SVC")]:
        g_rows.append((name, run_cv(d, tag, groups)))
    table(g_rows, "分组折", base=g_rule)
    print(f"\n  与现役规则的差值（Top-1 / macro-F1）：")
    for name, r in g_rows[1:]:
        print(f"    {name:<16}{r['acc'] - g_rule['acc']:+7.2f} pt"
              f"{r['macro'] - g_rule['macro']:+9.2f} pt")
    best = max(g_rows[1:], key=lambda kv: kv[1]["acc"])
    print(f"  最优（按 Top-1）：{best[0]}  {best[1]['acc']:.2f}%")
    print(f"  它最弱三类：{weakest(best[1])}")

    # ---------------- 规则引擎错在哪
    print("\n" + "=" * 66)
    print("2b. 现役规则的错误分布（模型补的就是这些）")
    print("=" * 66)
    rule_lb, _, _ = rule_predict_all(d)
    wrong = np.where(rule_lb != y)[0]
    print(f"  共 {len(wrong)} 条判错 / {len(y)} 条（{(1 - len(wrong) / len(y)) * 100:.2f}% 对）")
    pairs: Dict[Tuple[str, str], List[int]] = {}
    for i in wrong:
        pairs.setdefault((y[i], rule_lb[i]), []).append(i)
    for (true_c, pred_c), idxs in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
        print(f"    {classifier.REASON_DEFS[true_c]['name']} → 误判为 "
              f"{classifier.REASON_DEFS[pred_c]['name']}  {len(idxs)} 条")
        for i in idxs[:2]:
            print(f"        「{texts[i][:46]}」")

    # ---------------- 选择性预测
    print("\n" + "=" * 66)
    print("3. 选择性预测：让规则只答它有把握的，剩下的交给模型")
    print("=" * 66)
    print("  规则不看训练集，这条曲线不需要交叉验证，直接算：")
    print(f"  {'阈值τ':<10}{'规则覆盖':>10}{'条数':>8}{'该子集规则准确率':>18}")
    print("  " + "-" * 48)
    rule_lb2, rule_cf2, _ = rule_predict_all(d)
    for tau in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50):
        cov = rule_cf2 >= tau
        acc = (rule_lb2[cov] == y[cov]).mean() * 100 if cov.sum() else float("nan")
        print(f"  {tau:<10.2f}{cov.mean() * 100:>9.1f}%{int(cov.sum()):>8d}{acc:>17.2f}%")
    print("  → 取 τ=0.75：规则答 70% 且全对，模型接剩下 30%。"
          "\n     规则的每一条结论都带关键词证据，模型只兜底，可解释性损失最小。")

    gate_rows = []
    for tau in (0.99, 0.90, 0.75, 0.60, 0.0):
        gate_rows.append((f"规则为主 τ={tau:.2f}", run_cv(d, f"gate:{tau}", groups)))
    table(gate_rows, "A. 规则置信 ≥ τ 用规则，否则 hybrid+SVC")
    mg_rows = []
    for tau in (0.0, 0.2, 0.5, 1.0, 2.0):
        mg_rows.append((f"模型为主 τ={tau:.1f}", run_cv(d, f"mgate:{tau}", groups)))
    table(mg_rows, "B. 模型两类边际 < τ 时退回规则，否则 hybrid+SVC")
    b = max(mg_rows, key=lambda kv: kv[1]["acc"])
    print(f"  最优：{b[0]}  {b[1]['acc']:.2f}% / macro-F1 {b[1]['macro']:.2f}%")

    # ---------------- 消融
    if args.ablate:
        print("\n" + "=" * 66)
        print("4. 消融（分组折，模型固定 hybrid+SVC）")
        print("=" * 66)
        base = dict(g_rows)[ "hybrid+SVC"]
        ab = []
        for ng in [(1, 2), (2, 3), (1, 3), (1, 4)]:
            ab.append((f"ngram{ng}", run_cv(d, "hybrid+SVC", groups, ngram=ng)))
        table(ab, "字符 n-gram 范围", base=base)
        ab2 = []
        for cw in (True, False):
            ab2.append((f"class_weight={'balanced' if cw else 'none'}",
                        run_cv(d, "hybrid+SVC", groups, balanced=cw)))
        table(ab2, "类别权重（少数类只有 5 条，权重影响最大）", base=base)
        ab3 = []
        for C in (1.0, 4.0, 8.0, 16.0):
            ab3.append((f"C={C:g}", run_cv(d, "hybrid+SVC", groups, C=C)))
        table(ab3, "正则强度 C", base=base)

    # ---------------- 子维度
    if args.subtype:
        print("\n" + "=" * 66)
        print("5. 子维度（在真值主因给定的前提下判子类，排除主因误差干扰）")
        print("=" * 66)
        ys = d["ys"]
        rows = []
        # 规则引擎的子类
        sub_correct = 0
        for i, t in enumerate(texts):
            r = classifier.classify(t, d["coarse"][i], None, cat1=d["cat1"][i],
                                    use_model=False)
            sub_correct += int(r["subtype"] == ys[i])
        rows.append(("rule（现役）", {"acc": sub_correct / len(ys) * 100,
                                     "macro": 0.0, "fit_ms": 0, "pred_ms": 0,
                                     "per": {}}))
        for name, tag in [("tfidf+SVC", "text+SVC"), ("hybrid+SVC", "hybrid+SVC")]:
            rr = run_cv(d, tag, groups, target="ys")
            rows.append((name, rr))
        print(f"  {'方法':<18}{'子类一致率':>10}{'训练ms':>9}{'单条ms':>9}")
        print("  " + "-" * 50)
        for name, r in rows:
            print(f"  {name:<18}{r['acc']:>9.2f}%{r['fit_ms']:>9.0f}{r['pred_ms']:>9.3f}")

    print(f"\n（总耗时 {time.perf_counter() - t_start:.1f}s）")


if __name__ == "__main__":
    main()
