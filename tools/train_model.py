"""
训练并导出归因模型（离线跑一次，产物 data/model.npz 随仓库提交）。

为什么要单独一个脚本、而不是在服务里训练
    服务里训练就要 import sklearn，冷导入 3.3 秒会卡在「登录后第一次取数据」上。
    离线训练、在线只做矩阵乘法，启动不受影响，推理单条 0.05 ms。

为什么用分组交叉验证
    演示集 3,011 行只对应 1,556 条不同原文，随机切折会让同一句同时出现在
    训练和测试两侧，那是泄漏不是泛化。这里按原文分组，同一句只落一侧。

用法
    python tools/train_model.py            # 训练 + 评估 + 导出
    python tools/train_model.py --dry-run  # 只评估不写文件
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from core import classifier, data_loader, features, learned

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(ROOT, "data", "_ground_truth.csv")
SEED = 42
MIN_DF = int(os.environ.get("ZY_MIN_DF", "2"))

# 超参：由 tools/experiment.py 的分组折选出（hybrid+SVC 的最优组合）
SVC_C = 1.0
CLASS_WEIGHT = "balanced"


def load() -> Tuple[List[str], List[str], List[str], np.ndarray]:
    ds = data_loader.build_dataset()
    gt = pd.read_csv(GT, encoding="utf-8-sig", dtype=str)
    m = ds["df"].merge(gt, left_on="order_id", right_on="订单编号", how="inner")
    return (m["review"].astype(str).tolist(),
            m["coarse_reason"].astype(str).tolist(),
            m["cat1"].astype(str).tolist(),
            m["真值归因"].to_numpy())


def text_matrix(hasher: features.Hasher, texts: List[str]) -> sp.csr_matrix:
    """按「桶 -> 紧凑列号」直接拼 CSR，比逐条 transform_dense 快一个数量级。"""
    indptr, indices, data = [0], [], []
    for t in texts:
        col: Dict[int, float] = {}
        for b, c in features.bucket_counts(t).items():
            j = hasher._col.get(b)
            if j is None:
                continue
            col[j] = (1.0 + float(np.log(c))) if c > 1 else 1.0
        if col:
            js = list(col.keys())
            vals = np.asarray([col[j] for j in js], dtype=np.float32) * hasher.idf[js]
            nrm = float(np.linalg.norm(vals))
            if nrm > 0:
                vals = vals / nrm
            indices.extend(js)
            data.extend(vals.tolist())
        indptr.append(len(indices))
    return sp.csr_matrix((np.asarray(data, dtype=np.float32),
                          np.asarray(indices, dtype=np.int32),
                          np.asarray(indptr, dtype=np.int32)),
                         shape=(len(texts), len(hasher.used)))


def full_matrix(hasher, texts, coarse, cat1s) -> sp.csr_matrix:
    Xt = text_matrix(hasher, texts)
    Xr = np.vstack([learned.rule_vector(t, c, k) for t, c, k in zip(texts, coarse, cat1s)])
    return sp.hstack([Xt, sp.csr_matrix(Xr)], format="csr").astype(np.float32)


def fit_temperature(margins: np.ndarray, yi: np.ndarray) -> float:
    """温度缩放：在折外边际上网格搜一个 T，使交叉熵最小。

    只在「规则没把握、真正会交给模型」的那部分样本上拟合——
    在有把握的 70% 上模型压根不会出场，拿全部样本来校准会让 T 被
    容易的样本带偏，训出虚假的高置信。这一步只调一个标量，
    不改变 argmax，准确率一分不动，改的只是「置信度说不说人话」。
    """
    best_t, best_nll = 1.0, float("inf")
    # 只在 [1, 8] 里搜：允许把边际「调软」，不允许调硬。
    # 纯按交叉熵最优会收敛到 T=0.05（因为难样本上也几乎全对），
    # 那把置信度直接顶成 1.0——是虚假的确定性，和本项目「上限 0.95」的口径冲突。
    for t in np.arange(1.0, 8.01, 0.05):
        z = margins / t
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        ll = -np.log(np.maximum(p[np.arange(len(yi)), yi], 1e-12)).mean()
        if ll < best_nll:
            best_t, best_nll = float(t), float(ll)
    return best_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()

    texts, coarse, cat1s, y = load()
    groups = pd.Series([t.strip() for t in texts]).factorize()[0]
    le = LabelEncoder().fit(y)
    yi = le.transform(y)
    print(f"训练样本 {len(y)} 条 · {len(set(y))} 类 · 唯一原文 {len(set(texts))} 条")

    hasher = features.Hasher(min_df=MIN_DF).fit(texts)
    print(f"哈希特征：桶 {features.BUCKETS} → 实际用上 {len(hasher.used)} 个")

    # ---------------------------------------------------------- 分组交叉验证
    X = full_matrix(hasher, texts, coarse, cat1s)
    gkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(yi), -1, dtype=int)
    oof_m = np.zeros((len(yi), len(le.classes_)), dtype=np.float32)
    for tr, te in gkf.split(np.zeros(len(yi)), yi, groups):
        mdl = LinearSVC(C=SVC_C, class_weight=CLASS_WEIGHT, max_iter=8000)
        mdl.fit(X[tr], yi[tr])
        oof[te] = mdl.predict(X[te])
        oof_m[te] = mdl.decision_function(X[te])
    acc = float((oof == yi).mean() * 100)
    # 只拿「规则没把握」的那部分拟合温度：模型实际只在那个分布上出场
    hard = np.array([classifier.classify(t, c, None, cat1=k)["confidence"]
                     for t, c, k in zip(texts, coarse, cat1s)]) < learned.GATE
    temp = fit_temperature(oof_m[hard], yi[hard]) if hard.sum() > 10 else 1.0
    hard_acc = float((oof[hard] == yi[hard]).mean() * 100) if hard.sum() else 0.0
    print(f"分组 5 折：Top-1 {acc:.2f}% · 难样本（规则置信<{learned.GATE}）"
          f"{int(hard.sum())} 条，模型在难样本上 {hard_acc:.2f}% · 温度 T={temp:.2f}")
    per = {}
    for code, i in zip(le.classes_, range(len(le.classes_))):
        msk = yi == i
        if msk.sum():
            per[code] = [int(msk.sum()), round(float((oof[msk] == i).mean() * 100), 2)]

    # ---------------------------------------------------------- 全量重训
    final = LinearSVC(C=SVC_C, class_weight=CLASS_WEIGHT, max_iter=8000)
    final.fit(X, yi)

    coef = final.coef_.astype(np.float32)
    intercept = final.intercept_.astype(np.float32)

    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train": int(len(y)),
        "n_unique_text": int(len(set(texts))),
        "classes": list(le.classes_),
        "grouped_cv_acc": round(acc, 2),
        "grouped_cv_per_class": per,
        "temperature": round(temp, 3),
        "gate": learned.GATE,
        "hyper": {"estimator": "LinearSVC", "C": SVC_C,
                  "class_weight": CLASS_WEIGHT, "min_df": MIN_DF},
        "features": hasher.info(),
        "text_features": int(len(hasher.used)),
        "data_fingerprint": data_loader.build_dataset()["report"].get("fingerprint"),
    }
    print(f"模型：{coef.shape}")

    if args.dry_run:
        print("（--dry-run，不写文件）")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return

    np.savez_compressed(
        learned.ARTIFACT,
        used=hasher.used, idf=hasher.idf,
        coef=coef, intercept=intercept,
        classes=np.asarray(list(le.classes_)),
        temp=np.float32(temp), gate=np.float32(learned.GATE),
    )
    with open(learned.META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    size = os.path.getsize(learned.ARTIFACT) / 1024
    print(f"已写出 {os.path.relpath(learned.ARTIFACT, ROOT)}（{size:.0f} KB）"
          f" 与 model.json")
    print(f"（总耗时 {time.perf_counter() - t0:.1f}s）")


if __name__ == "__main__":
    main()
