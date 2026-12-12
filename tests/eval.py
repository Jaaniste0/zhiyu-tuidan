"""
自检与评测。跑完输出一张表，数字都可以直接抄进项目报告书。

用法：
    python -m tests.eval            # 两个行业都跑（服装 + 茶饮）
    python -m tests.eval apparel    # 只跑服装
    python -m tests.eval food       # 只跑茶饮

覆盖：
    1. 数据集与行业识别
    2. 归因准确率（对 data/_ground_truth*.csv）
    3. 主因迁移判定
    4. A/B 实测与区间
    5. 财务模型自洽性（单调性、恒等式）
    6. 混合检索的可复现性（同一 query 两次结果一致）
    7. 建议库完整性
    8. 意图路由
    9. 润色层闸门（数字白名单 + 中文数词）
   10. 学习层守门（证据出自原文 / 覆盖率闸门 / 可复现 / 关得掉）
   11. 行业档案一致性（换档不改算法）

为什么同一份检查要跑两个行业
    这是这套系统最容易被质疑的一点：换个行业是不是就散架了？
    把完全相同的 10 项检查分别在服装表和奶茶表上跑一遍，是最直接的回答。
    注意第 10 项在茶饮那份上会显示「学习层未启用」——那不是 bug，是设计：
    模型是在服装语料上训的，特征空间对不上就主动退回纯规则（见 core/learned.py）。
"""

from __future__ import annotations

import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from core import advice, agent, classifier, data_loader, industry, llm_client, metrics, rag

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = {"apparel": os.path.join(ROOT, "data", "_ground_truth.csv"),
      "food": os.path.join(ROOT, "data", "_ground_truth_food.csv")}

#: 意图红线的两条底线。
#: 拒答率（业务问句被判 offtopic/chat）必须为 0——这是最伤的一件事：
#: 用户问了店里的事，系统回「这个问题我答不了」，三次就不再用。
#: 准确率留 4 个点的余量，用来吸收问法本身的歧义（「退货率高吗」既可当
#: 概览也可当判断），但不再是「全对才算过」——全对只能靠把语料写简单。
INTENT_MIN_RATE = 0.96
INTENT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intent_cases.csv")

#: 派生用的真实口语前后缀。手写语料是骨架，这一层是压力：
#: 老板真开口时不会只说 CSV 里那几百句，前面常带称呼和客套，后面常带语气词。
#: 6 种组合（含原句）把每次评测的量级从「几百条」抬到「上千条」——
#: 拒答率这种比例指标，几百条的样本连一次退化都测不准。
INTENT_PRE = ("", "帮我看看，", "问一下，")
INTENT_SUF = ("", "呢")


def _intent_variants(q: str):
    """原句 + 5 种派生。前后缀都取自真实对话，不是随机字符串。"""
    for pre in INTENT_PRE:
        for suf in INTENT_SUF:
            v = f"{pre}{q}{suf}".strip()
            if v != q:
                yield v


def _intent_hit(got: str, accept) -> bool:
    """判「这次算不算答对」。

    两个口径上的处理，都是被真实问法逼出来的：
      ① 越界类（offtopic）和闲聊类（chat）合并成一个桶。它们的区别只是
         「是不是寒暄」，对商家来说是同一件事——这句话不该由销售助手回答。
         加了「你好，」前缀的越界句被判 chat，不算答错。
      ② 拒答只看业务句。业务句落到 offtopic/chat 才是事故。
    """
    if got in accept:
        return True
    return accept[0] in ("offtopic", "chat") and got in ("offtopic", "chat")


def load_intent_cases(key: str):
    """读 tests/intent_cases.csv：一行一个真实问法，accept 用 | 分隔可接受意图。

    放在 CSV 里而不是写死在代码里，是为了让「加一条真实问法」的成本
    降到改一行——语料能长大，红线才有意义。
    """
    import csv
    with open(INTENT_CSV, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["industry"] == key]
    out = []
    for r in rows:
        accept = [x.strip() for x in (r["accept"] or "").split("|") if x.strip()]
        if r["question"].strip() and accept:
            out.append((r["question"].strip(), accept, (r.get("note") or "").strip()))
    return out

def hr(t):
    print("\n" + "─" * 68)
    print(t)
    print("─" * 68)


def run(key: str = "apparel") -> dict:
    """跑一个行业的全套检查，返回关键指标（供跨行业对比表用）。"""
    out = {"key": key}
    raw, label = data_loader.load_demo(key)
    demo_name = os.path.basename(data_loader.DEMOS.get(key, data_loader.DEMOS["apparel"])[0])
    ds = data_loader.build_dataset(source=raw, filename=demo_name)
    df, rep = ds["df"], ds["report"]
    det = ds["industry"]
    prof = industry.active()
    labels = prof.labels
    P, PR = labels["problem"], labels["problem_rate"]

    hr(f"【{prof.name}】1. 数据集与行业识别")
    print(f"  记录 {rep['rows']:,} 条 · {P} {rep['returns']:,} 条 · {PR} {rep['return_rate']}%")
    print(f"  周期 {rep['periods']} · {labels['item']} {rep['products']} 个")
    print(f"  低置信样本 {rep['low_conf']} 条（{rep['low_conf']/max(1,rep['returns'])*100:.1f}%）"
          f" · 混因 {rep['mixed']} 条")
    print(f"  行业识别：{det['key']}（{det['name']}）· 置信度 {det['confidence']:.2f}"
          f" · 依据 {det['decided_by']} · {det['evidence']}")
    out["industry"] = (det["key"], det["confidence"])
    assert det["key"] == key, f"行业应识别为 {key}，实际 {det['key']}"

    gt_path = GT.get(key)
    if gt_path and os.path.exists(gt_path):
        gt = pd.read_csv(gt_path, encoding="utf-8-sig", dtype=str)
        m = df.merge(gt, left_on="order_id", right_on="订单编号", how="inner")
        acc = (m["归因"] == m["真值归因"]).mean() * 100
        if "真值候选" in m.columns:
            loose = m.apply(lambda r: r["归因"] in str(r["真值候选"]).split("|"), axis=1).mean() * 100
        else:
            loose = acc
        # 子维度只在「真值里写了子类」的行上算。没写（比如混因句）就是不可判，
        # 把它算成答错会把准确率稀释成一个没意义的数字。
        has_sub = m.get("真值子类", pd.Series([""] * len(m))).fillna("").str.strip().ne("")
        sub = ((m.loc[has_sub, "归因子类"] == m.loc[has_sub, "真值子类"]).mean() * 100
               if has_sub.any() else None)
        hr(f"【{prof.name}】2. 归因准确率（对标注真值）")
        print(f"  样本 {len(m):,} 条")
        print(f"  主因 Top-1 严格一致率 : {acc:.2f}%")
        print(f"  主因落在可接受集合内  : {loose:.2f}%（真实差评里两成会同时抱怨两件事，"
              f"只认一个答案会把「答对另一件」算成错）")
        if sub is not None:
            print(f"  子维度 Top-1 一致率   : {sub:.2f}%（可判样本 {int(has_sub.sum())} 条）")
        per = []
        for code in classifier.REASON_ORDER:
            g = m[m["真值归因"] == code]
            if len(g) == 0:
                continue
            per.append((classifier.REASON_DEFS[code]["name"], len(g),
                        (g["归因"] == code).mean() * 100))
        print("\n  分原因召回：")
        for name, n, a in per:
            bar = "█" * int(a / 4)
            print(f"    {name:<14} n={n:<4} {a:5.1f}%  {bar}")
        out["acc"] = (round(acc, 2), round(loose, 2))

        # 两段式归因的分工：规则答有把握的，模型接剩下的
        from core import learned
        mdl = learned.get()
        if mdl is not None:
            ret = df[df["is_return"]]
            n_rule = int((ret["归因依据"] == "rule").sum())
            n_model = int((ret["归因依据"] == "model").sum())
            meta = learned.meta()
            print(f"\n  归因分工：规则 {n_rule:,} 条（{n_rule / max(1, n_rule + n_model) * 100:.1f}%）"
                  f" · 模型 {n_model:,} 条")
            print(f"  模型：字符 n-gram + 规则特征 → 线性 SVM · 训练 {meta.get('n_train', 0):,} 条"
                  f" · 分组 5 折 {meta.get('grouped_cv_acc', 0):.2f}%"
                  f" · 温度 T={meta.get('temperature')}")
            print("  注：演示集由模板生成，同句式会被合并，准确率是这份数据的上限，"
                  "\n      不代表真实商家数据上的水平；可复现的对比过程见 tools/experiment.py。")
        else:
            print(f"\n  学习层未启用：{learned.skip_reason() or 'ZY_MODEL=0 或模型文件缺失'}"
                  f"——本条行业走纯规则，属预期")
    else:
        print("  （无标注真值文件，跳过准确率）")

    ag = agent.StoreAgent(df, rag.build(df))
    ag.report = rep
    a, b = ag.baseline, ag.current

    hr(f"【{prof.name}】3. 主因迁移")
    cmp_ = metrics.compare_periods(df, a, b)
    print(f"  {a} 主因：{cmp_['top_from']['name']}")
    print(f"  {b} 主因：{cmp_['top_to']['name']}")
    print(f"  判定迁移：{'是' if cmp_['shifted'] else '否'}")
    for r in cmp_["rows"][:5]:
        print(f"    {r['name']:<14} {r['a_share']:5.1f}% → {r['b_share']:5.1f}%  ({r['delta_pt']:+.1f} pt)")
    out["shift"] = cmp_["shifted"]

    hr(f"【{prof.name}】4. 对照实验")
    ab = metrics.ab_result(df)
    if ab:
        rn = ab["reason_name"]
        print(f"  A 原方案     n={ab['a']['n']:<5} {rn} {PR} {ab['a']['rate']}%  95%CI {ab['a']['ci']}")
        print(f"  B 改进后     n={ab['b']['n']:<5} {rn} {PR} {ab['b']['rate']}%  95%CI {ab['b']['ci']}")
        print(f"  差值 {ab['delta_pt']} pt")
        assert ab["delta_pt"] < 0, "B 组应低于 A 组"
    else:
        print(f"  数据集没有对照实验（或当前档案 ab_reason 为空：{prof.ab_reason}），跳过"
              f"——此时财务测算会用保守假设并在界面上注明")

    hr(f"【{prof.name}】5. 财务模型自洽性")
    base = metrics.kpi(df, b)
    fin = metrics.finance_model(df, b, 5.0)
    lhs = fin["monthly_saving"]
    rhs = sum(fin["saving_detail"].values())
    print(f"  月节省合计 {lhs:,.2f} = 四项之和 {rhs:,.2f}   {'一致' if abs(lhs - rhs) < 0.02 else '不一致'}")
    assert abs(lhs - rhs) < 0.02
    assert abs(fin["unit_cost"]["total"] - sum(
        fin["unit_cost"][k] for k in ("ship_cost", "pack_cost", "depr_cost", "cs_cost"))) < 0.02

    prev = -1
    for d in (1, 2, 3, 4, 5, 6, 8):
        m2 = metrics.finance_model(df, b, d)
        assert m2["monthly_saving"] > prev, "节省应随降幅单调递增"
        prev = m2["monthly_saving"]
    print("  单调性：降幅 1→8 个点，月节省单调递增  通过")

    metrics.sensitivity(df, b)
    print(f"  基线{PR} {base['return_rate']}% · {labels['loss']} {base['loss_per_return']} 元")
    print(f"  降 5 个点：月省 {fin['monthly_saving']:,.0f} 元 · "
          f"净收益 {fin['monthly_net']:,.0f} 元 · 回本 {fin['payback_months']} 月")

    hr(f"【{prof.name}】6. 混合检索可复现性")
    r = ag.rag
    r.enable_dense()          # 对照实验才需要稠密路；生产默认只走 BM25
    print(f"  索引 {r.info()}")
    # 用数据里真实存在的一句评价当 query，避免「查不到所以两次都为空」的假一致
    probe = str(df[df["is_return"]]["review"].iloc[0])[:12]
    a1 = r.search(probe, topk=5)
    a2 = r.search(probe, topk=5)
    same = [x["order_id"] for x in a1] == [x["order_id"] for x in a2]
    print(f"  query「{probe}」两次结果一致：{'是' if same else '否'}（命中 {len(a1)} 条）")
    assert same
    assert a1, "检索不该一条都召不回"
    for h in a1[:3]:
        print(f"    {h['score']:.4f}  {h['label_name']:<14} {h['review'][:30]}")

    hr(f"【{prof.name}】7. 建议库完整性")
    missing = [c for c in classifier.REASON_ORDER if c not in advice.ADVICE]
    print(f"  {len(classifier.REASON_ORDER)} 类原因建议覆盖："
          f"{'全覆盖' if not missing else '缺 ' + str(missing)}")
    assert not missing
    for code in classifier.REASON_ORDER[:3]:
        ad = advice.for_reason(code, ab)
        eff = ad.get("effect") or {}
        print(f"  {ad['title'][:26]:<28} 效果依据：{eff.get('basis', 'none')}")

    cases = load_intent_cases(key)
    # 每条派生 5 个变体（6 种组合里去掉「原句」那一格）。
    n_var = len(cases) * (len(INTENT_PRE) * len(INTENT_SUF) - 1)
    hr(f"【{prof.name}】8. 意图路由（手写语料 {len(cases)} 条 → 派生 {n_var} 条）")
    # 这一节的红线不是「全对」——问法本身有歧义（「退货率高吗」既可以当概览
    # 也可以当判断），所以每条允许一组可接受意图。真正不许发生的是这两件：
    #   ① 该答的判成 offtopic/chat（拒答）；
    #   ② 拒答率不为 0。
    # 之前只用 16 条书面问法，命中 100%，而真实口语问句里 12 条有 8 条被拒——
    # 100% 这个数字本身没有意义，因为它只证明了「语料是我挑的」。
    # 现在两层：手写语料给「问法覆盖」，派生语料给「同一句话换个说法还认不认」。
    # 67% 那种退化无论出现在哪一层，都会当场失败。
    def _run(items):
        """跑一批问句，返回 (命中数, 总数, 未命中明细, 误拒明细, 分意图表)。"""
        okn, wrong, rejected, per = 0, [], [], {}
        for q, accept in items:
            try:
                got = ag.ask(q)["intent"]
            except Exception as e:  # noqa: BLE001
                got = f"异常 {e.__class__.__name__}: {e}"
            bucket = per.setdefault(accept[0], {"n": 0, "ok": 0})
            bucket["n"] += 1
            if _intent_hit(got, accept):
                okn += 1
                bucket["ok"] += 1
            else:
                wrong.append((q, accept, got))
            if accept[0] not in ("offtopic", "chat") and got in ("offtopic", "chat"):
                rejected.append(q)
        return okn, len(items), wrong, rejected, per

    okn, total, wrong, rejected, per = _run([(q, a) for q, a, _n in cases])

    print(f"  {'意图':<14}{'条数':>5}{'命中':>5}{'通过率':>8}")
    for k in sorted(per, key=lambda x: -per[x]["n"]):
        b = per[k]
        print(f"  {k:<14}{b['n']:>5}{b['ok']:>5}{b['ok'] / b['n'] * 100:>7.0f}%")
    print(f"  手写语料：命中 {okn}/{total} = {okn / total * 100:.1f}%"
          f" · 误拒 {len(rejected)} = {len(rejected) / total * 100:.1f}%")

    # 派生层：同一句话前面加「帮我看看，」「问一下，」，后面加「呢」。
    # 这不是为了刷条数——「现在」「最近」这类词曾经就因为多了两个字，
    # 把已经解析到商品的问题压成概览（见 core/agent.py INTENTS 注释）。
    var_items = []
    for q, accept, _note in cases:
        for v in _intent_variants(q):
            var_items.append((v, accept))
    v_ok, v_total, v_wrong, v_rejected, _per = _run(var_items)
    print(f"  派生语料：命中 {v_ok}/{v_total} = {v_ok / v_total * 100:.1f}%"
          f" · 误拒 {len(v_rejected)} = {len(v_rejected) / v_total * 100:.1f}%")
    if wrong:
        print("  手写语料未命中（前 8 条）：")
        for q, accept, got in wrong[:8]:
            print(f"    「{q}」期望 {'/'.join(accept)}，实际 {got}")
    if v_wrong:
        print("  派生语料未命中（前 8 条，看是不是加两个字就换答案）：")
        for q, accept, got in v_wrong[:8]:
            print(f"    「{q}」期望 {'/'.join(accept)}，实际 {got}")

    assert not rejected, (
        f"手写语料里业务问句被判越界 {len(rejected)} 条，拒答率必须为 0：{rejected[:6]}")
    assert not v_rejected, (
        f"派生语料里业务问句被判越界 {len(v_rejected)} 条，拒答率必须为 0：{v_rejected[:6]}")
    assert okn >= total * INTENT_MIN_RATE, (
        f"手写语料意图准确率 {okn / total * 100:.1f}% 低于 {INTENT_MIN_RATE * 100:.0f}% 底线"
        f"（未命中 {len(wrong)} 条，见上方明细）")
    assert v_ok >= v_total * INTENT_MIN_RATE, (
        f"派生语料意图准确率 {v_ok / v_total * 100:.1f}% 低于 {INTENT_MIN_RATE * 100:.0f}% 底线"
        f"（未命中 {len(v_wrong)} 条，见上方明细）")
    out["intent"] = f"{okn}/{total}"
    out["intent_variant"] = f"{v_ok}/{v_total}"
    out["reject_rate"] = f"{len(rejected) / total * 100:.1f}%"
    out["reject_rate_variant"] = f"{len(v_rejected) / v_total * 100:.1f}%"

    hr(f"【{prof.name}】9. 润色层闸门（不联网，只验校验逻辑）")
    # 润色层的存在意义是「换个说法」，不是「多算一个数」。这一节把它必须拒绝的
    # 几种典型输出逐条跑一遍——数字闸门不能用「模型应该不会吧」来保证。
    blocks = [
        {"t": "h", "v": f"{b} 期{P}诊断"},
        {"t": "chips", "v": [{"k": PR, "v": "43.55%", "tone": "amber"}]},
        {"t": "p", "v": f"本期共 1720 单，{P} 749 单。最大头是「{classifier.REASON_ORDER[0]}」，占 39.8%。"},
        {"t": "table", "v": {"head": ["原因", labels["problem_orders"]],
                             "rows": [["最大头", "310"]]}},
    ]
    facts = llm_client.facts_from_blocks(blocks, f"为什么{P}这么多", "overview", b)
    allowed = llm_client._allowed_numbers(facts)
    print(f"  事实包条目 {len(facts['已算好的结论'])} 行，可用数字 {len(allowed)} 个")
    assert "39.8" in allowed and "1720" in allowed, "事实包应含全部已展示数字"

    good = f"{b} 期{PR} 43.55%，1720 单里{P} 749 单，最大头占 39.8%。"
    assert not [n for n in llm_client._numbers(good) if n not in allowed], "合规文案不应被拦"
    print("  合规文案（数字全部来自事实包）  放行")

    for bad_text, why in [
        (f"{b} 期{PR} 43.55%，比上期下降了 12.6 个百分点。", "凭空多出 12.6"),
        ("最大的一类占了四成。", "中文数词「四成」"),
        ("问题单里百分之三十五是同一类。", "中文数词「百分之三十五」"),
    ]:
        hit = [n for n in llm_client._numbers(bad_text) if n not in allowed]
        cn = llm_client._CN_PCT_RE.findall(bad_text)
        blocked = bool(hit or cn)
        print(f"  {'拦截' if blocked else '漏过'}  {bad_text}   ← {why}")
        assert blocked, f"闸门漏过：{bad_text}"
    print("  三类违规输出全部拦截，退回模板文案")

    # ---------------------------------------------------------------- 学习层
    hr(f"【{prof.name}】10. 学习层守门（不是测准确率，是测「不许它编、不许它越界」）")
    from core import learned  # noqa: E402  (只在需要时导入，避免纯规则模式下也去读模型)

    mdl = learned.get()
    if mdl is None:
        print(f"  学习层未启用：{learned.skip_reason() or 'ZY_MODEL=0 或模型文件缺失'}")
        print("  → 归因退回纯规则，属预期（见 core/learned.py 的行业门控）")
    else:
        meta = mdl.info()
        assert meta["classes"] == len(classifier.REASON_ORDER), \
            f"类别数应为 {len(classifier.REASON_ORDER)}，实际 {meta['classes']}"
        assert meta["features"] == meta["text_features"] + learned.N_RULE, \
            "特征数应等于文本桶数 + 规则特征数"
        print(f"  模型自洽：{meta['classes']} 类 · 文本特征 {meta['text_features']} · "
              f"总特征 {meta['features']} · 门控 {meta['gate']}")

        # (a) 证据必须出自原文。哈希冲突最容易在这里出问题：
        #     早期版本用「桶 → 代表片段」反查，报出过原文里根本没有的「小了掉」。
        ret = df[df["is_return"]]
        bad, seen = [], 0
        cat1 = str(df["cat1"].iloc[0])
        for tx, co in zip(ret["review"].astype(str), ret["coarse_reason"].fillna("").astype(str)):
            res = classifier.classify(tx, co, cat1=cat1)
            if res["decided_by"] != "model":
                continue
            seen += 1
            for term in res["model_terms"]:
                if term not in tx:
                    bad.append((tx, term))
            if seen >= 400:
                break
        print(f"  证据出自原文：抽查 {seen} 条模型判定，超纲片段 {len(bad)} 个")
        assert not bad, f"模型报出了原文里没有的片段：{bad[:3]}"

        # (b) 覆盖率闸门。模型没见过的措辞，文本特征会几乎全空，
        #     这时它的判断没有依据，必须让回规则。
        alien = "鰉鱻麤龘靐齉爩" * 2
        cov = mdl.coverage(mdl.analyze(alien))
        res = classifier.classify(alien, "", cat1=cat1)
        print(f"  生僻措辞：覆盖率 {cov:.2f} · 判定来源 {res['decided_by']}"
              f"（覆盖率 < {classifier.MODEL_MIN_COVERAGE:.2f} 时必须回规则）")
        assert cov < classifier.MODEL_MIN_COVERAGE, "这句本该是模型没见过的措辞"
        assert res["decided_by"] == "rule", "覆盖率不足时不该听模型的"

        # (c) 判定可复现：同一句跑两次必须一模一样（这是选规则主导的全部理由）
        one = ret["review"].iloc[0]
        ra = classifier.classify(one, "", cat1=cat1)
        rb = classifier.classify(one, "", cat1=cat1)
        assert (ra["label"], ra["confidence"], ra["decided_by"]) == \
               (rb["label"], rb["confidence"], rb["decided_by"]), "同一输入两次判定不一致"
        print(f"  可复现：{ra['name']} · {ra['confidence']} · 由{ra['decided_by']}判定（两次一致）")

        # (d) 关得掉。模型文件坏了、或者想对比纯规则，都必须能整体退回去。
        old = learned._OFF
        try:
            learned._OFF = True
            off = classifier.classify(one, "", cat1=cat1)
            assert off["decided_by"] == "rule", "关掉学习层后不该再有 model 判定"
        finally:
            learned._OFF = old
        print("  降级：ZY_MODEL=0 时整体退回纯规则，不抛异常")

    return out


def cross(summary: list) -> None:
    """跨行业对比表。这张表是「一套骨架、多份档案」最直接的证据。"""
    hr("11. 跨行业一致性（同一套代码、同一套检查）")
    print(f"  {'行业':<10}{'识别':<8}{'置信':<8}{'主因Top-1':<12}{'可接受集':<10}"
          f"{'迁移':<6}{'意图':<10}{'派生':<10}{'误拒':<6}")
    for s in summary:
        k, conf = s.get("industry", ("", 0))
        acc = s.get("acc") or ("—", "—")
        # 意图两列都摆出来：手写语料证明「问法覆盖了」，派生语料证明
        # 「同一句话换个说法还认得出」。只放一列会被误读成挑过的样本。
        print(f"  {k:<10}{'自动' if k == s['key'] else '手工':<8}{conf:<8.2f}"
              f"{str(acc[0]) + '%':<12}{str(acc[1]) + '%':<10}"
              f"{'是' if s.get('shift') else '否':<8}{s.get('intent', ''):<10}"
              f"{s.get('intent_variant', ''):<10}{s.get('reject_rate', ''):<6}")
    keys = [s["key"] for s in summary]
    if len(keys) > 1:
        print(f"\n  两套档案的原因体系不同：")
        for k in keys:
            p = industry.get(k)
            print(f"    {k:<10}{len(p.reason_order)} 类 · "
                  f"{'、'.join(p.reason_name(c) for c in p.reason_order[:4])}…")
        print("  但上面的检查全部同一套代码通过——换行业只换档案，不动算法。")


def main(keys=None):
    keys = keys or ["apparel", "food"]
    summary = []
    try:
        for k in keys:
            summary.append(run(k))
    finally:
        industry.set_active(industry.get("apparel"))   # 跑完恢复默认行业
    if len(summary) > 1:
        cross(summary)
    print("\n全部检查通过。\n")


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if not a.startswith("-")]
    main(arg or None)
