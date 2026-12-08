"""
自检与评测。跑完输出一张表，数字都可以直接抄进项目报告书。

用法：
    python -m tests.eval

覆盖：
    1. 归因准确率（对 data/_ground_truth.csv）
    2. 子维度一致率
    3. 主因迁移判定
    4. A/B 实测与区间
    5. 财务模型自洽性（单调性、恒等式）
    6. 混合检索的可复现性（同一 query 两次结果一致）
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from core import advice, agent, classifier, data_loader, llm_client, metrics, rag

GT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "_ground_truth.csv")


def hr(t):
    print("\n" + "─" * 68)
    print(t)
    print("─" * 68)


def main():
    ds = data_loader.build_dataset()
    df = ds["df"]
    rep = ds["report"]

    hr("1. 数据集")
    print(f"  记录 {rep['rows']:,} 条 · 退货 {rep['returns']:,} 条 · 退货率 {rep['return_rate']}%")
    print(f"  周期 {rep['periods']} · 商品 {rep['products']} 个")
    print(f"  低置信样本 {rep['low_conf']} 条（{rep['low_conf']/max(1,rep['returns'])*100:.1f}%）"
          f" · 混因 {rep['mixed']} 条")

    if os.path.exists(GT):
        gt = pd.read_csv(GT, encoding="utf-8-sig", dtype=str)
        m = df.merge(gt, left_on="order_id", right_on="订单编号", how="inner")
        acc = (m["归因"] == m["真值归因"]).mean() * 100
        sub = (m["归因子类"] == m["真值子类"]).mean() * 100
        hr("2. 归因准确率（对标注真值）")
        print(f"  样本 {len(m):,} 条")
        print(f"  九类主因 Top-1 准确率 : {acc:.2f}%")
        print(f"  子维度 Top-1 一致率   : {sub:.2f}%")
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
            print(f"    {name:<12} n={n:<4} {a:5.1f}%  {bar}")
    else:
        print("  （无标注真值文件，跳过准确率）")

    hr("3. 主因迁移")
    cmp_ = metrics.compare_periods(df, "P1", "P3")
    print(f"  P1 主因：{cmp_['top_from']['name']}")
    print(f"  P3 主因：{cmp_['top_to']['name']}")
    print(f"  判定迁移：{'是' if cmp_['shifted'] else '否'}")
    for r in cmp_["rows"][:5]:
        print(f"    {r['name']:<12} {r['a_share']:5.1f}% → {r['b_share']:5.1f}%  ({r['delta_pt']:+.1f} pt)")

    hr("4. 第 7 周 A/B")
    ab = metrics.ab_result(df)
    if ab:
        print(f"  A 原话术       n={ab['a']['n']:<5} 尺码退货率 {ab['a']['rate']}%  95%CI {ab['a']['ci']}")
        print(f"  B 加尺码提示   n={ab['b']['n']:<5} 尺码退货率 {ab['b']['rate']}%  95%CI {ab['b']['ci']}")
        print(f"  差值 {ab['delta_pt']} pt")
        assert ab["delta_pt"] < 0, "B 组应低于 A 组"
    else:
        print("  数据集没有 A/B 分组，跳过")

    hr("5. 财务模型自洽性")
    base = metrics.kpi(df, "P3")
    fin = metrics.finance_model(df, "P3", 5.0)
    lhs = fin["monthly_saving"]
    rhs = sum(fin["saving_detail"].values())
    print(f"  月节省合计 {lhs:,.2f} = 四项之和 {rhs:,.2f}   {'一致' if abs(lhs - rhs) < 0.02 else '不一致'}")
    assert abs(lhs - rhs) < 0.02
    assert abs(fin["unit_cost"]["total"] - sum(
        fin["unit_cost"][k] for k in ("ship_cost", "pack_cost", "depr_cost", "cs_cost"))) < 0.02

    prev = -1
    for d in (1, 2, 3, 4, 5, 6, 8):
        m = metrics.finance_model(df, "P3", d)
        assert m["monthly_saving"] > prev, "节省应随降幅单调递增"
        prev = m["monthly_saving"]
    print("  单调性：降幅 1→8 个点，月节省单调递增  通过")

    rows = metrics.sensitivity(df, "P3")
    print(f"  基线退货率 {base['return_rate']}% · 单笔损耗 {base['loss_per_return']} 元")
    print(f"  降 5 个点：月省 {fin['monthly_saving']:,.0f} 元 · "
          f"净收益 {fin['monthly_net']:,.0f} 元 · 回本 {fin['payback_months']} 月")

    hr("6. 混合检索可复现性")
    r = rag.build(df)
    r.ensure_dense()          # 稠密索引在后台线程建，检查前先等它建完
    print(f"  索引 {r.info()}")
    a1 = r.search("尺码偏小穿过紧", topk=5)
    a2 = r.search("尺码偏小穿过紧", topk=5)
    same = [x["order_id"] for x in a1] == [x["order_id"] for x in a2]
    print(f"  同一 query 两次结果一致：{'是' if same else '否'}")
    assert same
    for h in a1[:3]:
        print(f"    {h['score']:.4f}  {h['label_name']:<10} {h['review'][:30]}")

    hr("7. 建议库完整性")
    missing = [c for c in classifier.REASON_ORDER if c not in advice.ADVICE]
    print(f"  九类原因建议覆盖：{'全覆盖' if not missing else '缺 ' + str(missing)}")
    assert not missing
    sized = advice.for_reason("SIZE", ab)
    print(f"  尺码建议效果依据：{sized['effect']['basis']} · {sized['effect'].get('note', '')[:40]}")
    logi = advice.for_reason("LOGISTICS", ab)
    print(f"  物流建议效果依据：{logi['effect']['basis']}（历史观测，非随机对照）")

    hr("8. 意图路由")
    ag = agent.StoreAgent(df, r)
    ag.report = rep
    cases = [
        ("为什么皮衣退货高？", "why"),
        ("主因是怎么变的？", "compare"),
        ("能省多少钱？", "finance"),
        ("我现在该改哪里？", "advice"),
        ("看看尺码的差评原文", "evidence"),
        ("第7周话术有效吗", "ab"),
        ("你的数据哪来的", "dataset"),
        ("你能做什么", "capability"),
        # 命中 why 的词但没有商品/原因实体，应退到整体概览而不是抛异常
        ("为什么退货这么多", "overview"),
        ("退货率高吗", "overview"),
        # 范围闸门：与项目无关的问题不硬答，打招呼也不冷处理
        ("今天天气怎么样", "offtopic"),
        ("帮我写一首诗", "offtopic"),
        ("股票明天涨吗", "offtopic"),
        ("帮我优化一下代码", "offtopic"),
        ("你好", "chat"),
        ("谢谢", "chat"),
    ]
    ok = 0
    for q, want in cases:
        try:
            got = ag.ask(q)["intent"]
        except Exception as e:  # noqa: BLE001
            got = f"异常 {e.__class__.__name__}: {e}"
        flag = "OK " if got == want else "!! "
        ok += got == want
        print(f"  {flag}{q:<20} → {got}")
    print(f"  命中 {ok}/{len(cases)}")
    assert ok == len(cases), "意图路由未全覆盖"

    hr("9. 润色层闸门（不联网，只验校验逻辑）")
    # 润色层的存在意义是「换个说法」，不是「多算一个数」。这一节把它必须拒绝的
    # 几种典型输出逐条跑一遍——数字闸门不能用「模型应该不会吧」来保证。
    blocks = [
        {"t": "h", "v": "P3 期退货诊断"},
        {"t": "chips", "v": [{"k": "退货率", "v": "43.55%", "tone": "amber"}]},
        {"t": "p", "v": "本期共 1720 单，退货 749 单。最大头是「尺码预期偏差」，占 39.8%。"},
        {"t": "table", "v": {"head": ["原因", "退货单"], "rows": [["尺码预期偏差", "310"]]}},
    ]
    facts = llm_client.facts_from_blocks(blocks, "为什么退货这么多", "overview", "P3")
    allowed = llm_client._allowed_numbers(facts)
    print(f"  事实包条目 {len(facts['已算好的结论'])} 行，可用数字 {len(allowed)} 个")
    assert "39.8" in allowed and "1720" in allowed, "事实包应含全部已展示数字"

    good = "P3 期退货率 43.55%，1720 单里退了 749 单，最大头是「尺码预期偏差」，占 39.8%。"
    assert not [n for n in llm_client._numbers(good) if n not in allowed], "合规文案不应被拦"
    print("  合规文案（数字全部来自事实包）  放行")

    for bad_text, why in [
        ("P3 期退货率 43.55%，比上期下降了 12.6 个百分点。", "凭空多出 12.6"),
        ("尺码问题占了四成，是最大头。", "中文数词「四成」"),
        ("退货单里百分之三十五是尺码问题。", "中文数词「百分之三十五」"),
    ]:
        hit = [n for n in llm_client._numbers(bad_text) if n not in allowed]
        cn = llm_client._CN_PCT_RE.findall(bad_text)
        blocked = bool(hit or cn)
        print(f"  {'拦截' if blocked else '漏过'}  {bad_text}   ← {why}")
        assert blocked, f"闸门漏过：{bad_text}"
    print("  三类违规输出全部拦截，退回模板文案")

    print("\n全部检查通过。\n")


if __name__ == "__main__":
    main()
