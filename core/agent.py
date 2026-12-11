"""
商家端 Agent 编排。

结构上是一个很小的 ReAct：先用规则做意图识别，再调对应的工具函数（全是确定性
计算），最后把结果组织成对话块 + 一张回执。大模型在这里是可选的外围，只负责
把结论换个说法（core/llm_client.py），不参与任何判定。

为什么意图识别不用大模型
    商家的问题集中在十来种句式里，「为什么这款退货高」「能省多少钱」「怎么改」
    用关键词加实体抽取就够，而且出错时能定位到是哪条规则没覆盖。用大模型做意图
    分类，一旦分错，后面调用的工具全错，现场还没法解释为什么。
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core import advice as advice_mod
from core import classifier, industry, llm_client, metrics
from core import multidispatch as multi

PCT = lambda v: f"{v:.1f}%"
MONEY = lambda v: f"{v:,.0f} 元"


# --------------------------------------------------------------------- 对话块
def p(v: str) -> dict:
    return {"t": "p", "v": v}


def h(v: str) -> dict:
    return {"t": "h", "v": v}


def ul(items: List[str]) -> dict:
    return {"t": "ul", "v": [i for i in items if i]}


def kv(pairs: List[Tuple[str, str]]) -> dict:
    return {"t": "kv", "v": [[k, v] for k, v in pairs]}


def quote(text: str, meta: str) -> dict:
    return {"t": "quote", "v": {"text": text, "meta": meta}}


def chips(items: List[Tuple[str, str, str]]) -> dict:
    return {"t": "chips", "v": [{"k": k, "v": v, "tone": t} for k, v, t in items]}


def table(head: List[str], rows: List[List[str]],
          items: Optional[List[dict]] = None) -> dict:
    """
    items 与 rows 一一对应，是这一行「点开看什么」的坐标，
    前端据此在右侧回执栏拉详情。没有 items 的表就是只读表。
    """
    v = {"head": head, "rows": rows}
    if items:
        v["items"] = items
    return {"t": "table", "v": v}


def note(v: str) -> dict:
    return {"t": "note", "v": v}


def _chan_text(hit: dict) -> str:
    """证据的分数来源。稠密路关掉时只写 BM25——写「向量 0.000」会让人以为那条被算了零分。"""
    ch = hit.get("channels") or {}
    out = f"BM25 {ch.get('bm25', 0):.3f}"
    if ch.get("dense") is not None:
        out += f" · 向量 {ch['dense']:.3f}"
    return out


# --------------------------------------------------------------------- 意图词典
INTENTS: List[Tuple[str, List[str], float]] = [
    ("capability", ["你能做什么", "你会什么", "有什么功能", "怎么用", "使用说明", "帮我做", "你是谁"], 3.0),
    ("dataset", ["数据来源", "数据从哪", "数据哪来", "爬", "上传", "样本", "多少条", "口径", "数据集", "替换"], 2.2),
    ("ab", ["试运行", "a/b", "ab 测试", "对照", "验证", "有没有用", "有效吗", "实验"], 2.6),
    ("finance", ["能省", "省多少", "值不值", "利润", "财务", "回本", "投入", "roi", "成本", "赚", "划算", "商业价值", "多少钱"], 2.6),
    ("compare", ["变化", "变动", "怎么变", "为什么变", "变了", "对比", "比上", "之前", "上周",
                 "迁移", "转向", "以前", "趋势", "主因", "换成", "转成", "结构", "哪一期"], 2.4),
    ("advice", ["怎么改", "怎么办", "建议", "话术", "措施", "整改", "优化", "如何降", "怎么降",
                "改进", "改哪", "该改", "先改", "动哪", "优先", "从哪下手",
                # 「哪类最花钱」问的是「按损耗排个序」，rank_by_impact 正好答这个。
                # 之前这条落到 evidence（因为句子里有「差评」），答成了一串无关原话。
                "最花钱", "最费钱", "哪类最", "哪个最", "最大头", "占最多"], 2.4),
    # 「差评」曾被放进 evidence 词表，结果奶茶店的「为什么差评这么多」被判成
    # 「查证据」——因为「差评」是任何评价类问题都会出现的词，不指向具体意图。
    # 现在只留真正指向「给我看原文」的说法。
    ("evidence", ["原文", "证据", "原话", "评论", "举例", "抽样", "几条", "给我看",
                  "具体说", "样本"], 2.0),
    ("why", ["为什么", "原因", "为啥", "怎么会", "哪来的", "归因"], 1.8),
    ("overview", ["整体", "情况", "看板", "概览", "现在", "最近", "怎么样", "多少"], 1.2),
]

# 原因词典（「为什么太甜」里的「太甜」要落到哪个原因）不再写死在这里，
# 改由行业档案的 lexicon 现算——见 StoreAgent._build_reason_hints。
# 写死的版本只认得尺码、色差、掉毛，换成奶茶店就全瞎了。

# --------------------------------------------------------------------- 范围判定
# 「现在」「最近」「怎么样」这类词任何话题都会出现，单靠它们不足以说明
# 用户在问这家店的数据。把它们排除后剩下的词才算业务信号。
GENERIC_KW = {"现在", "最近", "怎么样", "多少", "情况", "整体", "概览",
              "为什么", "为啥", "原因", "怎么会", "怎么", "如何",
              "怎么办", "建议", "优化", "改进", "措施", "帮忙"}

# 通用零售业务词：不分行业都用得上。行业专属的那批（服装「尺码/色差」、
# 茶饮「太甜/冰块」）在档案的 domain_kw 里，构造 StoreAgent 时并进来，
# 所以这一层不需要知道世界上有哪些行业。
DOMAIN_KW = sorted(
    {k for _, kws, _ in INTENTS for k in kws if k not in GENERIC_KW}
    | {"订单", "店", "门店", "店铺", "卖家", "商家", "买家", "客户", "客服",
       "售后", "投诉", "差评", "好评", "评价", "评分", "退款", "数据", "周期",
       "这周", "上周", "本周", "生意", "经营", "销售", "业绩", "营业额",
       "gmv", "毛利", "利润", "成本", "单量"}
)

# 短语级白名单。理由见 _intent() 里的注释：单词「整体」「情况」在 GENERIC_KW 里
# 被排掉了，只剩它们俩的问法会被误判越界。这里按短语补回来，粒度和上面的
# 单词表正好相反——越具体越安全。
SCOPE_PHRASES = ("整体情况", "总体情况", "大盘", "整体表现", "店里的情况",
                 "店铺情况", "经营情况", "生意怎么样", "现在情况")

# 打招呼、道谢、告别。这些不是业务问题，但也不该当成越界问题冷处理。
CHITCHAT = {
    "greet": ["你好", "您好", "hi", "hello", "在吗", "在么", "嗨", "哈喽",
              "早上好", "上午好", "下午好", "晚上好"],
    "thanks": ["谢谢", "多谢", "感谢", "辛苦了", "麻烦你", "thank"],
    "bye": ["再见", "拜拜", "bye", "晚安"],
    "identity": ["你叫什么", "你是什么", "你是ai", "你是机器人", "你是不是ai",
                 "你用的什么模型", "你是真人", "你有什么用"],
}


def _chitchat_kind(ql: str) -> Optional[str]:
    for kind, kws in CHITCHAT.items():
        if any(k in ql for k in kws):
            return kind
    return None


def _period_key(p: str):
    """P1 < P2 < ... < W7A < W7B。避免「按首次出现排序」把 P1 当成最新周期。"""
    m = re.match(r"^([A-Za-z]*)(\d+)(.*)$", p or "")
    if not m:
        return (9, 0, p or "")
    prefix, num, tail = m.group(1).upper(), int(m.group(2)), m.group(3)
    order = {"P": 0, "W": 1, "": 0}
    return (order.get(prefix, 2), num, tail)


def _sort_periods(ps: List[str]) -> List[str]:
    return sorted(ps, key=_period_key)


# 周期在数据里是代码（P1/P2/W7A），但商家看不懂代码。
# 回答里凡是出现「哪一段数据」，一律换成这个说法；回执里的技术字段仍保留代码，
# 两处都能对得上，调接口和看界面的人才不会各说各的。
PERIOD_CN = {
    "P1": "第1-2周", "P2": "第3-4周", "P3": "第5-6周",
    "W7A": "第7周A组（原话术）", "W7B": "第7周B组（加提示）",
}


def pcn(p) -> str:
    """周期代码转人话。上传的表没有周期字段时，装载层会按周派生 W1/W2…，
    这类通用编号同样要换掉，否则商家会在按钮上看到 W3 这种代号。"""
    s = str(p or "")
    if s in PERIOD_CN:
        return PERIOD_CN[s]
    if s == "ALL":
        return "全部数据"
    m = re.match(r"^W(\d+)$", s)
    if m:
        return f"第{int(m.group(1))}周"
    return s or "当前周期"


def _grams(s: str, n: int = 2) -> set:
    t = re.sub(r"\s+", "", s or "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


class StoreAgent:
    def __init__(self, df: pd.DataFrame, retriever, store_name: Optional[str] = None):
        self.df = df
        self.rag = retriever
        self.profile = industry.active()
        self.store = store_name or f"示例商户 · {self.profile.name}"
        self.periods = _sort_periods([x for x in dict.fromkeys(df["period"].tolist()) if x])
        self.ab_periods = [x for x in self.periods if x.startswith("W7")]
        self.main_periods = [x for x in self.periods if not x.startswith("W7")]
        self.current = self.main_periods[-1] if self.main_periods else (self.periods[-1] if self.periods else "ALL")
        self.baseline = self.main_periods[0] if self.main_periods else self.current
        self.ab = metrics.ab_result(df)

        # 下面三样都跟随行业档案，构造时算一次（档案在会话期内不会变，
        # 变了就是换了数据集，agent 会重建）：
        #   labels       界面用词：退货率 / 差评率，商品 / 菜品
        #   domain_kw    判「这句话是不是在问本店的事」
        #   reason_hints 「为什么太甜这么多」里的「太甜」要能落到某个原因上
        self.labels = self.profile.labels
        self.reason_hints = self._build_reason_hints()
        # 范围判定的词 =  通用零售词 ∪ 档案声明的业务词 ∪ 各原因的高频词。
        # 最后一项很关键：茶饮问「为什么太甜」时，「太甜」不在任何一份静态词表里，
        # 只能从档案的原因词表拿——否则这句话会被判成越界。
        self.domain_kw = sorted(set(DOMAIN_KW)
                                | set(self.profile.domain_kw)
                                | {w for ws in self.reason_hints.values() for w in ws})

    def _build_reason_hints(self) -> Dict[str, List[str]]:
        """从档案词表里挑出「能用来从问句里认出某个原因」的词。

        只留 2 字以上的词：词表里有「沾」「紧」这种单字，放进问句匹配会把
        「今天好紧张」误判成尺码问题。

        上限给到 60 而不是 10，是因为按权重截断会把重要词挤掉——服装的
        「尺码」在 SIZE 里排第 12 位（前面全是「偏小」「小一码」这类更具体的），
        截到 10 个就听不出「尺码的差评原文」问的是哪一类了。词表本身只有
        几十个词，全量匹配的代价可以忽略。
        """
        out: Dict[str, List[str]] = {}
        for code, table in classifier.LEXICON.items():
            words = sorted([w for w in table if isinstance(w, str) and 2 <= len(w) <= 6],
                           key=lambda w: -table[w])[:60]
            if words:
                out[code] = words
        return out

    def _t(self, key: str) -> str:
        """取界面用词。写成方法而不是常量，是因为换行业时 agent 会被重建，
        但即便没重建，档案也是全局的，任何时刻读到的都是当前那一份。"""
        return (self.profile.labels.get(key)
                or self.profile.labels.get("problem") or key)

    # ------------------------------------------------------------------ 实体
    def _resolve_sku(self, q: str) -> Optional[dict]:
        best, best_s = None, 0.0
        for sku, g in self.df.groupby("sku_id"):
            name = str(g["product_name"].iloc[0])
            cat2 = str(g["cat2"].iloc[0])
            target = name + cat2
            ov = len(_grams(q) & _grams(target))
            if not ov:
                continue
            score = ov / max(1, len(_grams(q))) + 0.5 * (cat2 in q)
            if score > best_s:
                best_s = score
                best = {"sku_id": sku, "name": name, "cat2": cat2, "score": round(score, 2)}
        if best and best_s >= 0.20:
            return best
        return None

    def _resolve_reason(self, q: str) -> Optional[str]:
        best, best_hit = None, 0
        for code, kws in self.reason_hints.items():
            hit = sum(1 for k in kws if k in q)
            if hit > best_hit:
                best, best_hit = code, hit
        return best

    def _intent(self, q: str, sku: Optional[dict], reason: Optional[str]) -> Tuple[str, float]:
        ql = (q or "").lower()
        scores: Dict[str, float] = {}
        for name, kws, w in INTENTS:
            hit = sum(1 for k in kws if k.lower() in ql)
            if hit:
                scores[name] = scores.get(name, 0) + hit * w
        if sku or reason:
            scores["why"] = scores.get("why", 0) + 0.8

        # 范围闸门：先确认这句话是不是在问这家店的事，再谈问的是哪一类。
        # 不设这道闸，「今天天气怎么样」会因为「怎么样」命中而走整体概览，
        # 拿退货率去回答天气——宁可说不知道，也不能乱答。
        #
        # 「整体」「情况」这两个词在 GENERIC_KW 里被排除了（它们任何话题都会出现），
        # 结果「整体情况怎么样」这种最自然的问法反而被挡在门外。
        # 这里用短语而不是单词补回来：只有「整体情况」连在一起才算业务信号，
        # 单说「情况」仍然不算——否则「今天天气情况」又会漏进来。
        in_scope = (bool(sku or reason)
                    or any(k in ql for k in self.domain_kw)
                    or any(k in ql for k in SCOPE_PHRASES))
        if not in_scope:
            kind = _chitchat_kind(ql)
            return ("chat", 0.9) if kind else ("offtopic", 0.9)

        if not scores:
            return "overview", 0.35
        order = {name: i for i, (name, _, _) in enumerate(INTENTS)}
        best = sorted(scores.items(), key=lambda kv_: (-kv_[1], order.get(kv_[0], 99)))[0][0]
        # 置信度先取，再决定是否改判——改判后的名字可能压根不在 scores 里
        conf = round(scores[best], 2)
        if best == "why" and not (sku or reason):
            # 「为什么退货这么多」这种问法命中了 why 的词，却没落到具体商品或原因，
            # 答不了单品归因，退到整体概览比硬答更诚实
            best, conf = "overview", 0.35
        return best, conf

    # ------------------------------------------------------------------ 数据切片
    def _scope(self, sku_id: Optional[str] = None, period: Optional[str] = None) -> pd.DataFrame:
        d = self.df
        if sku_id:
            d = d[d["sku_id"] == sku_id]
        if period:
            d = d[d["period"] == period]
        return d

    def _sku_rows(self) -> List[dict]:
        cur = self._scope(period=self.current)
        allq = self.df
        rows = []
        for sku, g in cur.groupby("sku_id"):
            ret = g[g["is_return"]]
            overall = allq[allq["sku_id"] == sku]
            rows.append({
                "sku_id": sku, "name": g["product_name"].iloc[0], "cat2": g["cat2"].iloc[0],
                "orders": int(len(g)), "returns": int(len(ret)),
                "rate": round(len(ret) / len(g) * 100, 2) if len(g) else 0,
                "loss": round(float(ret["单均损耗"].sum()), 1),
                "rate_all": round(float(overall["is_return"].mean() * 100), 2),
                "top": ret["归因名称"].value_counts().index[0] if len(ret) else "",
            })
        return sorted(rows, key=lambda r: r["rate"], reverse=True)

    # ------------------------------------------------------------------ 回执
    def _receipt(self, intent: str, tools: List[dict], scope_desc: str,
                 evidence: Optional[list] = None, formula: Optional[list] = None,
                 extra: Optional[dict] = None) -> dict:
        d = {
            "intent": intent,
            "tools": tools,
            "scope": scope_desc,
            "evidence": evidence or [],
            "formula": formula or [],
            "rag": self.rag.info() if self.rag else None,
            "ts": time.strftime("%H:%M:%S"),
        }
        if extra:
            d.update(extra)
        return d

    # ------------------------------------------------------------------ 主入口
    def ask(self, q: str, period: Optional[str] = None) -> dict:
        t0 = time.time()

        # 一句里问了多件事时先拆开各答各的，再拼成一份回复。
        # 放在最前面：拆不出来（绝大多数情况）就直接走原来的单意图路径，
        # 保证常见问法的行为与延迟一字不变。
        plan = self._plan_multi(q)
        if plan:
            return self._ask_multi(plan, period, t0)

        sku = self._resolve_sku(q)
        reason = self._resolve_reason(q)
        intent, conf = self._intent(q, sku, reason)

        handler = self._handler(intent)

        try:
            blocks, receipt = handler(q, sku, reason, period)
        except Exception as e:  # noqa: BLE001
            # 任何一条没算出来，都不能把 Python 异常字符串甩给商家看。
            # 退回一句能听懂的话，并把出错位置留在回执里，方便自己排查。
            blocks = [
                h("这条没能算出来"),
                p("问题里的意图我没有把握准确识别，换个说法再问一次通常就好了。"
                  "也可以直接点下面推荐的问题。"),
                note(f"意图 {intent} · 处理异常 {e.__class__.__name__}: {e}"),
            ]
            receipt = self._receipt(intent, [], "降级回答 · 未产出结论")
        receipt["latency_ms"] = int((time.time() - t0) * 1000)
        receipt["intent_confidence"] = conf
        receipt["entities"] = {"sku": sku, "reason": reason}
        return {"blocks": blocks, "receipt": receipt, "intent": intent,
                "suggest": self._suggest(intent, sku, reason)}

    def _handler(self, intent: str):
        """意图 → 回答函数。ask 与 _ask_multi 共用一张表，避免两边各写一份。"""
        return {
            "capability": self._ans_capability,
            "dataset": self._ans_dataset,
            "ab": self._ans_ab,
            "finance": self._ans_finance,
            "compare": self._ans_compare,
            "advice": self._ans_advice,
            "evidence": self._ans_evidence,
            "why": self._ans_why,
            "overview": self._ans_overview,
            "chat": self._ans_chat,
            "offtopic": self._ans_offtopic,
        }.get(intent) or self._ans_overview

    # -------------------------------------------------------------- 多意图
    def _plan_multi(self, q: str) -> List[dict]:
        """把一句话拆成若干独立问题。拆不出两个不同的意图就返回空。"""
        def has_signal(s: str) -> bool:
            sl = s.lower()
            return any(k in sl for k in self.domain_kw)

        parts = multi.split_clauses(q, has_signal)
        if len(parts) < 2:
            return []

        plan: List[dict] = []
        prev_sku, prev_reason = None, None
        for i, clause in enumerate(parts):
            sku = self._resolve_sku(clause)
            reason = self._resolve_reason(clause)
            # 指代继承：本子句没提商品/原因时，沿用前面最近的。
            # 「皮衣为什么退货高，能省多少钱」——第二问说的是同一件皮衣，
            # 不继承的话它会去算全店，答案正确但答非所问。
            if i > 0:
                sku = sku or prev_sku
                reason = reason or prev_reason
            intent, conf = self._intent(clause, sku, reason)
            if intent in ("chat", "offtopic"):
                # 拆出来的客套话不单独成段，拼回去会让回复更啰嗦
                continue
            plan.append({"clause": clause, "intent": intent, "conf": conf,
                         "sku": sku, "reason": reason})
            prev_sku, prev_reason = sku, reason

        plan = multi.merge_same(plan)
        # 只剩一个问题时必须退回单意图路径：多意图的包装（编号标题、合并回执）
        # 对单个问题只有噪声，而且会让延迟多出一次调度。
        return plan[:multi.MAX_PARTS] if len(plan) >= 2 else []

    def _ask_multi(self, plan: List[dict], period: Optional[str], t0: float) -> dict:
        """逐个模块单独算，再把结果拼成一份带编号的回复。"""
        blocks: List[dict] = []
        tools: List[dict] = []
        parts_meta: List[dict] = []

        for i, item in enumerate(plan, start=1):
            handler = self._handler(item["intent"])
            try:
                # 传子句而不是整句：检索类回答（证据）把 q 直接当 query 用，
                # 整句进去会把「能省多少钱」这些词也塞进检索，反而召回不准。
                b, rc = handler(item["clause"], item["sku"], item["reason"], period)
            except Exception as e:  # noqa: BLE001
                b = [h(f"{i} · 这一问没能算出来"),
                     p(f"「{item['clause'][:20]}」这一步出错了，其余问题不受影响。"),
                     note(f"意图 {item['intent']} · {e.__class__.__name__}: {e}")]
                rc = self._receipt(item["intent"], [], "降级")
            blocks.extend(self._number(blocks=b, no=i))
            tools.extend(rc.get("tools") or [])
            parts_meta.append({"clause": item["clause"], "intent": item["intent"],
                               "confidence": item["conf"],
                               "sku": (item["sku"] or {}).get("sku_id") if item["sku"] else None,
                               "reason": item["reason"]})

        receipt = self._receipt("multi", tools,
                                f"拆成 {len(plan)} 个问题分别处理", extra={"parts": parts_meta})
        receipt["latency_ms"] = int((time.time() - t0) * 1000)
        receipt["intent_confidence"] = min(item["conf"] for item in plan)
        receipt["entities"] = {"sku": plan[0]["sku"], "reason": plan[0]["reason"]}
        first = plan[0]
        return {"blocks": blocks, "receipt": receipt, "intent": "multi",
                "suggest": self._suggest(first["intent"], first["sku"], first["reason"])}

    def _number(self, blocks: List[dict], no: int) -> List[dict]:
        """把模块的第一个标题改成「序号 · 原标题」，让回复读起来是分块的。

        只改第一个 h：后面的标题是模块内部的层次，不该一起编号。
        没有标题时插一个，避免两个模块的段落糊在一起分不清。
        """
        out = list(blocks)
        for i, b in enumerate(out):
            if b.get("t") == "h":
                out[i] = {"t": "h", "v": f"{no} · {b.get('v', '')}"}
                return out
        return [h(f"{no} · 第 {no} 问")] + out

    def _suggest(self, intent: str, sku, reason) -> List[str]:
        # 推荐问法整包跟着档案走：服装问「为什么皮衣退货高」，茶饮问
        # 「为什么差评里太甜最多」。写死一套的话，奶茶店点开就是别人的问题。
        base = list(self.profile.samples) or [
            f"为什么这款{self._t('problem')}高？", "主因是怎么变的？",
            "能省多少钱？", "我现在该改哪里？",
        ]
        if intent in ("chat", "offtopic"):
            return base[:4]
        if sku:
            base.insert(0, f"{sku['cat2']}的{self._t('problem')}原文给我看几条")
        if intent == "finance":
            base = [f"{self._t('problem_rate')}降 3 个点能多赚多少？",
                    "整改动作怎么落地？", "回本要多久？"]
        return base[:4]

    # ------------------------------------------------------------------ 行级详情
    def detail(self, kind: str, code: str = "", subtype: str = "",
               period: Optional[str] = None) -> dict:
        """
        点表格某一行时，右侧回执栏拉的东西。

        和对话回答同源：同一份 metrics / 同一次检索 / 同一个建议库，
        所以点开看到的数字一定和表格里的对得上，不存在两套口径。
        """
        per = period or self.current
        if kind == "subtype":
            return self._detail_subtype(code, subtype, per)
        return self._detail_reason(code, per)

    def _detail_reason(self, code: str, per: str) -> dict:
        row = next((r for r in metrics.attribution(self.df, per) if r["code"] == code), None)
        name = classifier.REASON_DEFS.get(code, {}).get("name", code)
        if not row:
            return {"title": name, "blocks": [p(f"{pcn(per)}没有归到「{name}」的{self._t('problem_orders')}。")]}

        base = next((r for r in metrics.attribution(self.df, self.baseline)
                     if r["code"] == code), None)
        delta = f"{row['share'] - base['share']:+.1f} pt" if base else "—"

        blocks = [
            h(f"{name} · {pcn(per)}"),
            chips([
                (self._t("problem_orders"), f"{row['count']} 单", "slate"),
                (f"占{self._t('problem')}总数", PCT(row["share"]), "amber"),
                ("损耗", MONEY(row["loss"]), "rose"),
                ("平均置信度", f"{row['avg_conf']:.2f}", "teal"),
            ]),
            p(f"相对基线 {pcn(self.baseline)}占比 {PCT(base['share']) if base else '—'}，"
              f"变化 {delta}。"),
        ]

        subs = metrics.subtype_split(self.df, per, label=code)[:4]
        if subs:
            blocks.append(h("拆到子维度"))
            blocks.append(table(
                ["子维度", "单数", "占该原因比"],
                [[x["subtype"], str(x["count"]), PCT(x["share_in_label"])] for x in subs],
            ))

        hits = self.rag.search(f"{name} {self._t('problem')}", topk=3, period=per, label=code) if self.rag else []
        if hits:
            blocks.append(h("买家原话（检索召回）"))
            for hh in hits[:3]:
                blocks.append(quote(hh["review"], f"置信度 {hh['confidence']:.2f} · "
                                                  + _chan_text(hh)))

        ad = advice_mod.for_reason(code, self.ab, subs[0] if subs else None)
        blocks.append(h("整改动作"))
        blocks.append(p(ad["title"]))
        blocks.append(ul([f"{a['act']}（{a['where']}）" for a in ad["actions"]]))
        blocks.append(quote(ad["actions"][0]["script"], "可直接念的话术"))
        eff = ad.get("effect") or {}
        if eff.get("basis") == "measured":
            blocks.append(note(f"效果依据（本店实测）：{eff.get('note')}"))
        elif eff.get("basis") == "external":
            blocks.append(note(f"效果依据（外部参照）：{eff.get('note')}"))
        else:
            blocks.append(note("效果依据：该类未做过对照实验，不给预估数字，标「待验证」。"))
        blocks.append(note(f"落地成本：{ad['cost']} · 责任人：{ad['owner']}"))
        return {"title": f"{name} · {pcn(per)}", "blocks": blocks,
                "meta": {"kind": "reason", "code": code, "period": per}}

    def _detail_subtype(self, code: str, subtype: str, per: str) -> dict:
        name = classifier.REASON_DEFS.get(code, {}).get("name", code)
        scope = self.df[(self.df["period"] == per) & self.df["is_return"]
                        & (self.df["归因"] == code) & (self.df["归因子类"] == subtype)]
        if scope.empty:
            return {"title": f"{name} · {subtype}",
                    "blocks": [p(f"{pcn(per)}没有落在这个子维度的{self._t('problem_orders')}。")]}

        loss = float(scope["单均损耗"].sum())
        blocks = [
            h(f"{subtype}"),
            p(f"归属主因：{name} · {pcn(per)}"),
            chips([
                ("单数", f"{len(scope)} 单", "amber"),
                ("单均损耗", f"{loss / len(scope):.1f} 元", "slate"),
                ("损耗合计", MONEY(loss), "rose"),
                ("平均置信度", f"{scope['置信度'].mean():.2f}", "teal"),
            ]),
        ]
        top = scope.nlargest(3, "置信度")
        blocks.append(h("这几单的原话"))
        for _, r in top.iterrows():
            blocks.append(quote(str(r["review"]), f"{r['product_name']} · 置信度 {r['置信度']:.2f}"))
        blocks.append(h("画像"))
        blocks.append(kv([
            (f"涉及{self._t('item')}", f"{scope['sku_id'].nunique()} 个{self._t('item_unit')}"),
            (f"主要{self._t('item')}", str(scope["product_name"].value_counts().index[0])),
            (self._t("carrier"), str(scope["vendor"].value_counts().index[0]) if scope["vendor"].any() else "—"),
            ("带图比例", PCT(float(scope["has_image"].astype(str).isin(["是", "1", "True"]).mean() * 100))),
        ]))
        return {"title": f"{subtype}", "blocks": blocks,
                "meta": {"kind": "subtype", "code": code, "subtype": subtype, "period": per}}

    # ------------------------------------------------------------------ 各意图
    def _ans_overview(self, q, sku, reason, period):
        per = period or self.current
        k = metrics.kpi(self.df, per, compare_to=self.baseline if per != self.baseline else None)
        attr = metrics.attribution(self.df, per)
        top = attr[0] if attr else None
        blocks = [
            h(f"{pcn(per)}{self._t('problem')}诊断"),
            chips([
                (self._t("problem_rate"), PCT(k["return_rate"]), "amber"),
                (self._t("problem_orders"), f"{k['returns']} 单", "slate"),
                ("预估利润损耗", MONEY(k["loss"]), "rose"),
                (self._t("loss"), f"{k['loss_per_return']:.1f} 元", "teal"),
            ]),
            p(f"本期共 {k['orders']} 单，{self._t('problem')} {k['returns']} 单。"
              + (f"相比 {pcn(self.baseline)}{self._t('problem_rate')} "
                 f"{PCT(k['compare']['return_rate'])}，"
                 f"变化 {k['compare']['delta_pt']:+.2f} 个百分点。" if k.get("compare") else "")),
        ]
        if attr:
            blocks.append(h(f"{self._t('reason')}归因"))
            rows5 = attr[:5]
            blocks.append(table(
                ["原因", self._t("problem_orders"), f"占{self._t('problem')}比", "损耗"],
                [[r["name"], str(r["count"]), PCT(r["share"]), MONEY(r["loss"])] for r in rows5],
                items=[{"kind": "reason", "code": r["code"]} for r in rows5],
            ))
            blocks.append(p(f"最大头是「{top['name']}」，占 {PCT(top['share'])}，"
                            f"贡献损耗 {MONEY(top['loss'])}。"))
        tools = [{"name": "metrics.kpi", "detail": f"period={per}", "rows": k["orders"]},
                 {"name": "metrics.attribution", "detail": f"groupby=归因, period={per}", "rows": k["returns"]}]
        return blocks, self._receipt("overview", tools, f"{pcn(per)}全部订单 {k['orders']} 单",
                                    formula=[f"{self._t('problem_rate')} = "
                                             f"{self._t('problem_orders')} ÷ 总订单",
                                             "损耗 = Σ(退回运费+包装+折价+客服)"])

    # ------------------------------------------------------------------ 范围外
    # 这两条不查数据、不调工具，存在的意义是「别硬答」。
    # 一个把天气问题答成退货率的系统，评委问三句就露馅。
    def _ans_chat(self, q, sku, reason, period):
        kind = _chitchat_kind((q or "").lower())
        who = f"「{self.profile.name}」{self._t('problem')}诊断助手"
        if kind == "thanks":
            blocks = [
                h("不客气"),
                p("需要接着看数据随时叫我。这轮的数据都还在，不用重新上传。"),
                ul(list(self.profile.samples)[:3]),
            ]
        elif kind == "bye":
            blocks = [p("好，随时回来。数据和你上传的表都还留着。")]
        elif kind == "identity":
            blocks = [
                h(f"我是{who}"),
                p(f"名字叫智愈。不是通用助手，只做一件事：把你上传的订单评价表变成"
                  f"「哪个{self._t('item')}{self._t('problem')}高、高在哪一条、改哪里最省」"
                  f"这三句话。"),
                p("具体能回答这些："),
                ul(list(self.profile.samples)[:5]),
                note(f"诊断结论只依据你上传的数据表。当前行业档案是「{self.profile.name}」，"
                     f"换成别的行业，原因体系和整改建议整套跟着换，数字不变。"),
            ]
        else:
            blocks = [
                h("你好"),
                p(f"我是{who}。你问什么，我就去查这张表，"
                  f"查到什么说什么；查不到的直接告诉你查不到。"),
                p("常见问法："),
                ul(list(self.profile.samples)[:4]),
            ]
        return blocks, self._receipt("chat", [], "闲聊 · 未调用任何工具")

    def _ans_offtopic(self, q, sku, reason, period):
        n = len(classifier.REASON_ORDER)
        blocks = [
            h("这个问题我答不了"),
            p(f"我只做本店的{self._t('problem')}诊断：读你上传的订单评价表，算清"
              f"{self._t('problem_rate')}和损耗，把每一条归到 {n} 类原因，"
              f"再给出改哪句话、改哪个环节的建议。"
              "天气、股票、写文案、写代码这些我手上没有数据，也不会凭印象编一个答案。"),
            p("如果你要问的是店里的事，换个说法我再试一次。常见问法："),
            ul(list(self.profile.samples)[:4]),
            note("我的回答只依据你上传的数据表；没有数据支撑的问题，我不会给结论。"
                 "也可以直接点输入框里的推荐问题。"),
        ]
        return blocks, self._receipt("offtopic", [], "超出本系统范围 · 未调用任何工具")

    def _ans_why(self, q, sku, reason, period):
        if sku:
            return self._why_product(sku, reason, period)
        if reason:
            return self._why_reason(reason, period)
        return self._ans_overview(q, sku, reason, period)

    def _why_product(self, sku, reason, period):
        per = period or self.current
        g = self._scope(sku["sku_id"], per)
        ret = g[g["is_return"]]
        rate = len(ret) / len(g) * 100 if len(g) else 0
        store_rate = self.df[self.df["period"] == per]["is_return"].mean() * 100
        attr = metrics.attribution(g, per)
        subs = metrics.subtype_split(g, per)
        top = attr[0] if attr else None

        blocks = [
            h(f"「{sku['name']}」为什么{self._t('problem')}高"),
            chips([
                (f"该{self._t('item')}{self._t('problem_rate')}", PCT(rate), "amber"),
                (f"{self._t('store')}均值", PCT(store_rate), "slate"),
                ("高出", f"{rate - store_rate:+.1f} pt", "rose"),
                (self._t("problem_orders"), f"{len(ret)} / {len(g)}", "teal"),
            ]),
            p(f"{pcn(per)}它出了 {len(g)} 单，其中 {len(ret)} 单"
              f"{self._t('problem')}。损耗落在 {MONEY(ret['单均损耗'].sum())}。"),
        ]
        if attr:
            blocks.append(kv([(f"{r['name']}", f"{r['count']} 单 · {PCT(r['share'])}") for r in attr[:4]]))
            blocks.append(p(f"主因是「{top['name']}」，占它{self._t('problem')}"
                            f"的 {PCT(top['share'])}。"))
        if subs:
            focus = [s for s in subs if top and s["label"] == top["code"]][:3]
            if focus:
                blocks.append(h("拆到子维度"))
                blocks.append(table(
                    ["主因", "子维度", "单数", "占该原因比"],
                    [[s["name"], s["subtype"], str(s["count"]), PCT(s["share_in_label"])] for s in focus],
                    items=[{"kind": "subtype", "code": s["label"], "subtype": s["subtype"]}
                           for s in focus],
                ))
        ev = self.rag.search(f"{sku['cat2']} {classifier.REASON_DEFS.get(top['code'], {}).get('name', '') if top else ''}",
                             topk=3, sku_id=sku["sku_id"], period=per)
        blocks.append(h("买家原话（检索召回）"))
        for e in ev:
            blocks.append(quote(e["review"], f"{e['label_name']} · 置信度 {e['confidence']} · " + _chan_text(e)))
        ad = advice_mod.for_reason(top["code"], self.ab, subs[0] if subs else None) if top else None
        if ad:
            blocks.append(h("先改这一处"))
            blocks.append(p(f"{ad['title']}。{ad['actions'][0]['script']}"))
            eff = ad.get("effect") or {}
            if eff.get("basis") == "measured":
                blocks.append(note(f"效果依据：{eff.get('note')}"))
            else:
                blocks.append(note("效果依据：该原因未做对照实验，整改效果待验证，不预估数字。"))
        tools = [{"name": "metrics.attribution", "detail": f"sku={sku['sku_id']}, period={per}", "rows": len(ret)},
                 {"name": "metrics.subtype_split", "detail": "groupby=归因子类", "rows": len(subs)},
                 {"name": "rag.search", "detail": f"query={sku['cat2']}, sku={sku['sku_id']}", "rows": len(ev)}]
        return blocks, self._receipt("why", tools, f"{sku['name']} · {pcn(per)} {len(g)} 单",
                                    evidence=ev,
                                    formula=[f"该{self._t('item')}{self._t('problem_rate')} = "
                                             f"该{self._t('item')}{self._t('problem_orders')} ÷ "
                                             f"该{self._t('item')}订单"])

    def _why_reason(self, reason, period):
        per = period or self.current
        k = metrics.kpi(self.df, per)
        attr = metrics.attribution(self.df, per)
        row = next((r for r in attr if r["code"] == reason), None)
        subs = metrics.subtype_split(self.df, per, reason)
        cmp_ = metrics.compare_periods(self.df, self.baseline, per)
        delta = next((r for r in cmp_["rows"] if r["code"] == reason), None)
        ev = self.rag.search(classifier.REASON_DEFS[reason]["name"], topk=3, period=per, label=reason)
        blocks = [h(f"「{classifier.REASON_DEFS[reason]['name']}」为什么这么多")]
        if row:
            blocks.append(chips([
                (f"占{self._t('problem')}比", PCT(row["share"]), "violet"),
                (self._t("problem_orders"), f"{row['count']} 单", "slate"),
                ("损耗", MONEY(row["loss"]), "rose"),
                ("较基期", f"{delta['delta_pt']:+.1f} pt" if delta else "—", "amber"),
            ]))
        if subs:
            blocks.append(h("子维度分布"))
            blocks.append(table(["子维度", "单数", "占该原因比"],
                                [[s["subtype"], str(s["count"]), PCT(s["share_in_label"])] for s in subs[:5]]))
        if ev:
            blocks.append(h("买家原话"))
            for e in ev[:3]:
                blocks.append(quote(e["review"], f"{e['product']} · {e['confidence']}"))
        ad = advice_mod.for_reason(reason, self.ab, subs[0] if subs else None)
        blocks.append(h("整改建议"))
        blocks.append(p(f"{ad['title']}。{ad['why']}"))
        blocks.append(ul([f"{a['act']}：{a['script']}（落地位置：{a['where']}）" for a in ad["actions"]]))
        tools = [{"name": "metrics.attribution", "detail": f"period={per}", "rows": k["returns"]},
                 {"name": "metrics.subtype_split", "detail": f"label={reason}", "rows": len(subs)},
                 {"name": "rag.search", "detail": f"label={reason}", "rows": len(ev)}]
        return blocks, self._receipt("why", tools, f"{pcn(per)} · 该原因 {row['count'] if row else 0} 单",
                                    evidence=ev)

    def _ans_compare(self, q, sku, reason, period):
        a, b = self.baseline, self.current
        cmp_ = metrics.compare_periods(self.df, a, b)
        # 从数据里找结构性变化，而不是凭常识解释
        va = self.df[self.df["period"] == a]["vendor"].value_counts()
        vb = self.df[self.df["period"] == b]["vendor"].value_counts()
        ca = self.df[self.df["period"] == a]["campaign"].value_counts()
        cb = self.df[self.df["period"] == b]["campaign"].value_counts()
        # 类目结构变化用「本期最大的一级类目」来看，而不是写死「服饰」——
        # 换成奶茶店，一级类目是「饮品/小食」，硬编码的那一行永远是 0%。
        top_cat_vc = self.df[self.df["period"] == b]["cat1"].value_counts()
        top_cat = str(top_cat_vc.index[0]) if len(top_cat_vc) else ""
        cat_a = (self.df[(self.df["period"] == a) & (self.df["cat1"] == top_cat)].shape[0]
                 / max(1, len(self.df[self.df["period"] == a])) * 100)
        cat_b = (self.df[(self.df["period"] == b) & (self.df["cat1"] == top_cat)].shape[0]
                 / max(1, len(self.df[self.df["period"] == b])) * 100)
        rate_delta = (cmp_["kpi_to"]["return_rate"] - cmp_["kpi_from"]["return_rate"])

        blocks = [h(f"主因迁移：{pcn(a)} → {pcn(b)}")]
        if cmp_["shifted"]:
            blocks.append(p(f"主因已经从「{cmp_['top_from']['name']}」转向「{cmp_['top_to']['name']}」。"))
        else:
            blocks.append(p(f"两期主因同为「{cmp_['top_to']['name']}」，但内部结构有变化。"))
        rows6 = cmp_["rows"][:6]
        blocks.append(table(
            ["原因", pcn(a), pcn(b), "变化"],
            [[r["name"], PCT(r["a_share"]), PCT(r["b_share"]), f"{r['delta_pt']:+.1f} pt"]
             for r in rows6],
            items=[{"kind": "reason", "code": r["code"]} for r in rows6],
        ))
        blocks.append(h("为什么变了（从数据里找的结构性变化）"))
        shifts = [
            f"{self._t('carrier')}：{pcn(a)}主力 {va.index[0] if len(va) else '—'} → "
            f"{pcn(b)}主力 {vb.index[0] if len(vb) else '—'}",
            f"场次/活动：{pcn(a)}「{ca.index[0] if len(ca) else '—'}」 → "
            f"{pcn(b)}「{cb.index[0] if len(cb) else '—'}」",
            f"{self._t('problem_rate')}：{PCT(cmp_['kpi_from']['return_rate'])} → "
            f"{PCT(cmp_['kpi_to']['return_rate'])}（{rate_delta:+.2f} pt）",
        ]
        # 只有一个一级类目时（奶茶店常见）这一行永远是 100% → 100%，纯噪声，删掉。
        if self.df["cat1"].nunique() > 1 and top_cat:
            shifts.insert(2, f"「{top_cat}」类目订单占比：{PCT(cat_a)} → {PCT(cat_b)}")
        blocks.append(ul(shifts))
        if cmp_["biggest_drop"] and cmp_["biggest_rise"]:
            blocks.append(p(
                f"降得最狠的是「{cmp_['biggest_drop']['name']}」{cmp_['biggest_drop']['delta_pt']:+.1f} pt，"
                f"涨得最多的是「{cmp_['biggest_rise']['name']}」{cmp_['biggest_rise']['delta_pt']:+.1f} pt。"
                f"一降一升说明问题结构在换，而不是整体好转——"
                f"{self._t('problem_rate')}本身只动了 {rate_delta:+.2f} 个百分点，"
                f"所以动作要落在新冒头的那一类上，别再加固已经压下去的那一类。"
            ))
        tools = [{"name": "metrics.compare_periods", "detail": f"{a} vs {b}", "rows": self.df[self.df["period"].isin([a, b])].shape[0]},
                 {"name": "pandas.groupby", "detail": "vendor / campaign / cat1 结构对比", "rows": 3}]
        return blocks, self._receipt("compare", tools, f"{pcn(a)} 与 {pcn(b)} 两期对比",
                                    formula=["份额变化 = 本期占比 − 基期占比"])

    def _ans_advice(self, q, sku, reason, period):
        per = period or self.current
        attr = metrics.attribution(self.df, per)
        ranked = advice_mod.rank_by_impact(attr, limit=3)
        blocks = [h("按「省多少钱」排的整改优先级")]
        blocks.append(note(f"排序口径：该原因占{self._t('problem')}比 × 该原因损耗，"
                           f"而不是占比最大者优先。"))
        for i, r in enumerate(ranked, 1):
            ad = advice_mod.for_reason(r["code"], self.ab)
            blocks.append(h(f"{i}. {r['name']}（可回收损耗 {MONEY(r['impact'])}，占全部损耗 {PCT(r['impact_share'])}）"))
            blocks.append(p(f"{ad['title']}。{ad['why']}"))
            blocks.append(ul([f"{a['act']}：{a['script']}" for a in ad["actions"][:3]]))
            eff = ad.get("effect") or {}
            if eff.get("basis") == "measured":
                blocks.append(note(f"效果依据（本店实测）：{eff.get('note')}"))
            elif eff.get("basis") == "external":
                blocks.append(note(f"效果依据（外部参照）：{eff.get('note')}"))
            else:
                blocks.append(note("效果依据：未做对照实验，此处不给预估数字。"))
            blocks.append(note(f"投入：{ad['cost']} · 责任：{ad['owner']}"))
        tools = [{"name": "advice.rank_by_impact", "detail": "share × loss", "rows": len(ranked)}]
        return blocks, self._receipt("advice", tools, f"{pcn(per)} · 前 3 项原因")

    def _ans_finance(self, q, sku, reason, period):
        per = period or self.current
        delta = abs(self.ab["delta_pt"]) if self.ab else 3.0
        fin = metrics.finance_model(self.df, per, delta)
        verdict = metrics.business_verdict(fin, self.ab)
        blocks = [h("利润修复测算（财务闭环）")]
        if self.ab:
            blocks.append(note(f"测算基于本店「{self.ab['label']}」的实测降幅 {delta:.1f} pt，"
                               f"没有实验支撑的部分不纳入。"))
        else:
            blocks.append(note(f"本店没有对照实验，降幅按 {delta:.1f} pt 的保守假设测算，"
                               f"属于情景推演而不是实测结论。"))
        blocks.append(chips([
            (f"基线{self._t('problem_rate')}", PCT(fin["baseline_rate"]), "amber"),
            (f"目标{self._t('problem_rate')}", PCT(fin["target_rate"]), "teal"),
            ("月节省", MONEY(fin["monthly_saving"]), "rose"),
            ("月净收益", MONEY(fin["monthly_net"]), "violet"),
        ]))
        blocks.append(h("节省从哪来"))
        blocks.append(table(
            ["成本项", "单笔均值", "月节省"],
            [[n, f"{fin['unit_cost'][f]:.2f} 元", MONEY(fin["saving_detail"][f])]
             for f, n, _ in metrics.cost_fields()]
            + [["合计", f"{fin['unit_cost']['total']:.2f} 元", MONEY(fin["monthly_saving"])]],
        ))
        blocks.append(kv([
            (f"月减少{self._t('problem_orders')}", f"{fin['saved_returns']:.0f} 单"),
            ("一次性投入", MONEY(fin["invest_onetime"])),
            ("月运营投入", MONEY(fin["invest_monthly"])),
            ("回本周期", f"{fin['payback_months']} 个月" if fin["payback_months"] else "无法回本"),
            ("净利率提升", f"{fin['net_margin_gain_pt']} 个百分点"),
        ]))
        blocks.append(h(f"商业价值判断：{verdict['level']}"))
        blocks.append(p(verdict["text"]))
        blocks.append(ul([f"{c['item']} → {'通过' if c['pass'] else '未通过'}（{c['detail']}）" for c in verdict["checks"]]))
        tools = [{"name": "metrics.finance_model", "detail": f"period={per}, delta={delta:.2f}pt", "rows": 1},
                 {"name": "metrics.business_verdict", "detail": "4 项校验", "rows": 4}]
        return blocks, self._receipt("finance", tools, f"{pcn(per)}基线 + 月度折算",
                                    formula=fin["formula"], extra={"finance": fin, "verdict": verdict})

    def _ans_ab(self, q, sku, reason, period):
        if not self.ab:
            return [p(f"当前数据集里没有可用的对照实验（需要周期含 W7A / W7B 两组，"
                      f"且当前行业档案声明了实验针对的原因）。")], \
                   self._receipt("ab", [], "无")
        ab = self.ab
        reason_name = ab.get("reason_name") or self._t("reason")
        # 区间不重叠才敢说「不是噪声」。重叠时说明样本还不够，结论必须留活口，
        # 不然一个 200 单的实验会被说成铁证。
        lo_b, hi_b = ab["b"]["ci"]
        lo_a, hi_a = ab["a"]["ci"]
        separated = hi_b < lo_a or hi_a < lo_b
        blocks = [h(ab["label"])]
        blocks.append(p(f"假设：{ab['hypothesis']}"))
        blocks.append(table(
            ["分组", "订单", f"{reason_name}类{self._t('problem_orders')}",
             f"该类{self._t('problem_rate')}", "95% 区间"],
            [["A 组（原方案）", str(ab["a"]["n"]), str(ab["a"]["k"]), PCT(ab["a"]["rate"]),
              f"{lo_a}% ~ {hi_a}%"],
             ["B 组（改进后）", str(ab["b"]["n"]), str(ab["b"]["k"]), PCT(ab["b"]["rate"]),
              f"{lo_b}% ~ {hi_b}%"]],
        ))
        blocks.append(p(f"B 组比 A 组{'低' if ab['delta_pt'] < 0 else '高'} "
                        f"{abs(ab['delta_pt'])} 个百分点，两组各 {ab['a']['n']} / {ab['b']['n']} 单。"
                        + ("两组的 95% 区间不重叠，这个差额不是抽样波动。"
                           if separated else
                           "但两组 95% 区间有重叠，样本量还不足以断言差值稳定——"
                           "可以再跑两周，或者把结论当方向而不是结论用。")))
        blocks.append(note(f"口径：该原因{self._t('problem_orders')} ÷ 该组总订单，"
                           f"分母用总订单而非{self._t('problem_orders')}，"
                           f"避免「总量下降」把份额变化掩盖掉。区间用 Wilson 法。"))
        tools = [{"name": "metrics.ab_result", "detail": "W7A vs W7B, Wilson CI",
                  "rows": ab["a"]["n"] + ab["b"]["n"]}]
        return blocks, self._receipt("ab", tools, "A/B 两组对比", extra={"ab": ab})

    def _ans_evidence(self, q, sku, reason, period):
        query = q
        hits = self.rag.search(query, topk=6,
                               sku_id=sku["sku_id"] if sku else None,
                               period=period or self.current,
                               label=reason)
        blocks = [h("检索证据")]
        # 口径不复述硬编码的文案：检索配置真改了，这里跟着改，不会图和说明对不上
        info = self.rag.info() if self.rag else {}
        chan = "BM25" if not info.get("dense") else f"BM25 + {info['dense']}"
        blocks.append(note(
            f"检索：{chan}，{info.get('fusion', 'RRF')}；"
            f"按原因词表扩展查询、头部再按字串覆盖度重排。命中 {len(hits)} 条。"))
        if not hits:
            blocks.append(p("这个条件下没有召回结果，可以换个说法，或者放开周期限制。"))
        for e in hits:
            dup = f" · 同句式 {e['dup']} 条" if e.get("dup", 1) > 1 else ""
            sp = e["rank"]["sparse"]
            dn = e["rank"].get("dense")
            where = f"BM25 #{'—' if sp is None else sp}"
            if dn is not None:
                where += f" / 向量 #{dn}"
            blocks.append(quote(e["review"],
                                f"{e['product']} · {e['period']} · {e['label_name']}({e['subtype']}) · "
                                f"{where}{dup}"))
        tools = [{"name": "rag.search", "detail": f"query={query[:18]}", "rows": len(hits)}]
        return blocks, self._receipt("evidence", tools, f"{period or self.current} 期", evidence=hits)

    def _ans_dataset(self, q, sku, reason, period):
        rep = getattr(self, "report", None) or {}
        ind = rep.get("industry") or {}
        n_reason = len(classifier.REASON_ORDER)
        blocks = [h("数据来源与口径")]
        blocks.append(ul([
            f"样本：{rep.get('rows', len(self.df))} 条订单评价记录，其中"
            f"{self._t('problem')} {rep.get('returns', int(self.df['is_return'].sum()))} 条",
            f"周期：{'、'.join(pcn(x) for x in self.periods)}",
            f"{self._t('item')}：{self.df['sku_id'].nunique()} 个{self._t('item_unit')}，"
            f"覆盖 {'、'.join(sorted(set(self.df['cat2'].astype(str)))[:6])}",
            "字段：订单编号、下单时间、品名、成交金额、是否"
            f"{self._t('problem')}、平台粗原因、评价原文、成本拆解",
        ]))
        blocks.append(h("行业档案"))
        blocks.append(kv([
            ("当前行业", f"{self.profile.name}（{self.profile.short}）"),
            ("怎么定的", {
                "auto": "从上传的表里自动识别（品名、类目、评价正文三类信号加权）",
                "manual": "你手动指定的",
                "demo": "用的是内置演示集",
                "fallback": "信号不足，退回通用零售档案",
            }.get(ind.get("decided_by") or "", "当前会话沿用的档案")),
            ("置信度", f"{ind['confidence']:.2f}" if isinstance(ind.get("confidence"), (int, float)) else "—"),
            ("原因体系", f"{n_reason} 类 · " + "、".join(
                classifier.REASON_DEFS[c]["name"] for c in classifier.REASON_ORDER[:4])
                + ("…" if n_reason > 4 else "")),
        ]))
        blocks.append(h("平台粗标签 → Agent 细归因"))
        blocks.append(p("平台导出只有「质量问题 / 描述不符 / 物流问题」这一层粗原因，"
                        f"颗粒度不够指导动作。Agent 在此之上把评价原文归到 {n_reason} 类细原因，"
                        "并给出子维度和置信度。换行业时，这 "
                        f"{n_reason} 类整体换掉，底层算法一行不改。"))
        rec = getattr(self, "recent_confusion", None)
        if rec:
            blocks.append(note(f"近期归因置信度低于 0.5 的样本 {rec} 条，已在回执栏标出，可人工抽检。"))
        tools = [{"name": "data_loader.build_dataset", "detail": rep.get("source", ""),
                  "rows": rep.get("rows", len(self.df))}]
        return blocks, self._receipt("dataset", tools, rep.get("source", ""))

    def _ans_capability(self, q, sku, reason, period):
        n = len(classifier.REASON_ORDER)
        blocks = [
            h("我能做什么"),
            p(f"我是这家{self._t('store')}的{self._t('problem')}诊断 Agent。"
              f"所有结论都从你这张订单评价表里算出来，不猜、不编，"
              f"每个数字都能在右侧回执栏回溯到对应的查询与原文。"),
            ul([
                f"看整体结构：{self._t('problem_rate')}、{self._t('problem_orders')}、"
                f"损耗、各原因占比与子维度",
                f"回答「为什么某个{self._t('item')}的{self._t('problem')}高」：定位到具体"
                f"{self._t('item_unit')}，拆主因、给原话、给整改动作",
                "解释主因为什么变了：从承运商、场次、类目结构里找证据，而不是套模板",
                f"算利润修复：{self._t('problem_rate')}降 X 个点，各项成本各省多少，多久回本",
                "给可执行的话术：直接能念的那一句，以及放在哪个位置",
                "查原文证据：检索召回对应评价，附召回通道的名次",
            ]),
            note("当前行业档案：「" + self.profile.name + "」，原因体系 "
                 f"{n} 类。你可以直接问：" + "、".join(
                     f"「{x.rstrip('？?')}」" for x in list(self.profile.samples)[:3])),
        ]
        tools = [{"name": "self.describe", "detail": "capability", "rows": 0}]
        return blocks, self._receipt("capability", tools, "—")

    # ------------------------------------------------------------------ 上传后的自动播报
    def brief(self) -> dict:
        per = self.current
        k = metrics.kpi(self.df, per, compare_to=self.baseline)
        cmp_ = metrics.compare_periods(self.df, self.baseline, per)
        attr = metrics.attribution(self.df, per)
        top = attr[0] if attr else None
        prev = cmp_["top_from"]["name"]
        rate_delta = cmp_["kpi_to"]["return_rate"] - cmp_["kpi_from"]["return_rate"]
        blocks = [h(f"本期{self._t('problem')}主因已切换")]
        if cmp_["shifted"] and top:
            blocks.append(p(
                f"{pcn(per)}主因从「{prev}」转向「{top['name']}」，后者占"
                f"{self._t('problem')} {PCT(top['share'])}。"
                f"{self._t('problem_rate')}从 {PCT(cmp_['kpi_from']['return_rate'])} "
                f"走到 {PCT(cmp_['kpi_to']['return_rate'])}（{rate_delta:+.2f} pt）。"))
            rise = cmp_["biggest_rise"]
            drop = cmp_["biggest_drop"]
            if rise and drop:
                blocks.append(table(
                    ["指标", "变化", "说明"],
                    [[f"{drop['name']}占比", f"{drop['delta_pt']:+.1f} pt", "占比在压下去"],
                     [f"{rise['name']}占比", f"{rise['delta_pt']:+.1f} pt", "新冒头，优先看这一类"],
                     [self._t("problem_rate"), f"{rate_delta:+.2f} pt",
                      "总量没降，问题性质在换"]],
                ))
        else:
            blocks.append(p(f"{pcn(per)}主因是「{top['name'] if top else '—'}」，"
                            f"占 {PCT(top['share']) if top else '—'}。"))

        if top:
            ad = advice_mod.for_reason(top["code"], self.ab)
            blocks.append(h("我建议先改这一处"))
            blocks.append(p(f"{ad['actions'][0]['act']}："))
            blocks.append(quote(ad["actions"][0]["script"], f"落地位置：{ad['actions'][0]['where']}"))
            eff = ad.get("effect") or {}
            if eff.get("basis") == "measured":
                blocks.append(p(f"这个数不是估的：{eff['note']}。"))
            else:
                blocks.append(note("这个原因还没有对照实验支撑，不给预估数字；可以先小批量试两周。"))

        blocks.append(h("顺手算过的一笔账"))
        delta = abs(self.ab["delta_pt"]) if self.ab else 3.0
        fin = metrics.finance_model(self.df, per, delta)
        blocks.append(p(f"按{'实测' if self.ab else '保守假设的'}降幅 {delta:.1f} 个点，"
                        f"月度可省 {MONEY(fin['monthly_saving'])}，"
                        f"扣掉整改投入后月净收益 {MONEY(fin['monthly_net'])}，"
                        f"回本 {fin['payback_months']} 个月。"))

        tools = [{"name": "metrics.kpi", "detail": f"{per} vs {self.baseline}", "rows": k["orders"]},
                 {"name": "metrics.compare_periods", "detail": "主因迁移判定", "rows": len(cmp_["rows"])},
                 {"name": "metrics.finance_model", "detail": f"delta={delta}pt", "rows": 1}]
        return {"blocks": blocks,
                "receipt": self._receipt("brief", tools, f"上传后自动分析 · {pcn(per)}",
                                         formula=["主因迁移：两期 argmax 不同即判定为迁移"],
                                         extra={"finance": fin})}
