"""
行业知识补全：不认识这个行业时，去问模型（可选再联网找参照），把结果补进档案。

解决的是哪个问题
    内置五份档案（服装/茶饮/美妆/3C/通用）覆盖了常见生意，但真实场景里
    永远有第六种：宠物殡葬、汽车贴膜、定制家具、健身房私教课……它们的差评
    长什么样，我不可能全写进代码。硬写就是无穷无尽的词表维护。

    所以留一个「补全」通道：识别不出行业时，把这家店的商品名、类目、
    几十条评价原文交给模型，让它给出**这类生意的问题分类和整改动作**，
    再按结构化 schema 校验、落盘缓存，第二次进来直接读文件、不再调模型。

三条纪律（比功能本身更重要）
  1. **只能加，不能换**。补全只能往已有原因体系上加词、加动作、加别名；
     想换原因体系那是「换档案」，走 industry.register()，不能被一次模型调用
     悄悄换掉。见 base.from_dict(base=...) 的实现。
  2. **不参与算数**。补全产物只影响「怎么解释」，所有指标仍然从原始表算。
     所以模型说错一个建议，最坏结果是建议不好用，不会是数字算错。
  3. **失败不影响主流程**。没有 key、超时、返回不是 JSON、校验不过——
     一律安静退回原档案，并在 note 里写清原因。补全是加分项，不是依赖项。

缓存
    data/industry_cache/<key>.json，带输入指纹。同样的一批评价再上传一次，
    指纹相同就命中缓存，不发第二次请求。指纹里包含算法版本号，
    改了这个文件就自然失效，不会读到旧结构。
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from core import llm_client

_SCHEMA_VERSION = 1
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "industry_cache")

SYSTEM = (
    "你是零售与服务业的运营分析专家。用户会给你一个行业的商品名、类目与若干条差评原文，"
    "你要归纳出这个行业「问题出在哪」，输出严格 JSON。"
    "要求："
    "一、只输出 JSON，不要解释、不要 markdown 代码块。"
    "二、原因分类 6-10 个，必须是这个行业真实存在的争议点，不要套用服装的尺码色差。"
    "三、每个原因给 8-20 个关键词，取自真实差评里会出现的原话片段，长度 2-6 个汉字。"
    "四、每个原因给 2-3 条整改动作，必须是商家自己就能执行的动作，落到具体位置。"
    "五、不要编造任何数字、比例、成本金额。"
)


def _sig(payload: dict) -> str:
    """输入指纹：同样的商品名与评价，同一份缓存。"""
    import hashlib
    blob = json.dumps({"_v": _SCHEMA_VERSION,
                       "name": payload.get("name", ""),
                       "products": payload.get("products", [])[:20],
                       "cats": payload.get("cats", [])[:10],
                       "reviews": payload.get("reviews", [])[:40]},
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"{key}.json")


def _read_cache(key: str) -> Optional[dict]:
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def _write_cache(key: str, obj: dict) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(_cache_path(key), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass                       # 写不进缓存不是错误，下次再调一次而已


def _parse_json(text: str) -> Optional[dict]:
    """模型爱在 JSON 外面裹一层 ```json，掐掉再解析。"""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except Exception:  # noqa: BLE001
        return None


def _clean_words(words) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for w in (words or []):
        if not isinstance(w, str):
            continue
        w = w.strip()
        if 2 <= len(w) <= 6 and not re.search(r"\d", w):
            out[w] = 2.2            # 补全来的词给中等权重，压不过档案里手工调过的
    return out


def _first_list(obj: dict, *keys) -> list:
    """模型对字段名的遵守程度只能信一半。

    实测同一份提示词，一次返回 {"reasons": [...]}，另一次返回 {"原因分类": [...]}，
    actions 有时是对象、有时是纯字符串。这里做的是「认得出就收」，
    而不是「不符合 schema 就整份丢掉」——丢掉等于白花一次调用。
    真正的安全边界在 _to_patch：原因码必须落在已有档案里，这一条不让步。
    """
    for k in keys:
        v = obj.get(k)
        if isinstance(v, list) and v:
            return v
    return []


def _clean_actions(actions) -> List[dict]:
    out: List[dict] = []
    for a in (actions or [])[:3]:
        if isinstance(a, str):
            s = a.strip()
            if not s:
                continue
            out.append({"act": s[:60], "script": s[:160], "where": "运营"})
            continue
        if not isinstance(a, dict) or not a.get("act"):
            continue
        out.append({"act": str(a["act"])[:60],
                    "script": str(a.get("script") or "")[:160],
                    "where": str(a.get("where") or "运营")[:30]})
    return out


def _to_patch(obj: dict, base) -> dict:
    """把模型输出裁成「补丁」，只认 base 里已有的原因码。

    这一步是防线的核心：模型很可能发明一套自己的分类（比如「包装」「口感」
    「配送」），如果直接采纳，界面上就会出现和原档案混在一起的两种体系。
    所以不在 base.reason_order 里的原因码，一律丢掉。
    """
    allow = set(base.reason_order)
    patch = {"lexicon": {}, "advice": {}, "aliases": [], "note": ""}
    for item in _first_list(obj, "reasons", "原因分类", "categories", "分类", "items"):
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").upper()
        if code not in allow:
            continue
        ws = _clean_words(item.get("keywords") or item.get("关键词") or item.get("words"))
        if ws:
            patch["lexicon"][code] = ws
        acts = _clean_actions(item.get("actions") or item.get("整改动作"))
        if acts:
            patch["advice"][code] = {"actions": acts}
    patch["aliases"] = [str(a)[:8] for a in _first_list(obj, "aliases", "行业词", "别名")
                        if isinstance(a, str) and 1 <= len(a) <= 8][:20]
    patch["note"] = str(obj.get("summary") or obj.get("一句话总结") or "")[:120]
    return patch


def _delta(base, prof) -> Tuple[int, int]:
    """真正加上去的词数/动作数。

    不能拿补丁里的条目数糊弄：模型给了 91 个词，其中很多和原档案重名、
    或者权重比现有词低（from_dict 只加不换），实际生效可能只有十几个。
    界面上必须报生效数，否则「补全了 91 个词」会变成一句经不起核对的话。
    """
    words = 0
    for code, table in (prof.lexicon or {}).items():
        old = set((base.lexicon or {}).get(code, {}))
        words += len(set(table) - old)
    acts = 0
    for code, ad in (prof.advice or {}).items():
        old = len(((base.advice or {}).get(code) or {}).get("actions") or [])
        acts += max(0, len(ad.get("actions") or []) - old)
    return words, acts


def enrich(base, payload: dict, force: bool = False) -> dict:
    """给 base 档案补一层行业知识。

    payload: {"name": 行业名, "products": [商品名...], "cats": [类目...],
              "reviews": [评价原文...]}

    返回 {"ok", "profile", "words", "actions", "source", "reason"}。
    永远不抛异常——调用方可以无条件调用它。
    """
    key = str(payload.get("key") or base.key)
    sig = _sig(payload)
    res = {"ok": False, "profile": base, "words": 0, "actions": 0,
           "source": base.source, "reason": "", "key": key}

    cached = _read_cache(key)
    if cached and cached.get("sig") == sig and not force:
        patch = cached.get("patch") or {}
        if patch.get("lexicon") or patch.get("advice"):
            from core.industry.base import from_dict
            prof = from_dict(patch, base=base)
            prof.source = "cache"
            prof.note = f"行业知识来自本地缓存（{cached.get('model', 'model')}，{cached.get('ts', '')}）"
            w, a = _delta(base, prof)
            res.update({"ok": True, "profile": prof, "words": w, "actions": a,
                        "source": "cache", "reason": "命中本地缓存，未联网"})
            return res

    if not llm_client.available():
        res["reason"] = "未配置 LLM_API_KEY，行业知识补全不可用（不影响主流程）"
        return res

    user = json.dumps({
        "行业名称": payload.get("name") or base.name,
        "商品名样本": payload.get("products", [])[:20],
        "类目样本": payload.get("cats", [])[:10],
        "差评原文样本": payload.get("reviews", [])[:40],
        "已有的原因体系": [{"code": c, "name": base.reason_name(c)}
                          for c in base.reason_order],
        "输出格式": {
            "summary": "一句话说清这个行业最主要的争议点",
            "aliases": ["这个行业常见的商品词或类目词"],
            "reasons": [{"code": "沿用已有的原因 code", "keywords": ["原话片段"],
                         "actions": [{"act": "做什么", "script": "具体怎么写/怎么说",
                                      "where": "落在哪个位置"}]}],
        },
    }, ensure_ascii=False)

    # temperature=0：这是结构化抽取任务，不需要「创意」。同一个行业同一批样本
    # 应该产出同一份补全，否则商家点两次按钮会看到两套不同的建议。
    text = llm_client.raw_chat(SYSTEM, user, max_tokens=3000, temperature=0.0)
    if not text:
        res["reason"] = "模型未返回内容（超时或调用失败）"
        return res
    obj = _parse_json(text)
    if not obj:
        res["reason"] = "模型返回的不是合法 JSON，已丢弃"
        return res

    patch = _to_patch(obj, base)
    if not patch["lexicon"] and not patch["advice"]:
        res["reason"] = "模型给的原因码全部不在当前档案里，已丢弃（不换体系）"
        return res

    from core.industry.base import from_dict
    prof = from_dict(patch, base=base)
    prof.source = "model"
    prof.note = patch["note"] or "行业知识由模型补全"
    w, a = _delta(base, prof)
    if not w and not a:
        res["reason"] = "模型给的词与原档案重复、且没有更优权重，实际未产生增量"
        return res
    _write_cache(key, {"sig": sig, "model": llm_client.model_name(),
                       "patch": patch, "ts": __import__("time").strftime("%Y-%m-%d %H:%M")})
    res.update({"ok": True, "profile": prof, "words": w, "actions": a,
                "source": "model", "reason": f"生效新增 {w} 个关键词、{a} 条整改动作"})
    return res


def from_data(df, key: str, name: str = "", limit: int = 40) -> dict:
    """从装载好的表里抽一份补全用的样本包。"""
    def _vals(col, n):
        if col not in df.columns:
            return []
        return [str(x) for x in df[col].dropna().astype(str).unique()[:n] if str(x)]

    reviews = []
    if "review" in df.columns:
        sub = df[df["is_return"]] if "is_return" in df.columns else df
        reviews = [str(x) for x in sub["review"].dropna().astype(str).head(limit) if str(x)]
    return {"key": key, "name": name,
            "products": _vals("product_name", 20),
            "cats": _vals("cat2", 10) + _vals("cat1", 5),
            "reviews": reviews}


def cli(argv: Optional[List[str]] = None) -> int:
    """离线预热缓存：python -m core.industry.knowledge food"""
    import sys

    from core import data_loader, industry

    keys = (argv if argv is not None else sys.argv[1:]) or ["food"]
    rc = 0
    for key in keys:
        raw, _ = data_loader.load_demo(key if key in ("apparel", "food") else "apparel")
        demo = os.path.basename(data_loader.DEMOS.get(key, data_loader.DEMOS["apparel"])[0])
        ds = data_loader.build_dataset(source=raw, filename=demo, industry_key=key)
        prof = industry.active()
        payload = from_data(ds["df"], key, prof.name)
        out = enrich(prof, payload, force=True)
        print(f"[{key}] ok={out['ok']} source={out['source']} "
              f"words={out['words']} actions={out['actions']} · {out['reason']}")
        rc |= 0 if out["ok"] else 1
    return rc


if __name__ == "__main__":
    raise SystemExit(cli())
