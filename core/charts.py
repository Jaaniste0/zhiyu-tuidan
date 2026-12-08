"""
服务端出图：把算好的数据渲染成可直接放进项目报告书的 PNG。

为什么要有服务端出图
    ECharts 在浏览器里好看，但导不进 Word 也不会被评委当成「系统产出」。
    商家写完整改报告、附给直播团队的时候，要的是一张能直接贴的图。

出图全部基于已计算的 DataFrame / dict，不引入随机性，同一份数据出同一张图。
"""

from __future__ import annotations

import io
import threading
from typing import Dict, List, Optional

# matplotlib 的导入本身要 500-900 ms，而/healthz、对话、看板都不出图。
# 改成首次真正要画图时再导入，冷启动时间直接省掉这一块。
_plt = None
_plt_lock = threading.Lock()

INK = "#1f2933"
MUTED = "#7b8794"
GRID = "#e4e7eb"
PALETTE = ["#c08552", "#5b7f95", "#9b6b8f", "#6f8f6a", "#b4553f", "#8a8f98", "#4f6d7a"]


def _pyplot():
    global _plt
    if _plt is not None:
        return _plt
    with _plt_lock:
        if _plt is not None:
            return _plt
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        cn = None
        for name in ("Microsoft YaHei", "Noto Sans SC", "SimHei", "FangSong"):
            try:
                font_manager.findfont(name, fallback_to_default=False)
                cn = name
                break
            except Exception:  # noqa: BLE001
                continue
        if cn:
            plt.rcParams["font.sans-serif"] = [cn]
        plt.rcParams["axes.unicode_minus"] = False
        _plt = plt
        return _plt


def _fig(w=9.0, h=4.6):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(w, h), dpi=170)
    fig.patch.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    return fig, ax


def attribution_bar(attr: List[dict], title: str = "退货原因归因分布") -> bytes:
    items = attr[:7]
    names = [a["short"] for a in items][::-1]
    shares = [a["share"] for a in items][::-1]
    fig, ax = _fig(9.0, 4.4)
    bars = ax.barh(names, shares, color=[PALETTE[i % len(PALETTE)] for i in range(len(names))],
                   height=0.62)
    for b, v in zip(bars, shares):
        ax.text(v + max(shares) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=9, color=INK)
    ax.set_xlabel("占退货总数比例（%）", color=MUTED, fontsize=9)
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=14)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(shares) * 1.18 if shares else 1)
    fig.tight_layout()
    return _png(fig)


def attribution_pie(attr: List[dict], title: str = "退货原因构成") -> bytes:
    items = [a for a in attr[:6] if a["share"] >= 0.8]
    rest = sum(a["share"] for a in attr) - sum(a["share"] for a in items)
    labels = [a["name"] for a in items] + (["其他"] if rest > 0.5 else [])
    values = [a["share"] for a in items] + ([rest] if rest > 0.5 else [])
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=170)
    fig.patch.set_facecolor("white")
    wedges, _ = ax.pie(values, colors=[PALETTE[i % len(PALETTE)] for i in range(len(values))],
                       startangle=90, counterclock=False,
                       wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 2})
    ax.legend(wedges, [f"{l}  {v:.1f}%" for l, v in zip(labels, values)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
              fontsize=9.5, labelcolor=INK)
    ax.set_title(title, fontsize=13, color=INK, pad=16)
    ax.text(0, 0.06, f"{max(values):.1f}%", ha="center", va="center", fontsize=18, color=INK)
    ax.text(0, -0.16, "主因占比", ha="center", va="center", fontsize=9, color=MUTED)
    fig.tight_layout()
    return _png(fig)


def finance_curve(rows: List[dict], title: str = "退货率每降 1 个点，月度节省与净收益") -> bytes:
    x = [r["delta_pt"] for r in rows]
    save = [r["monthly_saving"] for r in rows]
    net = [r["monthly_net"] for r in rows]
    fig, ax = _fig(9.2, 4.6)
    ax.plot(x, save, marker="o", markersize=5, linewidth=2.2, color="#5b7f95", label="月节省")
    ax.plot(x, net, marker="s", markersize=5, linewidth=2.2, color="#c08552", label="月净收益")
    ax.fill_between(x, 0, save, color="#5b7f95", alpha=0.08)
    ax.set_xlabel("退货率下降（百分点）", color=MUTED, fontsize=9)
    ax.set_ylabel("金额（元）", color=MUTED, fontsize=9)
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=14)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    for xi, yi in zip(x, save):
        ax.annotate(f"{yi/1000:.1f}k", (xi, yi), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color="#5b7f95")
    fig.tight_layout()
    return _png(fig)


def cost_stack(rows: List[dict], labels: List[str], title: str = "节省的成本构成") -> bytes:
    fig, ax = _fig(9.2, 4.4)
    bottom = [0.0] * len(rows)
    x = [r["delta_pt"] for r in rows]
    keys = ["ship_cost", "pack_cost", "depr_cost", "cs_cost"]
    for i, (k, lab) in enumerate(zip(keys, labels)):
        vals = [r["detail"][k] for r in rows]
        ax.bar([str(v) for v in x], vals, bottom=bottom, label=lab,
               color=PALETTE[i], width=0.6, edgecolor="white", linewidth=1.0)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xlabel("退货率下降（百分点）", color=MUTED, fontsize=9)
    ax.set_ylabel("月节省（元）", color=MUTED, fontsize=9)
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=14)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")
    fig.tight_layout()
    return _png(fig)


def script_card(reason_name: str, script: str, basis: str, note_text: str,
                store: str = "智愈退单") -> bytes:
    """话术卡：主播可以直接拿着念的一张竖版图。"""
    plt = _pyplot()
    fig = plt.figure(figsize=(6.2, 3.9), dpi=180)
    fig.patch.set_facecolor("#fbf8f3")
    fig.text(0.07, 0.90, "直播话术卡", fontsize=17, color=INK, weight="bold")
    fig.text(0.07, 0.845, reason_name, fontsize=10.5, color=MUTED)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.80, 0.80], color="#d9cdb8", linewidth=1.1))

    # 手工折行：优先在标点处断，标点处过长再按 21 字硬断，避免把词拆开
    lines, cur = [], ""
    for ch in script:
        cur += ch
        if ch in "。；" or (len(cur) >= 21 and ch in "，、, "):
            lines.append(cur)
            cur = ""
        elif len(cur) >= 24:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    y = 0.70
    for ln in lines[:5]:
        fig.text(0.07, y, ln.strip("，"), fontsize=12.4, color=INK, linespacing=1.6)
        y -= 0.115
    fig.text(0.07, 0.22, f"效果依据：{basis}", fontsize=8.6, color=MUTED)
    fig.text(0.07, 0.165, note_text[:46], fontsize=8.6, color=MUTED)
    fig.text(0.07, 0.085, f"{store} · 退货诊断 Agent 生成", fontsize=8.2, color="#b8ada0")
    return _png(fig)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    _pyplot().close(fig)
    buf.seek(0)
    return buf.read()
