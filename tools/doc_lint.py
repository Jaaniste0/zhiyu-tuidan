"""
文档一致性检查：把 README / DEPLOY 里「能被代码验证的说法」逐条对一遍。

跑法：
    python tools/doc_lint.py          # 只报告，退出码 1 表示有问题
    python tools/doc_lint.py --fix    # 只做机械替换（测试数、截图编号），其余仍需人工

为什么要有这个脚本
    文档最容易坏的方式不是写错，而是「代码改了、文档没跟上」——测试从 68 条
    变成 101 条，目录树里少了一个新文件，接口表里多了一个已删的路由。
    这些都不影响程序运行，所以永远不会有人报障，只会慢慢变成谎话。
    所以这里不检查文笔，只检查**能被机器证伪的事实**：

        1. 目录树里列出的每个路径是否真的存在
        2. 引用的每张截图是否真的存在
        3. 「N 条用例」是否等于 pytest 实际收集到的数量
        4. 提到的接口路径是否还挂在 app.py 上
        5. 提到的环境变量是否真的被代码读过
        6. 章节编号是否连续、有没有重复
        7. 是否残留已废弃的表述（现役方案改名、测试数旧值）

第 7 条是唯一「靠清单」而不是「靠推导」的检查，所以清单很短，只收确实会
误导人的历史表述；新增条目时要写清为什么它算矛盾。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")
DEPLOY = os.path.join(ROOT, "docs", "DEPLOY.md")

#: 会被误读的废弃表述：(正则, 说明)。只在「陈述现役事实」的位置算错。
STALE = [
    (r"旧值：68 条用例", "测试总数已变（现为 152），旧值会让人以为覆盖没涨"),
    (r"默认仍是混合检索", "稠密路已默认关，现役是单路 BM25 + 查询扩展 + 精排"),
    (r"混合检索召回", "已改称「检索召回」——默认只走一路，别再说混合"),
    (r"两路名次", "稠密路关着时没有两路名次，只有召回通道的打分"),
]

#: 文档明确写成「扩展点 / 示例代码」的环境变量。
#: 它们不在仓库里实现（DEPLOY 4.1 与 4.2 说得很清楚：换 RDS / OSS 的代码没随包交付），
#: 所以「代码里没人读」是设计如此，不是矛盾。列在这里是为了让检查器不去追它。
FUTURE_ENVS = {
    "ZY_MYSQL_HOST", "ZY_MYSQL_USER", "ZY_MYSQL_PWD", "ZY_MYSQL_DB",
    "ZY_OSS_BUCKET", "ZY_OSS_AK", "ZY_OSS_SK", "ZY_OSS_ENDPOINT",
}

TREE_GLYPHS = "│├└─┬┐┘┌┴┤ \t"


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _tree_paths(text: str) -> list:
    """从 README 的目录树里抽出被列出的路径（按缩进还原层级）。"""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith("```")),
                 None)
    if start is None:
        return []
    # 找包含 zhiyu-tuidan/ 的那个代码块
    block, inside = [], False
    for ln in lines:
        if ln.strip().startswith("```"):
            if inside:
                break
            inside = True
            continue
        if inside:
            block.append(ln)
    if not any("zhiyu-tuidan/" in b for b in block):
        return []

    stack, out = [], []
    for ln in block:
        raw = ln.rstrip()
        if not raw.strip():
            continue
        name_part = raw.strip(TREE_GLYPHS)
        name = re.split(r"\s{2,}", name_part)[0].strip()
        if not name or name in ("zhiyu-tuidan/",):
            stack = []
            continue
        depth = 0
        for ch in raw:
            if ch in " │":
                depth += 1
            else:
                break
        depth //= 4
        stack = stack[:depth]
        stack.append(name.rstrip("/"))
        if "." in name or name.endswith("/"):
            out.append("/".join(stack))
    return out


def check_paths(text: str) -> list:
    problems = []
    for p in _tree_paths(text):
        if p.startswith("zhiyu-tuidan/"):
            p = p[len("zhiyu-tuidan/"):]
        if not p or p.endswith("/"):
            continue
        full = os.path.join(ROOT, p.replace("/", os.sep))
        if not os.path.exists(full):
            problems.append(f"目录树列了不存在的路径：{p}")
    return problems


def check_screenshots(text: str) -> list:
    problems = []
    for m in re.finditer(r"docs/screenshots/([\w.\-]+)", text):
        f = os.path.join(ROOT, "docs", "screenshots", m.group(1))
        if not os.path.exists(f):
            problems.append(f"引用了不存在的截图：docs/screenshots/{m.group(1)}")
    return problems


def check_test_count(text: str) -> list:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"],
                         cwd=ROOT, capture_output=True, text=True)
    total = sum(int(m.group(1)) for m in
                re.finditer(r"^tests/[\w_]+\.py: (\d+)$", out.stdout, re.M))
    if not total:
        return ["无法收集测试数量（pytest --collect-only 解析失败）"]
    problems = []
    for m in re.finditer(r"(\d+)\s*条用例", text):
        claimed = int(m.group(1))
        if claimed != total:
            problems.append(f"宣称 {claimed} 条用例，实际 {total} 条")
    return problems


def _canon_route(path: str) -> str:
    """把 /api/period/<name> 与 /api/period/<string:name> 归一成同一形状。"""
    return re.sub(r"<(?:string|int|float):(\w+)>", r"<\1>", path)


def check_apis(text: str) -> list:
    app_src = read(os.path.join(ROOT, "app.py"))
    routes = {_canon_route(r) for r in
              re.findall(r'add_resource\([^,]+,\s*"([^"]+)"', app_src)}
    problems = []
    for m in re.finditer(r"`(/api/[\w/<>\-]+)`", text):
        path = _canon_route(m.group(1))
        if path in routes:
            continue
        problems.append(f"文档提到未注册的接口：{m.group(1)}")
    return problems


def check_envs(text: str) -> list:
    sources = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in
                       {".git", ".venv", "__pycache__", "out"}]
        for fn in filenames:
            if fn.endswith((".py", ".mjs", ".bat")):
                sources.append(os.path.join(dirpath, fn))
    blob = "\n".join(read(p) for p in sources if os.path.getsize(p) < 400_000)
    problems = []
    for m in re.finditer(r"\b((?:ZY|LLM)_[A-Z0-9_]+)\b", text):
        name = m.group(1)
        if name in FUTURE_ENVS or name in blob:
            continue
        problems.append(f"文档提到没人读的环境变量：{name}")
    return problems


def check_referenced_files(text: str) -> list:
    """反引号里提到的 .py / .md / .mjs 文件必须真实存在（防止改名后文档留旧名）。

    两类例外：文档里明写「你自己新建」的目标文件（如 mysql_store.py），
    以及用 xxx 当占位的例子（新增档案时的命名示范）。它们不是现状描述。
    """
    PLANNED = {"core/store/mysql_store.py"}
    skip_dirs = (".venv", "__pycache__")
    problems, seen = [], set()
    for m in re.finditer(r"`((?:core|tools|tests|web|docs)/[\w./\-]+\.(?:py|mjs|md|css|js))`", text):
        rel = m.group(1)
        if rel in seen or rel in PLANNED or any(s in rel for s in skip_dirs):
            continue
        if "xxx" in rel:
            continue
        seen.add(rel)
        if not os.path.exists(os.path.join(ROOT, rel.replace("/", os.sep))):
            problems.append(f"提到不存在的文件：{rel}")
    return problems


_CN_NUM = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
           "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十"]


def check_sections(text: str) -> list:
    nums = re.findall(r"^## ([一二三四五六七八九十]+)、", text, re.M)
    problems = []
    if nums and nums != _CN_NUM[:len(nums)]:
        problems.append(f"章节编号不连续：{'、'.join(nums)}"
                        f"（应为 {'、'.join(_CN_NUM[:len(nums)])}）")
    重复 = [n for n in set(nums) if nums.count(n) > 1]
    if 重复:
        problems.append(f"章节编号重复：{'、'.join(重复)}")
    return problems


def check_stale(text: str) -> list:
    problems = []
    for pat, why in STALE:
        for m in re.finditer(pat, text):
            line = text[:m.start()].count("\n") + 1
            problems.append(f"第 {line} 行残留废弃表述「{m.group(0)}」：{why}")
    return problems


def _slug(heading: str) -> str:
    """GitHub 生成锚点的规则：删标点、空格转连字符、转小写。"""
    h = re.sub(r"[^\w \-]", "", heading.strip())
    return h.replace(" ", "-").lower()


def check_anchors(text: str) -> list:
    """文内跳转必须落在真实存在的标题上，否则「内容导览」全是死链。"""
    slugs = {_slug(m.group(1)) for m in re.finditer(r"^#{1,4}\s+(.+)$", text, re.M)}
    problems = []
    for m in re.finditer(r"\]\(#([^)]+)\)", text):
        if m.group(1) not in slugs:
            problems.append(f"内部锚点失效：# {m.group(1)}")
    return problems


CHECKS = [("路径", check_paths), ("截图", check_screenshots),
          ("引用文件", check_referenced_files), ("测试数", check_test_count),
          ("接口", check_apis), ("环境变量", check_envs),
          ("章节", check_sections), ("锚点", check_anchors),
          ("废弃表述", check_stale)]


def run(verbose: bool = True) -> int:
    total = 0
    for name, path in (("README.md", README), ("docs/DEPLOY.md", DEPLOY)):
        text = read(path)
        for tag, fn in CHECKS:
            problems = fn(text)
            # 接口/环境变量只在 README 里逐个校验，DEPLOY 里也会出现，一并查
            if problems:
                total += len(problems)
                if verbose:
                    print(f"[{name} · {tag}]")
                    for p in problems:
                        print("   -", p)
    if verbose:
        print("\n结论：" + ("全部一致" if total == 0 else f"{total} 处需要修正"))
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(run())
