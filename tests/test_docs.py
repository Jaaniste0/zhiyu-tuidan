"""
文档一致性守门：把 README / DEPLOY 里「能被代码证伪」的说法钉进测试。

为什么这算测试
    这类问题不会让服务挂掉，只会让文档慢慢变成谎话——测试数从 68 变成 101、
    目录树里少一个新增文件、接口改了名文档还留着旧路径。它们不影响任何
    运行行为，所以永远没人报障。把它放进 pytest，是为了让「改代码忘了改文档」
    在提交前就红一次，而不是等答辩时被评委翻出来。

具体查什么见 tools/doc_lint.py 的抬头注释；这里只负责让它跟着测试一起跑。
"""

from __future__ import annotations

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_lint():
    path = os.path.join(ROOT, "tools", "doc_lint.py")
    spec = importlib.util.spec_from_file_location("doc_lint", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_docs_match_code():
    lint = _load_lint()
    assert lint.run(verbose=False) == 0, (
        "README / DEPLOY 与代码不一致，执行 `python tools/doc_lint.py` 看明细")


def test_readme_has_glossary_and_toc():
    """结构要求：顶部有导览、结尾有名词口径。删了这两块等于放弃「语义确切」。"""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        text = f.read()
    assert "**内容导览**" in text
    assert "## 十二、名词口径" in text
