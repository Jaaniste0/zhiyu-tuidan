"""
多模式匹配（Aho-Corasick）。

为什么需要它
    归因要在 7,380 条中文短文本上匹配 300 多个关键词。用 `word in text` 逐条扫
    是 7380 × 300 ≈ 220 万次子串搜索，实测占掉整个装载耗时的七成。改成一次扫描
    的自动机后，单条文本只需 O(长度) 而不是 O(词表 × 长度)。

    这不是为了炫技：商家上传一份两万行的表时，装载时间会从十几秒压到一两秒，
    上传后的自动播报才不会让人干等。
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Tuple


class Automaton:
    """构造后只读，可多线程共享（搜索过程不写任何状态）。"""

    __slots__ = ("goto", "fail", "out", "n_pattern")

    def __init__(self, patterns: Dict[str, List[Any]]):
        goto: List[Dict[str, int]] = [{}]
        out: List[List[Any]] = [[]]
        fail: List[int] = [0]

        for word, payloads in patterns.items():
            if not word:
                continue
            s = 0
            for ch in word:
                nxt = goto[s].get(ch)
                if nxt is None:
                    goto.append({})
                    out.append([])
                    fail.append(0)
                    nxt = len(goto) - 1
                    goto[s][ch] = nxt
                s = nxt
            out[s].extend(payloads)

        # 广度优先构建失配指针
        q: deque = deque()
        for child in goto[0].values():
            fail[child] = 0
            q.append(child)
        while q:
            r = q.popleft()
            for ch, n in goto[r].items():
                q.append(n)
                f = fail[r]
                while f and ch not in goto[f]:
                    f = fail[f]
                fail[n] = goto[f].get(ch, 0)
                if fail[n] == n:
                    fail[n] = 0
                if out[fail[n]]:
                    out[n] = out[n] + out[fail[n]]

        self.goto = goto
        self.fail = fail
        self.out = out
        self.n_pattern = len(patterns)

    def matches(self, text: str) -> Iterable[Any]:
        """返回文本中出现过的所有 payload（同一词出现多次会重复返回，由调用方去重）。"""
        goto, fail, out = self.goto, self.fail, self.out
        s = 0
        for ch in text:
            while s and ch not in goto[s]:
                s = fail[s]
            s = goto[s].get(ch, 0)
            if s and out[s]:
                for p in out[s]:
                    yield p

    def matched_words(self, text: str) -> set:
        return {p[0] for p in self.matches(text)}

    def __len__(self):
        return self.n_pattern


if __name__ == "__main__":
    ac = Automaton({"掉毛": [("SHED", 3.0)], "浮毛": [("SHED", 2.8)], "尺码": [("SIZE", 2.0)]})
    print(list(ac.matches("毛毯一抖全是浮毛，尺码也偏小")))
