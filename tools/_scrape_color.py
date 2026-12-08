# -*- coding: utf-8 -*-
"""用 BeautifulSoup 抓取色差相关页面正文，供人工核对后再写进建议库。"""
import re
import sys
import requests
from bs4 import BeautifulSoup

HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/122.0 Safari/537.36",
       "Accept-Language": "zh-CN,zh;q=0.9"}

URLS = {
    "布光三要素": "http://uni-cern.com/article/live-setup-lighting-ai-20261109-12",
    "色差风险分层": "https://wiki.1688.com/zh/WKg1jhr867txxc",
    "灯光改造案例": "http://m.woshizmt.cn/m/view.php?aid=3450",
    "色差判责口径": "https://www.mmker.cn/article/27346.html",
    "灰卡分级": "https://www.doho.net.cn/News/1075.html",
}


def text_of(url: str) -> str:
    r = requests.get(url, headers=HDR, timeout=20, verify=False)
    r.encoding = r.apparent_encoding or r.encoding
    soup = BeautifulSoup(r.text, "html.parser")
    for bad in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe"]):
        bad.decompose()
    # 优先正文容器，抓不到再退回 body
    node = None
    for sel in ["article", "div.article-content", "div.content", "div.post-content",
                "div.rich_media_content", "main", "div#content"]:
        node = soup.select_one(sel)
        if node and len(node.get_text(strip=True)) > 400:
            break
        node = None
    node = node or soup.body or soup
    txt = node.get_text("\n", strip=True)
    txt = re.sub(r"\n{2,}", "\n", txt)
    return txt


for name, url in URLS.items():
    try:
        t = text_of(url)
        print("=" * 78)
        print(f"### {name}  ({len(t)} 字)  {url}")
        print(t[:2600])
    except Exception as e:
        print("=" * 78)
        print(f"### {name}  抓取失败：{e.__class__.__name__}: {e}")
