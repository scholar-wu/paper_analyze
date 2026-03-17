"""CVPR Adapter —— 爬取 CVF accepted papers 页面"""
from __future__ import annotations

import asyncio
import re
from typing import AsyncIterator

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseAdapter, Paper


_SESSION_RE = re.compile(r"poster session\s*\d+", re.IGNORECASE)
_ORAL_RE = re.compile(r"\boral\b", re.IGNORECASE)
_HIGHLIGHT_RE = re.compile(r"\bhighlight\b", re.IGNORECASE)
_SPOTLIGHT_RE = re.compile(r"\bspotlight\b", re.IGNORECASE)


def _normalize_category(raw: str) -> str:
    lower = raw.strip().lower()
    if _ORAL_RE.search(lower):
        return "oral"
    if _SPOTLIGHT_RE.search(lower):
        return "spotlight"
    if _HIGHLIGHT_RE.search(lower):
        return "highlight"
    if _SESSION_RE.search(lower) or "poster" in lower:
        return "poster"
    if lower:
        return "poster"
    return ""


class CVPRAdapter(BaseAdapter):
    name = "cvpr"

    def __init__(self, delay: float = 1.0, timeout: int = 30, user_agent: str = "PaperAnalyzeBot/1.0"):
        self.delay = delay
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def _get(self, url: str) -> str:
        async with httpx.AsyncClient(headers=self.headers, timeout=self.timeout, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text

    async def fetch(self, conference: str, year: int) -> AsyncIterator[Paper]:
        url = f"https://cvpr.thecvf.com/Conferences/{year}/AcceptedPapers"
        html = await self._get(url)
        soup = BeautifulSoup(html, "lxml")

        # 每篇论文对应一个 <tr>，包含 2~3 个 <td>
        # td[0]: 标题（<a> 或 <strong>）+ session 文本 + <div class="indented"> 作者
        # td[2]: 位置信息（如 "ExHall D Poster #382"）
        all_trs = soup.find_all("tr")
        count = 0

        for tr in all_trs:
            tds = tr.find_all("td")
            if not tds:
                continue

            td0 = tds[0]

            # 标题：优先 <a>，其次 <strong>
            a_el = td0.find("a")
            strong_el = td0.find("strong")
            title_el = a_el or strong_el
            if not title_el:
                continue

            title = title_el.get_text(strip=True)
            if not title or len(title) < 5:
                continue

            # 外部链接（项目主页）
            source_url = a_el.get("href", "") if a_el else ""

            # 作者：<div class="indented"><i>A · B · C</i></div>
            authors = []
            indented = td0.find(class_="indented")
            if indented:
                author_text = indented.get_text(strip=True)
                # 作者用 · 或 & 分隔
                authors = [a.strip() for a in re.split(r"[·&]|·", author_text) if a.strip()]

            # session/category：提取标题元素和 .indented 之间的纯文本
            title_el_removed = title_el.extract()
            indented_removed = None
            if indented:
                indented_removed = indented.extract()

            session_raw = td0.get_text(separator=" ", strip=True)
            session_raw = re.sub(r"\s+", " ", session_raw).strip()

            # 还原 DOM
            td0.insert(0, title_el_removed)
            if indented_removed is not None:
                td0.append(indented_removed)

            raw_category = session_raw
            normalized_category = _normalize_category(session_raw)

            paper = Paper(
                conference=conference,
                year=year,
                title=title,
                authors=authors,
                raw_category=raw_category,
                normalized_category=normalized_category,
                session=session_raw,
                source_url=source_url or url,
            )
            count += 1
            yield paper
            await asyncio.sleep(0)

    async def enrich_abstract(self, paper: Paper) -> Paper:
        """CVPR 主页通常不含摘要，由 CVFOpenAccessAdapter 处理"""
        return paper
