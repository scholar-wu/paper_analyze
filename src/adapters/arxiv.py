"""arXiv Adapter —— 通过标题搜索补全缺失的摘要（fallback）"""
from __future__ import annotations

import asyncio
import re
import urllib.parse

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseAdapter, Paper

ARXIV_API = "https://export.arxiv.org/api/query"


class ArxivAdapter(BaseAdapter):
    name = "arxiv"

    def __init__(self, delay: float = 3.0, timeout: int = 30, user_agent: str = "PaperAnalyzeBot/1.0"):
        self.delay = delay  # arXiv 要求 3 秒以上间隔
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=3, max=15))
    async def _get(self, url: str, params: dict) -> str:
        async with httpx.AsyncClient(headers=self.headers, timeout=self.timeout) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.text

    async def fetch(self, conference: str, year: int):
        """arXiv 不作为主要来源，仅用于 fallback，此方法保持空实现"""
        return
        yield  # make it an async generator

    async def enrich_abstract(self, paper: Paper) -> Paper:
        """按论文标题在 arXiv 搜索，补全摘要"""
        if paper.abstract:
            return paper

        query = f'ti:"{paper.title}"'
        try:
            xml_text = await self._get(
                ARXIV_API,
                params={
                    "search_query": query,
                    "max_results": 3,
                    "sortBy": "relevance",
                },
            )
            soup = BeautifulSoup(xml_text, "xml")
            entries = soup.find_all("entry")
            for entry in entries:
                arxiv_title = entry.find("title")
                arxiv_abstract = entry.find("summary")
                if arxiv_title and arxiv_abstract:
                    at = re.sub(r"\s+", " ", arxiv_title.get_text(strip=True))
                    pt = re.sub(r"\s+", " ", paper.title.strip())
                    # 简单标题相似度检查
                    if at.lower()[:60] == pt.lower()[:60]:
                        abstract = re.sub(r"\s+", " ", arxiv_abstract.get_text(strip=True))
                        paper_url = ""
                        id_el = entry.find("id")
                        if id_el:
                            paper_url = id_el.get_text(strip=True)
                        updates = {"abstract": abstract}
                        if not paper.source_url and paper_url:
                            updates["source_url"] = paper_url
                        paper = paper.model_copy(update=updates)
                        break
        except Exception:
            pass

        await asyncio.sleep(self.delay)
        return paper
