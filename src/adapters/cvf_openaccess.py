"""CVF Open Access Adapter —— 补全摘要和 PDF 链接"""
from __future__ import annotations

import asyncio
import re

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseAdapter, Paper

CVF_BASE = "https://openaccess.thecvf.com"


class CVFOpenAccessAdapter(BaseAdapter):
    name = "cvf_openaccess"

    def __init__(self, delay: float = 0.5, timeout: int = 60, user_agent: str = "PaperAnalyzeBot/1.0"):
        self.delay = delay
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def _get(self, url: str) -> str:
        async with httpx.AsyncClient(headers=self.headers, timeout=self.timeout, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text

    async def fetch(self, conference: str, year: int):
        """从 CVF Open Access 抓取论文列表（含作者和 PDF 链接，摘要需访问详情页）"""
        url = f"{CVF_BASE}/{conference}{year}?day=all"
        html = await self._get(url)
        soup = BeautifulSoup(html, "lxml")

        for dt in soup.select("dt.ptitle"):
            title_el = dt.select_one("a")
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            paper_path = title_el.get("href", "")
            paper_url = f"{CVF_BASE}{paper_path}" if paper_path.startswith("/") else paper_path

            # 找紧跟的两个 dd（authors dd + links dd）
            authors = []
            pdf_url = ""
            sib = dt.next_sibling
            dd_count = 0
            while sib and dd_count < 2:
                if hasattr(sib, "name") and sib.name == "dd":
                    if dd_count == 0:
                        # Authors dd: 从 <input name="query_author"> 提取作者名
                        author_inputs = sib.select('input[name="query_author"]')
                        if author_inputs:
                            authors = [inp.get("value", "").strip() for inp in author_inputs if inp.get("value")]
                        else:
                            # 备选：直接解析文本
                            authors = [a.strip() for a in re.split(r"[,;]", sib.get_text()) if a.strip()]
                    elif dd_count == 1:
                        # Links dd: 找 pdf 链接
                        for a in sib.select("a"):
                            href = a.get("href", "")
                            if href.endswith(".pdf"):
                                pdf_url = f"{CVF_BASE}{href}" if href.startswith("/") else href
                                break
                    dd_count += 1
                elif hasattr(sib, "name") and sib.name == "dt":
                    break
                sib = sib.next_sibling

            paper = Paper(
                conference=conference,
                year=year,
                title=title,
                authors=authors,
                pdf_url=pdf_url,
                source_url=paper_url,
            )
            yield paper
            await asyncio.sleep(0)

    async def enrich_abstract(self, paper: Paper) -> Paper:
        """通过论文详情页（html 页）补全摘要"""
        if paper.abstract or not paper.source_url:
            return paper

        # source_url 应指向 .html 详情页
        url = paper.source_url
        if not url.startswith("http"):
            return paper
        if url.endswith(".pdf"):
            url = url.replace(".pdf", ".html")

        try:
            html = await self._get(url)
            soup = BeautifulSoup(html, "lxml")

            # 摘要：<div id="abstract">
            abs_el = soup.select_one("#abstract")
            if abs_el:
                abstract = re.sub(r"\s+", " ", abs_el.get_text(strip=True))
                paper = paper.model_copy(update={"abstract": abstract})

            # 若 pdf_url 为空，从页面补全
            if not paper.pdf_url:
                for a in soup.select("a"):
                    href = a.get("href", "")
                    if href.endswith(".pdf"):
                        pdf_url = f"{CVF_BASE}{href}" if href.startswith("/") else href
                        paper = paper.model_copy(update={"pdf_url": pdf_url})
                        break

        except Exception:
            pass

        await asyncio.sleep(self.delay)
        return paper
