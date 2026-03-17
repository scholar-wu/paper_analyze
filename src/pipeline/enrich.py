"""Pipeline: enrich —— 摘要补全（策略：批量从 CVF Open Access 列表获取，再用 arXiv 兜底）"""
from __future__ import annotations

import asyncio
import logging
import re

import httpx
from bs4 import BeautifulSoup
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn
from tenacity import retry, stop_after_attempt, wait_exponential

from src.adapters import Paper
from src.adapters.arxiv import ArxivAdapter

logger = logging.getLogger(__name__)

CVF_BASE = "https://openaccess.thecvf.com"


class EnrichPipeline:
    """摘要补全管道"""

    def __init__(self, delay: float = 0.3, arxiv_delay: float = 3.0, user_agent: str = "PaperAnalyzeBot/1.0"):
        self.delay = delay
        self.arxiv_delay = arxiv_delay
        self.headers = {"User-Agent": user_agent}
        self.arxiv = ArxivAdapter(delay=arxiv_delay, user_agent=user_agent)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def _get(self, url: str) -> str:
        async with httpx.AsyncClient(headers=self.headers, timeout=60, follow_redirects=True) as c:
            r = await c.get(url)
            r.raise_for_status()
            return r.text

    async def enrich_from_cvf_batch(self, papers: list[Paper]) -> list[Paper]:
        """
        策略：从 CVF Open Access listing 页批量获取摘要（每篇访问独立的 html 详情页）
        对于已有摘要的跳过；对于有 CVF source_url 的批量获取。
        """
        need_enrich = [p for p in papers if not p.abstract]
        if not need_enrich:
            logger.info("所有论文已有摘要，跳过补全")
            return papers

        logger.info(f"需补全摘要：{len(need_enrich)} 篇")

        # 先尝试从 CVF listing 批量拿 source_url（通过标题匹配）
        # 取第一篇来确定 conference/year
        sample = need_enrich[0]
        conference = sample.conference
        year = sample.year

        # 从 CVF 列表页获取 title → (paper_url, pdf_url) 的映射
        cvf_map = await self._build_cvf_map(conference, year)
        logger.info(f"CVF 列表映射：{len(cvf_map)} 条记录")

        # 匹配并填充 source_url
        def _normalize_title(t: str) -> str:
            return re.sub(r"[^a-z0-9]", "", t.lower())

        updated: list[Paper] = []
        for p in need_enrich:
            key = _normalize_title(p.title)
            if key in cvf_map:
                p = p.model_copy(update={
                    "source_url": cvf_map[key]["paper_url"],
                    "pdf_url": p.pdf_url or cvf_map[key].get("pdf_url", ""),
                })
            updated.append(p)

        # 并发获取摘要
        sem = asyncio.Semaphore(10)
        enriched_map: dict[str, Paper] = {}

        async def fetch_abstract(p: Paper) -> Paper:
            async with sem:
                if not p.source_url or not p.source_url.startswith("http"):
                    return p
                url = p.source_url
                if url.endswith(".pdf"):
                    url = url.replace(".pdf", ".html")
                try:
                    html = await self._get(url)
                    soup = BeautifulSoup(html, "lxml")
                    abs_el = soup.select_one("#abstract")
                    if abs_el:
                        abstract = re.sub(r"\s+", " ", abs_el.get_text(strip=True))
                        p = p.model_copy(update={"abstract": abstract})
                except Exception:
                    pass
                await asyncio.sleep(self.delay)
                return p

        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
        ) as progress:
            task = progress.add_task("从 CVF 补全摘要...", total=len(updated))
            coros = [fetch_abstract(p) for p in updated]
            for fut in asyncio.as_completed(coros):
                result = await fut
                enriched_map[result.paper_id] = result
                progress.advance(task)

        # 合并结果（保持顺序）
        result_list = []
        for p in papers:
            if p.paper_id in enriched_map:
                result_list.append(enriched_map[p.paper_id])
            else:
                result_list.append(p)

        filled = sum(1 for p in result_list if p.abstract)
        logger.info(f"CVF 补全完成：{filled}/{len(papers)} 篇有摘要")
        return result_list

    async def _build_cvf_map(self, conference: str, year: int) -> dict[str, dict]:
        """从 CVF Open Access 列表页构建 title → {paper_url, pdf_url} 映射"""
        def _norm(t: str) -> str:
            return re.sub(r"[^a-z0-9]", "", t.lower())

        url = f"{CVF_BASE}/{conference}{year}?day=all"
        try:
            html = await self._get(url)
        except Exception as e:
            logger.warning(f"CVF 列表页获取失败: {e}")
            return {}

        soup = BeautifulSoup(html, "lxml")
        result = {}
        for dt in soup.select("dt.ptitle"):
            a = dt.select_one("a")
            if not a:
                continue
            title = a.get_text(strip=True)
            paper_path = a.get("href", "")
            paper_url = f"{CVF_BASE}{paper_path}" if paper_path.startswith("/") else paper_path

            # 找 PDF
            pdf_url = ""
            sib = dt.next_sibling
            dd_count = 0
            while sib and dd_count < 2:
                if hasattr(sib, "name") and sib.name == "dd":
                    if dd_count == 1:
                        for link in sib.select("a"):
                            href = link.get("href", "")
                            if href.endswith(".pdf"):
                                pdf_url = f"{CVF_BASE}{href}" if href.startswith("/") else href
                                break
                    dd_count += 1
                elif hasattr(sib, "name") and sib.name == "dt":
                    break
                sib = sib.next_sibling

            result[_norm(title)] = {"paper_url": paper_url, "pdf_url": pdf_url}

        return result

    async def enrich_batch(self, papers: list[Paper], concurrency: int = 10) -> list[Paper]:
        """
        完整补全流程：
        1. 从 CVF Open Access 批量补全（推荐，适合 CVPR/ICCV/ECCV）
        2. arXiv fallback（仅对仍缺摘要的论文）
        """
        papers = await self.enrich_from_cvf_batch(papers)

        # arXiv fallback
        still_missing = [p for p in papers if not p.abstract]
        if still_missing:
            logger.info(f"arXiv fallback：{len(still_missing)} 篇")
            sem = asyncio.Semaphore(2)  # arXiv 限速

            async def arxiv_enrich(p: Paper) -> Paper:
                async with sem:
                    return await self.arxiv.enrich_abstract(p)

            with Progress(SpinnerColumn(), TextColumn("{task.description}"), MofNCompleteColumn()) as progress:
                task = progress.add_task("arXiv 补全...", total=len(still_missing))
                coros = [arxiv_enrich(p) for p in still_missing]
                arxiv_results = {}
                for fut in asyncio.as_completed(coros):
                    r = await fut
                    arxiv_results[r.paper_id] = r
                    progress.advance(task)

            papers = [arxiv_results.get(p.paper_id, p) for p in papers]

        final_filled = sum(1 for p in papers if p.abstract)
        logger.info(f"摘要补全最终结果：{final_filled}/{len(papers)} 篇")
        return papers
