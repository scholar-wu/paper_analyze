"""OpenReview Adapter —— 通过 OpenReview REST API 获取论文元数据"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseAdapter, Paper

OPENREVIEW_API = "https://api2.openreview.net"


class OpenReviewAdapter(BaseAdapter):
    name = "openreview"

    def __init__(self, delay: float = 0.5, timeout: int = 30, user_agent: str = "PaperAnalyzeBot/1.0"):
        self.delay = delay
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def _get_json(self, url: str, params: dict) -> dict:
        async with httpx.AsyncClient(headers=self.headers, timeout=self.timeout) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

    async def _get_venue_id(self, conference: str, year: int) -> str | None:
        """根据会议名和年份猜测 OpenReview venue ID"""
        venue_map = {
            "CVPR": f"thecvf.com/CVPR/{year}/Conference",
            "ICCV": f"thecvf.com/ICCV/{year}/Conference",
            "ECCV": f"ECCV.cc/{year}/Conference",
            "NeurIPS": f"NeurIPS.cc/{year}/Conference",
            "ICLR": f"ICLR.cc/{year}/Conference",
        }
        return venue_map.get(conference.upper())

    async def fetch(self, conference: str, year: int) -> AsyncIterator[Paper]:
        venue_id = await self._get_venue_id(conference, year)
        if not venue_id:
            return

        offset = 0
        batch = 100

        while True:
            try:
                data = await self._get_json(
                    f"{OPENREVIEW_API}/notes",
                    params={
                        "venue": venue_id,
                        "limit": batch,
                        "offset": offset,
                        "details": "replyCount",
                    },
                )
            except Exception:
                break

            notes = data.get("notes", [])
            if not notes:
                break

            for note in notes:
                content = note.get("content", {})
                title_field = content.get("title", {})
                title = title_field.get("value", "") if isinstance(title_field, dict) else str(title_field)
                if not title:
                    continue

                abstract_field = content.get("abstract", {})
                abstract = abstract_field.get("value", "") if isinstance(abstract_field, dict) else str(abstract_field)

                authors_field = content.get("authors", {})
                if isinstance(authors_field, dict):
                    authors = authors_field.get("value", [])
                elif isinstance(authors_field, list):
                    authors = authors_field
                else:
                    authors = []

                venue_field = content.get("venue", {})
                venue_str = venue_field.get("value", "") if isinstance(venue_field, dict) else str(venue_field)
                raw_category = venue_str

                decision = content.get("venueid", {})
                if isinstance(decision, dict):
                    decision = decision.get("value", "")

                paper_id = note.get("id", "")
                paper_url = f"https://openreview.net/forum?id={paper_id}" if paper_id else ""

                paper = Paper(
                    conference=conference,
                    year=year,
                    paper_id=paper_id,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    raw_category=raw_category,
                    source_url=paper_url,
                )
                yield paper

            offset += len(notes)
            if len(notes) < batch:
                break

            await asyncio.sleep(self.delay)

    async def enrich_abstract(self, paper: Paper) -> Paper:
        """通过 paper_id 从 OpenReview API 获取摘要"""
        if paper.abstract or not paper.paper_id:
            return paper

        try:
            data = await self._get_json(
                f"{OPENREVIEW_API}/notes",
                params={"id": paper.paper_id},
            )
            notes = data.get("notes", [])
            if notes:
                content = notes[0].get("content", {})
                abstract_field = content.get("abstract", {})
                abstract = abstract_field.get("value", "") if isinstance(abstract_field, dict) else str(abstract_field)
                if abstract:
                    paper = paper.model_copy(update={"abstract": abstract})
        except Exception:
            pass

        return paper
