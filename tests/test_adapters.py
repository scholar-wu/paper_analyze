"""测试 adapters 模块"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, patch

from src.adapters.base import Paper
from src.adapters.cvpr import CVPRAdapter, _normalize_category
from src.adapters.arxiv import ArxivAdapter


class TestNormalizeCategory:
    def test_oral(self):
        assert _normalize_category("Oral") == "oral"
        assert _normalize_category("ORAL Presentation") == "oral"

    def test_spotlight(self):
        assert _normalize_category("Spotlight") == "spotlight"

    def test_highlight(self):
        assert _normalize_category("Highlight") == "highlight"
        assert _normalize_category("Award Candidate") == "highlight"

    def test_poster_session(self):
        assert _normalize_category("Poster Session 5") == "poster"
        assert _normalize_category("poster session 12") == "poster"

    def test_empty(self):
        assert _normalize_category("") == "poster"


class TestPaperModel:
    def test_auto_paper_id(self):
        p = Paper(conference="CVPR", year=2025, title="Test Paper")
        assert len(p.paper_id) == 16

    def test_explicit_paper_id(self):
        p = Paper(conference="CVPR", year=2025, title="Test", paper_id="myid")
        assert p.paper_id == "myid"

    def test_to_storage_dict(self):
        p = Paper(
            conference="CVPR", year=2025, title="Test",
            authors=["Alice", "Bob"],
            normalized_category="oral",
        )
        d = p.to_storage_dict()
        assert d["conference"] == "CVPR"
        assert '"Alice"' in d["authors_json"]

    def test_to_jsonl_dict(self):
        p = Paper(conference="ICCV", year=2023, title="Demo")
        d = p.to_jsonl_dict()
        assert isinstance(d["collected_at"], str)
        assert d["year"] == 2023


class TestArxivAdapter:
    @pytest.mark.asyncio
    async def test_enrich_skips_if_abstract_exists(self):
        adapter = ArxivAdapter()
        paper = Paper(conference="CVPR", year=2025, title="Test", abstract="Already filled")
        result = await adapter.enrich_abstract(paper)
        assert result.abstract == "Already filled"
