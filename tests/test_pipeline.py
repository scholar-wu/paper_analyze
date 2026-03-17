"""测试 pipeline 模块"""
from __future__ import annotations

import pytest
from src.adapters.base import Paper
from src.pipeline.normalize import normalize_category, normalize_paper, dedup_papers, normalize_batch


class TestNormalizeCategory:
    def test_known_categories(self):
        assert normalize_category("Oral") == "oral"
        assert normalize_category("Spotlight") == "spotlight"
        assert normalize_category("Highlight") == "highlight"
        assert normalize_category("award candidate") == "highlight"
        assert normalize_category("Poster") == "poster"
        assert normalize_category("Poster Session 3") == "poster"

    def test_empty(self):
        assert normalize_category("") == ""

    def test_unknown(self):
        assert normalize_category("Unknown Category") == "poster"


class TestNormalizePaper:
    def test_cleans_whitespace(self):
        p = Paper(conference="CVPR", year=2025, title="  Test   Paper  ", abstract="  Some  abstract  ")
        result = normalize_paper(p)
        assert result.title == "Test Paper"
        assert result.abstract == "Some abstract"

    def test_deduplicates_authors(self):
        p = Paper(conference="CVPR", year=2025, title="Test", authors=["Alice", "alice", "Bob", "Bob"])
        result = normalize_paper(p)
        assert len(result.authors) == 2

    def test_sets_normalized_category(self):
        p = Paper(conference="CVPR", year=2025, title="Test", raw_category="Oral Presentation")
        result = normalize_paper(p)
        assert result.normalized_category == "oral"

    def test_keeps_existing_normalized_category(self):
        p = Paper(conference="CVPR", year=2025, title="Test", raw_category="Oral", normalized_category="spotlight")
        result = normalize_paper(p)
        assert result.normalized_category == "spotlight"  # 不覆盖已有值


class TestDedupPapers:
    def test_removes_duplicates(self):
        papers = [
            Paper(conference="CVPR", year=2025, title="Test Paper", paper_id="a"),
            Paper(conference="CVPR", year=2025, title="Test Paper", paper_id="b"),
        ]
        result = dedup_papers(papers)
        assert len(result) == 1

    def test_prefers_paper_with_abstract(self):
        papers = [
            Paper(conference="CVPR", year=2025, title="Test Paper", paper_id="a", abstract=""),
            Paper(conference="CVPR", year=2025, title="Test Paper", paper_id="b", abstract="Found abstract"),
        ]
        result = dedup_papers(papers)
        assert len(result) == 1
        assert result[0].abstract == "Found abstract"

    def test_keeps_different_papers(self):
        papers = [
            Paper(conference="CVPR", year=2025, title="Paper One"),
            Paper(conference="CVPR", year=2025, title="Paper Two"),
        ]
        result = dedup_papers(papers)
        assert len(result) == 2
