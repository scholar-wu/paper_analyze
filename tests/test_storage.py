"""测试 storage 模块"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.storage import SQLiteStore, ParquetStore
from src.adapters.base import Paper


@pytest.fixture
def tmp_db(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def sample_papers():
    return [
        Paper(
            conference="CVPR", year=2025, paper_id="p001",
            title="Paper One", abstract="Abstract one",
            authors=["Alice", "Bob"], normalized_category="oral",
        ),
        Paper(
            conference="CVPR", year=2025, paper_id="p002",
            title="Paper Two", abstract="Abstract two",
            authors=["Charlie"], normalized_category="poster",
        ),
        Paper(
            conference="ICCV", year=2023, paper_id="p003",
            title="Paper Three", abstract="Abstract three",
            normalized_category="oral",
        ),
    ]


class TestSQLiteStore:
    def test_upsert_and_query(self, tmp_db, sample_papers):
        store = SQLiteStore(tmp_db)
        records = [p.to_storage_dict() for p in sample_papers]
        n = store.upsert_papers_bulk(records)
        assert n == 3

        results = store.query_papers(conference="CVPR", year=2025)
        assert len(results) == 2

    def test_upsert_overwrites(self, tmp_db, sample_papers):
        store = SQLiteStore(tmp_db)
        paper = sample_papers[0]
        store.upsert_paper(paper.to_storage_dict())

        updated = paper.model_copy(update={"abstract": "Updated abstract"})
        store.upsert_paper(updated.to_storage_dict())

        result = store.get_paper("p001")
        assert result is not None
        assert result["abstract"] == "Updated abstract"

    def test_count(self, tmp_db, sample_papers):
        store = SQLiteStore(tmp_db)
        store.upsert_papers_bulk([p.to_storage_dict() for p in sample_papers])
        assert store.count_papers(conference="CVPR") == 2
        assert store.count_papers(conference="ICCV") == 1
        assert store.count_papers() == 3

    def test_cluster_upsert(self, tmp_db, sample_papers):
        store = SQLiteStore(tmp_db)
        store.upsert_papers_bulk([p.to_storage_dict() for p in sample_papers])

        records = [
            {"paper_id": "p001", "cluster_id": 0, "topic_label": "Vision", "probability": 0.9, "umap_x": 1.0, "umap_y": 2.0},
            {"paper_id": "p002", "cluster_id": 1, "topic_label": "3D", "probability": 0.8, "umap_x": 3.0, "umap_y": 4.0},
        ]
        n = store.upsert_clusters_bulk(records)
        assert n == 2

        df = store.get_clusters_df()
        assert len(df) == 2
        assert "topic_label" in df.columns


class TestParquetStore:
    def test_save_load_embeddings(self, tmp_path):
        import numpy as np
        store = ParquetStore(tmp_path)
        paper_ids = ["p001", "p002", "p003"]
        vectors = np.random.randn(3, 128).astype("float32")

        path = store.save_embeddings(paper_ids, vectors, "CVPR", 2025, "test-model")
        assert path.exists()

        result = store.load_embeddings("CVPR", 2025, "test-model")
        assert result is not None
        ids_loaded, vecs_loaded = result
        assert ids_loaded == paper_ids
        assert vecs_loaded.shape == (3, 128)
