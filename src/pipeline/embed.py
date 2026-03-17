"""Pipeline: embed —— 使用 sentence-transformers 生成论文 embedding"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import yaml
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn

from src.adapters import Paper
from src.storage import ParquetStore, SQLiteStore

logger = logging.getLogger(__name__)


def _build_text(paper: Paper) -> str:
    """拼接标题和摘要作为 embedding 输入"""
    parts = [paper.title.strip()]
    if paper.abstract:
        parts.append(paper.abstract.strip())
    return " ".join(parts)


class EmbedPipeline:
    def __init__(self, model_name: str, batch_size: int = 64, device: str = "cpu"):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"加载 embedding 模型: {self.model_name}")
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(
        self,
        papers: list[Paper],
        conference: str,
        year: int,
        embeddings_dir: Path,
        db_path: Path,
    ) -> np.ndarray:
        """
        生成 embedding 向量，保存至 Parquet，并在 SQLite 中记录路径。
        返回 (n_papers, dim) 的 numpy 数组。
        """
        if not papers:
            return np.array([])

        model = self._get_model()
        texts = [_build_text(p) for p in papers]
        paper_ids = [p.paper_id for p in papers]

        logger.info(f"为 {len(texts)} 篇论文生成 embedding...")
        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task = progress.add_task("Embedding...", total=len(texts))
            all_vecs = []
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                vecs = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
                all_vecs.append(vecs)
                progress.advance(task, len(batch))

        vectors = np.vstack(all_vecs).astype(np.float32)

        # 保存 Parquet
        store = ParquetStore(embeddings_dir)
        parquet_path = store.save_embeddings(paper_ids, vectors, conference, year, self.model_name)
        logger.info(f"Embedding 已保存: {parquet_path}")

        # 在 SQLite 中记录
        sqlite_store = SQLiteStore(db_path)
        for pid in paper_ids:
            sqlite_store.upsert_embedding(pid, self.model_name, str(parquet_path))

        return vectors


def load_embeddings(
    conference: str,
    year: int,
    model_name: str,
    embeddings_dir: Path,
) -> tuple[list[str], np.ndarray] | None:
    store = ParquetStore(embeddings_dir)
    return store.load_embeddings(conference, year, model_name)
