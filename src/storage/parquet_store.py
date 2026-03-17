"""Parquet 存储层 —— 用于 embedding 向量和聚类结果"""
from pathlib import Path

import numpy as np
import pandas as pd


class ParquetStore:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------- embeddings
    def save_embeddings(
        self,
        paper_ids: list[str],
        vectors: np.ndarray,
        conference: str,
        year: int,
        model_name: str,
    ) -> Path:
        """保存 embedding 矩阵为 Parquet，返回文件路径"""
        path = self.base_dir / f"{conference}_{year}_{model_name.replace('/', '_')}.parquet"
        df = pd.DataFrame(vectors, columns=[f"dim_{i}" for i in range(vectors.shape[1])])
        df.insert(0, "paper_id", paper_ids)
        df.to_parquet(path, index=False)
        return path

    def load_embeddings(
        self, conference: str, year: int, model_name: str
    ) -> tuple[list[str], np.ndarray] | None:
        """加载 embedding，返回 (paper_ids, vectors)"""
        path = self.base_dir / f"{conference}_{year}_{model_name.replace('/', '_')}.parquet"
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        paper_ids = df["paper_id"].tolist()
        vectors = df.drop(columns=["paper_id"]).values.astype(np.float32)
        return paper_ids, vectors

    # ------------------------------------------------------------ clusters
    def save_cluster_result(
        self,
        paper_ids: list[str],
        cluster_ids: list[int],
        umap_coords: np.ndarray,
        probabilities: list[float],
        conference: str,
        year: int,
    ) -> Path:
        path = self.base_dir / f"{conference}_{year}_clusters.parquet"
        df = pd.DataFrame({
            "paper_id": paper_ids,
            "cluster_id": cluster_ids,
            "probability": probabilities,
            "umap_x": umap_coords[:, 0],
            "umap_y": umap_coords[:, 1],
        })
        df.to_parquet(path, index=False)
        return path

    def load_cluster_result(self, conference: str, year: int) -> pd.DataFrame | None:
        path = self.base_dir / f"{conference}_{year}_clusters.parquet"
        if not path.exists():
            return None
        return pd.read_parquet(path)
