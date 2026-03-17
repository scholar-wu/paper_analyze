"""Pipeline: cluster —— UMAP 降维 + HDBSCAN 聚类 + BERTopic 主题标签"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.storage import SQLiteStore, ParquetStore

logger = logging.getLogger(__name__)


class ClusterPipeline:
    def __init__(
        self,
        umap_n_components: int = 2,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        hdbscan_min_cluster_size: int = 10,
        hdbscan_min_samples: int = 5,
        bertopic_top_n_words: int = 10,
        random_state: int = 42,
    ):
        self.umap_params = dict(
            n_components=umap_n_components,
            n_neighbors=umap_n_neighbors,
            min_dist=umap_min_dist,
            metric="cosine",
            random_state=random_state,
        )
        self.hdbscan_params = dict(
            min_cluster_size=hdbscan_min_cluster_size,
            min_samples=hdbscan_min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        self.bertopic_top_n = bertopic_top_n_words

    def run(
        self,
        paper_ids: list[str],
        vectors: np.ndarray,
        texts: list[str],
        conference: str,
        year: int,
        embeddings_dir: Path,
        db_path: Path,
    ) -> dict:
        """
        完整聚类流程：
        1. UMAP 降至 2D（用于可视化）
        2. UMAP 降至更高维（用于 HDBSCAN，效果更好）
        3. HDBSCAN 聚类
        4. BERTopic 生成主题标签
        返回聚类结果 dict
        """
        import umap
        import hdbscan as hdbscan_lib

        logger.info(f"UMAP 降维（可视化 2D）...")
        reducer_2d = umap.UMAP(**self.umap_params)
        coords_2d = reducer_2d.fit_transform(vectors)

        logger.info(f"UMAP 降维（高维聚类用）...")
        reducer_hd = umap.UMAP(
            n_components=min(50, vectors.shape[1] - 1),
            n_neighbors=self.umap_params["n_neighbors"],
            metric=self.umap_params["metric"],
            random_state=self.umap_params.get("random_state", 42),
        )
        vecs_hd = reducer_hd.fit_transform(vectors)

        logger.info(f"HDBSCAN 聚类...")
        clusterer = hdbscan_lib.HDBSCAN(**self.hdbscan_params)
        cluster_ids = clusterer.fit_predict(vecs_hd)
        probabilities = clusterer.probabilities_.tolist()

        n_clusters = len(set(cluster_ids)) - (1 if -1 in cluster_ids else 0)
        n_noise = sum(1 for c in cluster_ids if c == -1)
        logger.info(f"聚类完成：{n_clusters} 个簇，{n_noise} 篇噪声论文")

        # BERTopic 主题标签
        topic_labels = self._get_topic_labels(cluster_ids, texts)

        # 保存 Parquet
        pstore = ParquetStore(embeddings_dir)
        pstore.save_cluster_result(paper_ids, cluster_ids.tolist(), coords_2d, probabilities, conference, year)

        # 写入 SQLite
        db = SQLiteStore(db_path)
        cluster_records = [
            {
                "paper_id": pid,
                "cluster_id": int(cid),
                "topic_label": topic_labels.get(int(cid), f"Cluster {cid}"),
                "probability": float(prob),
                "umap_x": float(coords_2d[i, 0]),
                "umap_y": float(coords_2d[i, 1]),
            }
            for i, (pid, cid, prob) in enumerate(zip(paper_ids, cluster_ids, probabilities))
        ]
        db.upsert_clusters_bulk(cluster_records)
        logger.info(f"聚类结果已写入 SQLite")

        return {
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "topic_labels": topic_labels,
            "cluster_ids": cluster_ids.tolist(),
            "coords_2d": coords_2d,
        }

    def _get_topic_labels(self, cluster_ids: np.ndarray, texts: list[str]) -> dict[int, str]:
        """使用 BERTopic 为每个簇生成主题标签（基于每簇代表性文本）"""
        try:
            from bertopic import BERTopic
            from sklearn.feature_extraction.text import CountVectorizer

            unique_ids = sorted(set(cluster_ids.tolist()))
            valid_ids = [cid for cid in unique_ids if cid != -1]
            if not valid_ids:
                return {}

            # 每个簇取最多 200 篇代表性文本，合并成单段用于关键词提取
            cluster_texts: dict[int, list[str]] = {cid: [] for cid in valid_ids}
            for text, cid in zip(texts, cluster_ids.tolist()):
                if cid != -1 and len(cluster_texts[cid]) < 200:
                    cluster_texts[cid].append(text)

            # 用 CountVectorizer 提取每簇高频词作为标签
            labels: dict[int, str] = {}
            vectorizer = CountVectorizer(max_features=20, stop_words="english", ngram_range=(1, 2))
            for cid in valid_ids:
                cluster_docs = cluster_texts[cid]
                if not cluster_docs:
                    labels[cid] = f"Topic {cid}"
                    continue
                try:
                    X = vectorizer.fit_transform(cluster_docs)
                    scores = X.sum(axis=0).A1
                    feature_names = vectorizer.get_feature_names_out()
                    top_indices = scores.argsort()[::-1][:4]
                    top_words = [feature_names[i] for i in top_indices]
                    labels[cid] = " / ".join(top_words)
                except Exception:
                    labels[cid] = f"Topic {cid}"
            return labels

        except Exception as e:
            logger.warning(f"主题标签生成失败（{e}），使用默认标签")
            unique_ids = sorted(set(cluster_ids.tolist()))
            return {cid: f"Topic {cid}" for cid in unique_ids if cid != -1}
