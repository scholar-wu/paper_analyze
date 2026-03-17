"""Analysis: topic_model —— BERTopic 封装，支持 fit/transform/查询"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class TopicModel:
    """BERTopic 的封装，提供更简洁的接口"""

    def __init__(self, top_n_words: int = 10, nr_topics: str | int = "auto"):
        self.top_n_words = top_n_words
        self.nr_topics = nr_topics
        self._model = None

    def fit(self, texts: list[str], embeddings: np.ndarray | None = None):
        from bertopic import BERTopic
        logger.info(f"训练 BERTopic 模型（{len(texts)} 篇文档）...")
        self._model = BERTopic(
            nr_topics=self.nr_topics,
            top_n_words=self.top_n_words,
            verbose=True,
        )
        if embeddings is not None:
            self._model.fit(texts, embeddings=embeddings)
        else:
            self._model.fit(texts)
        logger.info(f"发现 {len(self._model.get_topics())} 个主题")
        return self

    def get_topic_info(self) -> list[dict]:
        if not self._model:
            return []
        df = self._model.get_topic_info()
        return df.to_dict(orient="records")

    def get_topic_words(self, topic_id: int) -> list[tuple[str, float]]:
        if not self._model:
            return []
        return self._model.get_topic(topic_id) or []

    def get_label(self, topic_id: int, n: int = 4) -> str:
        words = self.get_topic_words(topic_id)
        if not words:
            return f"Topic {topic_id}"
        return " / ".join(w for w, _ in words[:n])

    def save(self, path: Path) -> None:
        if self._model:
            self._model.save(str(path))

    def load(self, path: Path) -> "TopicModel":
        from bertopic import BERTopic
        self._model = BERTopic.load(str(path))
        return self
