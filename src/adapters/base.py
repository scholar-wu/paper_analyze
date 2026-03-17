"""Adapter 抽象基类 + Paper 数据模型"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from datetime import datetime
from typing import AsyncIterator

from pydantic import BaseModel, Field, model_validator


class Paper(BaseModel):
    """统一的论文数据模型"""
    conference: str
    year: int
    paper_id: str = ""           # 若为空，会在 validate 时自动生成
    title: str
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    affiliations: list[str] = Field(default_factory=list)
    raw_category: str = ""
    normalized_category: str = ""
    session: str = ""
    pdf_url: str = ""
    source_url: str = ""
    keywords: list[str] = Field(default_factory=list)
    collected_at: datetime = Field(default_factory=datetime.utcnow)

    @model_validator(mode="after")
    def generate_id(self) -> "Paper":
        """paper_id 为空时，用 conference+year+title 的 hash 生成"""
        if not self.paper_id:
            raw = f"{self.conference}_{self.year}_{self.title}"
            self.paper_id = hashlib.sha1(raw.encode()).hexdigest()[:16]
        return self

    def to_storage_dict(self) -> dict:
        """转换为 SQLite 存储格式（lists 序列化为 JSON）"""
        import json
        return {
            "paper_id": self.paper_id,
            "conference": self.conference,
            "year": self.year,
            "title": self.title,
            "abstract": self.abstract,
            "authors_json": json.dumps(self.authors, ensure_ascii=False),
            "affiliations_json": json.dumps(self.affiliations, ensure_ascii=False),
            "raw_category": self.raw_category,
            "normalized_category": self.normalized_category,
            "session": self.session,
            "pdf_url": self.pdf_url,
            "source_url": self.source_url,
            "collected_at": self.collected_at,
        }

    def to_jsonl_dict(self) -> dict:
        """转换为 JSONL 存储格式"""
        return {
            **self.model_dump(),
            "collected_at": self.collected_at.isoformat(),
        }


class BaseAdapter(ABC):
    """所有 adapter 的抽象基类"""

    name: str = "base"

    @abstractmethod
    async def fetch(self, conference: str, year: int) -> AsyncIterator[Paper]:
        """拉取论文，逐条 yield Paper 对象"""
        ...

    @abstractmethod
    async def enrich_abstract(self, paper: Paper) -> Paper:
        """尝试补全 paper.abstract，返回更新后的 Paper"""
        ...
