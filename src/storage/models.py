"""SQLAlchemy ORM 模型（4张核心表）"""
from datetime import datetime

from sqlalchemy import (
    Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String(256), unique=True, nullable=False, index=True)
    conference = Column(String(32), nullable=False, index=True)
    year = Column(Integer, nullable=False, index=True)
    title = Column(Text, nullable=False)
    abstract = Column(Text, default="")
    authors_json = Column(Text, default="[]")      # JSON 序列化的 list[str]
    affiliations_json = Column(Text, default="[]") # JSON 序列化的 list[str]
    raw_category = Column(String(128), default="")
    normalized_category = Column(String(32), default="", index=True)
    session = Column(String(256), default="")
    pdf_url = Column(Text, default="")
    source_url = Column(Text, default="")
    collected_at = Column(DateTime, default=datetime.utcnow)

    # 关联
    embedding = relationship("Embedding", back_populates="paper", uselist=False, cascade="all, delete-orphan")
    cluster = relationship("Cluster", back_populates="paper", uselist=False, cascade="all, delete-orphan")
    keywords = relationship("Keyword", back_populates="paper", cascade="all, delete-orphan")


class Embedding(Base):
    __tablename__ = "embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String(256), ForeignKey("papers.paper_id", ondelete="CASCADE"), nullable=False, unique=True)
    model_name = Column(String(128), nullable=False)
    vector_path = Column(Text, nullable=False)  # 指向 .npy 或 .parquet 的路径

    paper = relationship("Paper", back_populates="embedding")


class Cluster(Base):
    __tablename__ = "clusters"

    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String(256), ForeignKey("papers.paper_id", ondelete="CASCADE"), nullable=False, unique=True)
    cluster_id = Column(Integer, nullable=False, index=True)
    topic_label = Column(String(256), default="")
    probability = Column(Float, default=0.0)
    umap_x = Column(Float, default=0.0)
    umap_y = Column(Float, default=0.0)

    paper = relationship("Paper", back_populates="cluster")


class Keyword(Base):
    __tablename__ = "keywords"

    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String(256), ForeignKey("papers.paper_id", ondelete="CASCADE"), nullable=False, index=True)
    keyword = Column(String(128), nullable=False)
    score = Column(Float, default=1.0)

    paper = relationship("Paper", back_populates="keywords")


def create_all(engine) -> None:
    Base.metadata.create_all(engine)
