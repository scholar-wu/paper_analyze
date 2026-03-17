"""SQLite 存储层 —— CRUD 操作封装"""
import json
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine, select, and_
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from .models import Base, Paper, Embedding, Cluster, Keyword, create_all


class SQLiteStore:
    def __init__(self, db_path: str | Path):
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        create_all(self.engine)

    # ------------------------------------------------------------------ papers
    def upsert_paper(self, data: dict) -> None:
        """插入或更新一条论文记录（以 paper_id 为唯一键）"""
        stmt = (
            insert(Paper)
            .values(**data)
            .on_conflict_do_update(
                index_elements=["paper_id"],
                set_={k: v for k, v in data.items() if k != "paper_id"},
            )
        )
        with Session(self.engine) as s:
            s.execute(stmt)
            s.commit()

    def upsert_papers_bulk(self, records: list[dict]) -> int:
        """批量 upsert，返回实际写入条数"""
        if not records:
            return 0
        with Session(self.engine) as s:
            for data in records:
                stmt = (
                    insert(Paper)
                    .values(**data)
                    .on_conflict_do_update(
                        index_elements=["paper_id"],
                        set_={k: v for k, v in data.items() if k != "paper_id"},
                    )
                )
                s.execute(stmt)
            s.commit()
        return len(records)

    def get_paper(self, paper_id: str) -> Optional[dict]:
        with Session(self.engine) as s:
            row = s.get(Paper, paper_id)  # type: ignore[arg-type]
            if row is None:
                stmt = select(Paper).where(Paper.paper_id == paper_id)
                row = s.execute(stmt).scalar_one_or_none()
            return self._paper_to_dict(row) if row else None

    def query_papers(
        self,
        conference: Optional[str] = None,
        year: Optional[int] = None,
        normalized_category: Optional[str] = None,
        title_contains: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[dict]:
        filters = []
        if conference:
            filters.append(Paper.conference == conference)
        if year:
            filters.append(Paper.year == year)
        if normalized_category:
            filters.append(Paper.normalized_category == normalized_category)
        if title_contains:
            filters.append(Paper.title.ilike(f"%{title_contains}%"))

        stmt = select(Paper)
        if filters:
            stmt = stmt.where(and_(*filters))
        stmt = stmt.limit(limit).offset(offset)

        with Session(self.engine) as s:
            rows = s.execute(stmt).scalars().all()
        return [self._paper_to_dict(r) for r in rows]

    def count_papers(self, conference: Optional[str] = None, year: Optional[int] = None) -> int:
        from sqlalchemy import func
        stmt = select(func.count()).select_from(Paper)
        if conference:
            stmt = stmt.where(Paper.conference == conference)
        if year:
            stmt = stmt.where(Paper.year == year)
        with Session(self.engine) as s:
            return s.execute(stmt).scalar_one()

    # --------------------------------------------------------------- clusters
    def upsert_cluster(self, data: dict) -> None:
        stmt = (
            insert(Cluster)
            .values(**data)
            .on_conflict_do_update(
                index_elements=["paper_id"],
                set_={k: v for k, v in data.items() if k != "paper_id"},
            )
        )
        with Session(self.engine) as s:
            s.execute(stmt)
            s.commit()

    def upsert_clusters_bulk(self, records: list[dict]) -> int:
        if not records:
            return 0
        with Session(self.engine) as s:
            for data in records:
                stmt = (
                    insert(Cluster)
                    .values(**data)
                    .on_conflict_do_update(
                        index_elements=["paper_id"],
                        set_={k: v for k, v in data.items() if k != "paper_id"},
                    )
                )
                s.execute(stmt)
            s.commit()
        return len(records)

    def get_clusters_df(self):
        """返回所有聚类结果（含论文标题）为 pandas DataFrame"""
        import pandas as pd
        with Session(self.engine) as s:
            rows = s.execute(
                select(
                    Cluster.paper_id,
                    Cluster.cluster_id,
                    Cluster.topic_label,
                    Cluster.probability,
                    Cluster.umap_x,
                    Cluster.umap_y,
                    Paper.title,
                    Paper.abstract,
                    Paper.normalized_category,
                    Paper.conference,
                    Paper.year,
                )
                .join(Paper, Paper.paper_id == Cluster.paper_id)
            ).all()
        return pd.DataFrame(rows, columns=[
            "paper_id", "cluster_id", "topic_label", "probability",
            "umap_x", "umap_y", "title", "abstract",
            "normalized_category", "conference", "year",
        ])

    # --------------------------------------------------------------- keywords
    def upsert_keywords_bulk(self, records: list[dict]) -> int:
        if not records:
            return 0
        with Session(self.engine) as s:
            # 先删除该 paper_id 的旧关键词
            paper_ids = list({r["paper_id"] for r in records})
            s.execute(
                Keyword.__table__.delete().where(Keyword.paper_id.in_(paper_ids))
            )
            s.bulk_insert_mappings(Keyword, records)
            s.commit()
        return len(records)

    def get_top_keywords(self, conference: Optional[str] = None, year: Optional[int] = None, top_n: int = 50) -> list[dict]:
        from sqlalchemy import func
        stmt = (
            select(Keyword.keyword, func.sum(Keyword.score).label("total_score"), func.count().label("paper_count"))
            .group_by(Keyword.keyword)
            .order_by(func.sum(Keyword.score).desc())
            .limit(top_n)
        )
        if conference or year:
            stmt = stmt.join(Paper, Paper.paper_id == Keyword.paper_id)
            if conference:
                stmt = stmt.where(Paper.conference == conference)
            if year:
                stmt = stmt.where(Paper.year == year)

        with Session(self.engine) as s:
            rows = s.execute(stmt).all()
        return [{"keyword": r.keyword, "total_score": r.total_score, "paper_count": r.paper_count} for r in rows]

    # ------------------------------------------------------------ embeddings
    def upsert_embedding(self, paper_id: str, model_name: str, vector_path: str) -> None:
        stmt = (
            insert(Embedding)
            .values(paper_id=paper_id, model_name=model_name, vector_path=vector_path)
            .on_conflict_do_update(
                index_elements=["paper_id"],
                set_={"model_name": model_name, "vector_path": vector_path},
            )
        )
        with Session(self.engine) as s:
            s.execute(stmt)
            s.commit()

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _paper_to_dict(row: Paper) -> dict:
        return {
            "paper_id": row.paper_id,
            "conference": row.conference,
            "year": row.year,
            "title": row.title,
            "abstract": row.abstract,
            "authors": json.loads(row.authors_json or "[]"),
            "affiliations": json.loads(row.affiliations_json or "[]"),
            "raw_category": row.raw_category,
            "normalized_category": row.normalized_category,
            "session": row.session,
            "pdf_url": row.pdf_url,
            "source_url": row.source_url,
            "collected_at": row.collected_at.isoformat() if row.collected_at else "",
        }
