"""Pipeline: export —— 将分析结果导出为多种格式"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from src.storage import SQLiteStore

logger = logging.getLogger(__name__)


def export_csv(db_path: Path, out_path: Path, conference: str | None = None, year: int | None = None) -> Path:
    """导出论文列表为 CSV"""
    store = SQLiteStore(db_path)
    papers = store.query_papers(conference=conference, year=year, limit=100000)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["paper_id", "conference", "year", "title", "abstract",
              "authors", "normalized_category", "session", "pdf_url", "source_url"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for p in papers:
            p["authors"] = "; ".join(p.get("authors", []))
            writer.writerow(p)

    logger.info(f"已导出 {len(papers)} 篇论文至 {out_path}")
    return out_path


def export_json(db_path: Path, out_path: Path, conference: str | None = None, year: int | None = None) -> Path:
    """导出论文列表为 JSON"""
    store = SQLiteStore(db_path)
    papers = store.query_papers(conference=conference, year=year, limit=100000)
    clusters_df = store.get_clusters_df()

    cluster_map = {}
    if not clusters_df.empty:
        for _, row in clusters_df.iterrows():
            cluster_map[row["paper_id"]] = {
                "cluster_id": int(row["cluster_id"]),
                "topic_label": row["topic_label"],
                "umap_x": float(row["umap_x"]),
                "umap_y": float(row["umap_y"]),
            }

    for p in papers:
        p["cluster"] = cluster_map.get(p["paper_id"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(papers, f, ensure_ascii=False, indent=2)

    logger.info(f"已导出 {len(papers)} 篇论文至 {out_path}")
    return out_path


def export_stats(db_path: Path, conference: str | None = None, year: int | None = None) -> dict:
    """返回统计摘要"""
    store = SQLiteStore(db_path)
    total = store.count_papers(conference=conference, year=year)
    categories = {}
    for cat in ["oral", "spotlight", "highlight", "poster"]:
        categories[cat] = store.count_papers(conference=conference, year=year)  # placeholder

    top_kw = store.get_top_keywords(conference=conference, year=year, top_n=20)

    return {
        "total": total,
        "conference": conference,
        "year": year,
        "top_keywords": top_kw,
    }
