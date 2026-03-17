"""Analysis: trends —— 多届会议趋势对比"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.storage import SQLiteStore
from .hotspot import compute_topic_frequency, extract_ngrams


def build_trend_df(
    db_path: Path,
    config_dir: Path,
    conferences: list[str] | None = None,
    years: list[int] | None = None,
) -> pd.DataFrame:
    """
    构建趋势对比 DataFrame。
    columns: conference, year, topic, count
    """
    store = SQLiteStore(db_path)
    rows = []

    # 获取所有 (conference, year) 组合
    all_papers = store.query_papers(limit=100000)
    pairs: set[tuple[str, int]] = set()
    for p in all_papers:
        c, y = p["conference"], p["year"]
        if conferences and c not in conferences:
            continue
        if years and y not in years:
            continue
        pairs.add((c, y))

    for conf, year in sorted(pairs):
        papers = store.query_papers(conference=conf, year=year, limit=100000)
        freq = compute_topic_frequency(papers, config_dir)
        for topic, count in freq.items():
            rows.append({"conference": conf, "year": year, "topic": topic, "count": count})

    return pd.DataFrame(rows, columns=["conference", "year", "topic", "count"])


def build_keyword_trend_df(
    db_path: Path,
    keyword: str,
    conferences: list[str] | None = None,
    years: list[int] | None = None,
) -> pd.DataFrame:
    """统计特定关键词在各届会议中的出现频次"""
    store = SQLiteStore(db_path)
    all_papers = store.query_papers(limit=100000)

    rows = []
    pairs: set[tuple[str, int]] = set()
    for p in all_papers:
        c, y = p["conference"], p["year"]
        if conferences and c not in conferences:
            continue
        if years and y not in years:
            continue
        pairs.add((c, y))

    for conf, year in sorted(pairs):
        papers = store.query_papers(conference=conf, year=year, limit=100000)
        kw_lower = keyword.lower()
        count = sum(
            1 for p in papers
            if kw_lower in (p.get("title", "") + " " + p.get("abstract", "")).lower()
        )
        rows.append({"conference": conf, "year": year, "keyword": keyword, "count": count})

    return pd.DataFrame(rows, columns=["conference", "year", "keyword", "count"])
