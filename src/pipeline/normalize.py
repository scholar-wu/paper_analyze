"""Pipeline: normalize —— 字段标准化、去重、category 映射"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.adapters import Paper

_SESSION_RE = re.compile(r"poster session\s*\d+", re.IGNORECASE)

CATEGORY_MAP = {
    "oral": "oral",
    "spotlight": "spotlight",
    "highlight": "highlight",
    "award candidate": "highlight",
    "poster": "poster",
}


def normalize_category(raw: str, conf_map: dict | None = None) -> str:
    lower = raw.strip().lower()
    mapping = conf_map or CATEGORY_MAP
    for key, val in mapping.items():
        if key in lower:
            return val
    if _SESSION_RE.search(lower):
        return "poster"
    if not lower:
        return ""
    return "poster"


def normalize_paper(paper: Paper, conf_category_map: dict | None = None) -> Paper:
    """对单篇论文做字段标准化"""
    updates: dict = {}

    # 清理标题和摘要中的多余空白
    updates["title"] = re.sub(r"\s+", " ", paper.title.strip())
    if paper.abstract:
        updates["abstract"] = re.sub(r"\s+", " ", paper.abstract.strip())

    # 作者去重并清理
    seen = set()
    clean_authors = []
    for a in paper.authors:
        a = a.strip()
        if a and a.lower() not in seen:
            seen.add(a.lower())
            clean_authors.append(a)
    updates["authors"] = clean_authors

    # category 标准化
    if not paper.normalized_category:
        updates["normalized_category"] = normalize_category(paper.raw_category, conf_category_map)

    return paper.model_copy(update=updates)


def dedup_papers(papers: list[Paper]) -> list[Paper]:
    """按 (conference, year, normalized_title) 去重"""
    seen: dict[str, Paper] = {}
    for p in papers:
        key = f"{p.conference}_{p.year}_{re.sub(r'[^a-z0-9]', '', p.title.lower())}"
        if key not in seen or (not seen[key].abstract and p.abstract):
            seen[key] = p
    return list(seen.values())


def normalize_batch(papers: list[Paper], conf_category_map: dict | None = None) -> list[Paper]:
    normalized = [normalize_paper(p, conf_category_map) for p in papers]
    return dedup_papers(normalized)


def save_normalized(papers: list[Paper], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p.to_jsonl_dict(), ensure_ascii=False) + "\n")
