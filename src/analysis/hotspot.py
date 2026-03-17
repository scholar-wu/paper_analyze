"""Analysis: hotspot —— 热点关键词统计与分析"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import yaml


def _load_topic_rules(config_dir: Path) -> dict[str, list[str]]:
    path = config_dir / "topics.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        data = yaml.safe_load(f)
    return data.get("topic_rules", {})


def tag_paper_by_rules(text: str, rules: dict[str, list[str]]) -> list[str]:
    """根据规则标签库对论文打标签"""
    text_lower = text.lower()
    matched = []
    for topic, keywords in rules.items():
        for kw in keywords:
            if kw.lower() in text_lower:
                matched.append(topic)
                break
    return matched


def compute_topic_frequency(
    papers: list[dict],
    config_dir: Path,
    text_field: str = "title",
) -> dict[str, int]:
    """计算每个主题的论文频次"""
    rules = _load_topic_rules(config_dir)
    counter: Counter = Counter()
    for p in papers:
        text = f"{p.get('title', '')} {p.get('abstract', '')}"
        tags = tag_paper_by_rules(text, rules)
        for tag in tags:
            counter[tag] += 1
    return dict(counter.most_common())


def extract_ngrams(texts: list[str], n: int = 2, top_k: int = 50) -> list[tuple[str, int]]:
    """从文本中提取高频 n-gram 关键词"""
    counter: Counter = Counter()
    stopwords = {
        "the", "a", "an", "of", "for", "in", "on", "and", "to", "with",
        "via", "by", "from", "using", "based", "model", "method", "approach",
    }
    for text in texts:
        words = re.findall(r"\b[a-z][a-z\-]{1,}\b", text.lower())
        words = [w for w in words if w not in stopwords and len(w) > 2]
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i : i + n])
            counter[gram] += 1
    return counter.most_common(top_k)


def compute_category_stats(papers: list[dict]) -> dict[str, int]:
    """统计各 category 论文数量"""
    counter: Counter = Counter()
    for p in papers:
        cat = p.get("normalized_category") or "unknown"
        counter[cat] += 1
    return dict(counter)
