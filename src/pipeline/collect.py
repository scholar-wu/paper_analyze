"""Pipeline: collect —— 调用 adapter 采集论文，保存 raw + normalized JSONL"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import yaml
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.adapters import ADAPTER_REGISTRY, Paper
from src.storage import SQLiteStore

logger = logging.getLogger(__name__)


def _load_settings(config_dir: Path) -> dict:
    with open(config_dir / "settings.yaml") as f:
        return yaml.safe_load(f)

def _load_conferences(config_dir: Path) -> dict:
    with open(config_dir / "conferences.yaml") as f:
        return yaml.safe_load(f)["conferences"]


async def collect_conference(
    conference: str,
    year: int,
    config_dir: Path,
    project_root: Path,
    primary_adapter: str = "cvpr",
) -> list[Paper]:
    settings = _load_settings(config_dir)
    conferences = _load_conferences(config_dir)

    conf_cfg = conferences.get(conference, {})
    adapters_cfg = conf_cfg.get("adapters", [{"name": primary_adapter, "priority": 1}])
    delay = settings["collection"]["request_delay"]
    ua = settings["collection"]["user_agent"]

    # 按 priority 排序，取第一个可用 adapter 采集主列表
    adapters_cfg_sorted = sorted(adapters_cfg, key=lambda x: x["priority"])
    primary_cfg = adapters_cfg_sorted[0]

    AdapterCls = ADAPTER_REGISTRY.get(primary_cfg["name"])
    if not AdapterCls:
        raise ValueError(f"未知 adapter: {primary_cfg['name']}")

    adapter = AdapterCls(delay=delay, user_agent=ua)
    papers: list[Paper] = []

    raw_dir = project_root / settings["storage"]["raw_dir"] / conference / str(year)
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = project_root / settings["storage"]["normalized_dir"]
    norm_dir.mkdir(parents=True, exist_ok=True)

    raw_file = raw_dir / "papers_raw.jsonl"
    norm_file = norm_dir / f"{conference}_{year}.jsonl"

    with Progress(SpinnerColumn(), TextColumn("{task.description}")) as progress:
        task = progress.add_task(f"采集 {conference} {year}...", total=None)

        with open(raw_file, "w", encoding="utf-8") as raw_f, \
             open(norm_file, "w", encoding="utf-8") as norm_f:

            async for paper in adapter.fetch(conference, year):
                papers.append(paper)
                raw_f.write(json.dumps(paper.to_jsonl_dict(), ensure_ascii=False) + "\n")
                norm_f.write(json.dumps(paper.to_jsonl_dict(), ensure_ascii=False) + "\n")
                progress.update(task, description=f"采集 {conference} {year}... {len(papers)} 篇")
                await asyncio.sleep(0)

    logger.info(f"采集完成: {conference} {year} — {len(papers)} 篇，保存至 {norm_file}")
    return papers


def save_to_db(papers: list[Paper], db_path: Path) -> int:
    """批量写入 SQLite"""
    store = SQLiteStore(db_path)
    records = [p.to_storage_dict() for p in papers]
    return store.upsert_papers_bulk(records)


def load_normalized(conference: str, year: int, norm_dir: Path) -> list[Paper]:
    """从 JSONL 加载已标准化的论文"""
    path = norm_dir / f"{conference}_{year}.jsonl"
    if not path.exists():
        return []
    papers = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                papers.append(Paper(**data))
    return papers
