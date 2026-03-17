"""
Paper Insight CLI —— 论文采集 + 聚类 + 可视化 一体化系统

使用方法:
  python main.py collect --conference CVPR --year 2025
  python main.py enrich  --conference CVPR --year 2025
  python main.py embed   --conference CVPR --year 2025
  python main.py cluster --conference CVPR --year 2025
  python main.py app
  python main.py run-all --conference CVPR --year 2025
  python main.py export  --conference CVPR --year 2025 --format csv
  python main.py stats   --conference CVPR --year 2025
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import click
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

ROOT = Path(__file__).parent
CONFIG_DIR = ROOT / "configs"
console = Console()

# ------------------------------------------------------------------ 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger = logging.getLogger("paper_insight")


def _load_settings() -> dict:
    with open(CONFIG_DIR / "settings.yaml") as f:
        return yaml.safe_load(f)


def _resolve_paths(settings: dict) -> tuple[Path, Path, Path, Path]:
    """返回 (db_path, norm_dir, embeddings_dir, raw_dir)"""
    db_path = ROOT / settings["database"]["sqlite_path"]
    norm_dir = ROOT / settings["storage"]["normalized_dir"]
    embeddings_dir = ROOT / settings["storage"]["embeddings_dir"]
    raw_dir = ROOT / settings["storage"]["raw_dir"]
    return db_path, norm_dir, embeddings_dir, raw_dir


# ================================================================== CLI 组
@click.group()
def cli():
    """Paper Insight —— 学术会议论文采集与分析系统"""
    pass


# ------------------------------------------------------------------ collect
@cli.command()
@click.option("--conference", "-c", default="CVPR", show_default=True, help="会议名称（CVPR/ICCV/ECCV）")
@click.option("--year", "-y", default=2025, show_default=True, type=int, help="年份")
@click.option("--adapter", default=None, help="强制使用的 adapter（默认自动选择）")
def collect(conference: str, year: int, adapter: str | None):
    """采集论文列表并存储到 JSONL + SQLite"""
    from src.pipeline.collect import collect_conference, save_to_db
    from src.pipeline.normalize import normalize_batch

    settings = _load_settings()
    db_path, norm_dir, _, _ = _resolve_paths(settings)

    console.print(f"[bold blue]采集 {conference} {year}...[/]")

    async def _run():
        return await collect_conference(
            conference=conference,
            year=year,
            config_dir=CONFIG_DIR,
            project_root=ROOT,
            primary_adapter=adapter or conference.lower(),
        )

    papers = asyncio.run(_run())
    if not papers:
        console.print("[yellow]未采集到任何论文，请检查网络或 adapter 配置[/]")
        sys.exit(1)

    # 标准化
    papers = normalize_batch(papers)
    n = save_to_db(papers, db_path)
    console.print(f"[green]✓ 采集完成：{n} 篇论文写入数据库[/]")


# ------------------------------------------------------------------ enrich
@cli.command()
@click.option("--conference", "-c", default="CVPR", show_default=True)
@click.option("--year", "-y", default=2025, show_default=True, type=int)
@click.option("--concurrency", default=5, show_default=True, type=int, help="并发数")
def enrich(conference: str, year: int, concurrency: int):
    """补全缺失的摘要（OpenReview → CVF → arXiv）"""
    from src.pipeline.collect import load_normalized
    from src.pipeline.enrich import EnrichPipeline
    from src.pipeline.collect import save_to_db

    settings = _load_settings()
    db_path, norm_dir, _, _ = _resolve_paths(settings)
    ua = settings["collection"]["user_agent"]
    delay = settings["collection"]["request_delay"]

    papers = load_normalized(conference, year, norm_dir)
    if not papers:
        console.print(f"[yellow]未找到 {conference} {year} 的标准化数据，请先运行 collect[/]")
        sys.exit(1)

    missing = sum(1 for p in papers if not p.abstract)
    console.print(f"共 {len(papers)} 篇论文，其中 {missing} 篇缺少摘要")

    if missing == 0:
        console.print("[green]✓ 所有论文均已有摘要，跳过[/]")
        return

    pipeline = EnrichPipeline(delay=delay, user_agent=ua)
    enriched = asyncio.run(pipeline.enrich_batch(papers, concurrency=concurrency))
    save_to_db(enriched, db_path)
    filled = sum(1 for p in enriched if p.abstract)
    console.print(f"[green]✓ 补全完成：{filled}/{len(enriched)} 篇有摘要[/]")


# ------------------------------------------------------------------ embed
@cli.command()
@click.option("--conference", "-c", default="CVPR", show_default=True)
@click.option("--year", "-y", default=2025, show_default=True, type=int)
@click.option("--model", default=None, help="覆盖默认 embedding 模型")
def embed(conference: str, year: int, model: str | None):
    """生成论文 embedding 向量"""
    from src.pipeline.collect import load_normalized
    from src.pipeline.embed import EmbedPipeline

    settings = _load_settings()
    db_path, norm_dir, embeddings_dir, _ = _resolve_paths(settings)
    embed_cfg = settings["embedding"]
    model_name = model or embed_cfg["model_name"]
    batch_size = embed_cfg["batch_size"]
    device = embed_cfg["device"]

    papers = load_normalized(conference, year, norm_dir)
    if not papers:
        console.print(f"[yellow]未找到 {conference} {year} 的标准化数据[/]")
        sys.exit(1)

    console.print(f"[bold blue]生成 embedding：{len(papers)} 篇论文，模型 {model_name}[/]")
    pipeline = EmbedPipeline(model_name=model_name, batch_size=batch_size, device=device)
    vectors = pipeline.embed(papers, conference, year, embeddings_dir, db_path)
    console.print(f"[green]✓ Embedding 完成：向量形状 {vectors.shape}[/]")


# ------------------------------------------------------------------ cluster
@cli.command()
@click.option("--conference", "-c", default="CVPR", show_default=True)
@click.option("--year", "-y", default=2025, show_default=True, type=int)
@click.option("--model", default=None, help="覆盖默认 embedding 模型名（用于定位向量文件）")
def cluster(conference: str, year: int, model: str | None):
    """UMAP + HDBSCAN + BERTopic 聚类"""
    from src.pipeline.collect import load_normalized
    from src.pipeline.embed import load_embeddings
    from src.pipeline.cluster import ClusterPipeline

    settings = _load_settings()
    db_path, norm_dir, embeddings_dir, _ = _resolve_paths(settings)
    model_name = model or settings["embedding"]["model_name"]
    cl_cfg = settings["clustering"]

    result = load_embeddings(conference, year, model_name, embeddings_dir)
    if result is None:
        console.print(f"[yellow]未找到向量文件，请先运行 embed[/]")
        sys.exit(1)

    paper_ids, vectors = result
    papers = load_normalized(conference, year, norm_dir)
    id_to_paper = {p.paper_id: p for p in papers}
    texts = [
        f"{id_to_paper[pid].title} {id_to_paper[pid].abstract}"
        if pid in id_to_paper else ""
        for pid in paper_ids
    ]

    console.print(f"[bold blue]聚类 {conference} {year}：{len(paper_ids)} 篇论文[/]")
    pipeline = ClusterPipeline(
        umap_n_components=cl_cfg["umap"]["n_components"],
        umap_n_neighbors=cl_cfg["umap"]["n_neighbors"],
        umap_min_dist=cl_cfg["umap"]["min_dist"],
        hdbscan_min_cluster_size=cl_cfg["hdbscan"]["min_cluster_size"],
        hdbscan_min_samples=cl_cfg["hdbscan"]["min_samples"],
        bertopic_top_n_words=cl_cfg["bertopic"]["top_n_words"],
    )
    result_info = pipeline.run(paper_ids, vectors, texts, conference, year, embeddings_dir, db_path)
    console.print(f"[green]✓ 聚类完成：{result_info['n_clusters']} 个簇，{result_info['n_noise']} 篇噪声[/]")


# ------------------------------------------------------------------ app
@cli.command()
@click.option("--port", default=8501, show_default=True, type=int)
def app(port: int):
    """启动 Streamlit 可视化应用"""
    import subprocess
    app_path = ROOT / "src" / "app" / "streamlit_app.py"
    console.print(f"[bold blue]启动 Streamlit 应用：http://localhost:{port}[/]")
    subprocess.run(["streamlit", "run", str(app_path), "--server.port", str(port)], check=True)


# ------------------------------------------------------------------ export
@cli.command()
@click.option("--conference", "-c", default=None)
@click.option("--year", "-y", default=None, type=int)
@click.option("--format", "fmt", default="csv", type=click.Choice(["csv", "json"]), show_default=True)
@click.option("--output", "-o", default=None, help="输出文件路径")
def export(conference, year, fmt, output):
    """导出论文数据（CSV / JSON）"""
    from src.pipeline.export import export_csv, export_json

    settings = _load_settings()
    db_path, _, _, _ = _resolve_paths(settings)

    suffix = fmt
    out_name = f"{conference or 'all'}_{year or 'all'}.{suffix}"
    out_path = Path(output) if output else ROOT / "data" / out_name

    if fmt == "csv":
        export_csv(db_path, out_path, conference, year)
    else:
        export_json(db_path, out_path, conference, year)

    console.print(f"[green]✓ 已导出至 {out_path}[/]")


# ------------------------------------------------------------------ stats
@cli.command()
@click.option("--conference", "-c", default=None)
@click.option("--year", "-y", default=None, type=int)
def stats(conference, year):
    """显示数据库统计摘要"""
    from src.storage import SQLiteStore
    from src.analysis.hotspot import compute_category_stats

    settings = _load_settings()
    db_path, _, _, _ = _resolve_paths(settings)

    store = SQLiteStore(db_path)
    papers = store.query_papers(conference=conference, year=year, limit=100000)
    cat_stats = compute_category_stats(papers)

    table = Table(title=f"统计摘要 — {conference or '全部'} {year or '全部'}")
    table.add_column("指标", style="cyan")
    table.add_column("数值", style="green")
    table.add_row("总论文数", str(len(papers)))
    for cat, cnt in sorted(cat_stats.items()):
        table.add_row(f"  {cat}", str(cnt))
    console.print(table)


# ------------------------------------------------------------------ run-all
@cli.command("run-all")
@click.option("--conference", "-c", default="CVPR", show_default=True)
@click.option("--year", "-y", default=2025, show_default=True, type=int)
def run_all(conference: str, year: int):
    """依次运行完整流程：collect → enrich → embed → cluster"""
    from click.testing import CliRunner
    runner = CliRunner(mix_stderr=False)

    steps = [
        (collect, {"conference": conference, "year": year, "adapter": None}),
        (enrich,  {"conference": conference, "year": year, "concurrency": 5}),
        (embed,   {"conference": conference, "year": year, "model": None}),
        (cluster, {"conference": conference, "year": year, "model": None}),
    ]

    for cmd, kwargs in steps:
        console.print(f"\n[bold yellow]>>> 运行 {cmd.name}...[/]")
        ctx_args = []
        for k, v in kwargs.items():
            if v is not None:
                ctx_args += [f"--{k.replace('_', '-')}", str(v)]
        result = runner.invoke(cmd, ctx_args, catch_exceptions=False)
        if result.exit_code != 0:
            console.print(f"[red]✗ {cmd.name} 失败[/]")
            sys.exit(result.exit_code)

    console.print("\n[bold green]✓ 全流程完成！运行 `python main.py app` 启动可视化界面[/]")


if __name__ == "__main__":
    cli()
