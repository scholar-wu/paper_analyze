"""Streamlit 多页面应用 —— 5 个核心模块"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# 确保项目根目录在 sys.path 中
ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage import SQLiteStore
from src.analysis.hotspot import compute_category_stats, compute_topic_frequency, extract_ngrams
from src.analysis.trends import build_trend_df, build_keyword_trend_df

# ------------------------------------------------------------------ 配置
CONFIG_DIR = ROOT / "configs"
DB_PATH = ROOT / "data" / "db" / "papers.db"

st.set_page_config(
    page_title="Paper Insight",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------ 缓存
@st.cache_resource
def get_store():
    return SQLiteStore(DB_PATH)


@st.cache_data(ttl=300)
def load_papers(conference=None, year=None):
    return get_store().query_papers(conference=conference, year=year, limit=100000)


@st.cache_data(ttl=300)
def load_clusters_df():
    return get_store().get_clusters_df()


@st.cache_data(ttl=300)
def load_top_keywords(conference=None, year=None):
    return get_store().get_top_keywords(conference=conference, year=year, top_n=50)


# ------------------------------------------------------------------ 侧边栏
def sidebar_filters():
    st.sidebar.title("🔍 筛选")
    papers_all = get_store().query_papers(limit=100000)
    if not papers_all:
        return None, None

    conferences = sorted(set(p["conference"] for p in papers_all))
    years = sorted(set(p["year"] for p in papers_all), reverse=True)

    conf = st.sidebar.selectbox("会议", ["全部"] + conferences)
    year = st.sidebar.selectbox("年份", ["全部"] + [str(y) for y in years])

    return (conf if conf != "全部" else None), (int(year) if year != "全部" else None)


# ================================================================== 模块 1：数据总览
def page_overview(conference, year):
    st.title("📊 数据总览")

    papers = load_papers(conference, year)
    if not papers:
        st.warning("暂无数据。请先运行 `python main.py collect` 采集论文。")
        return

    total = len(papers)
    cat_stats = compute_category_stats(papers)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("总论文数", total)
    col2.metric("Oral", cat_stats.get("oral", 0))
    col3.metric("Spotlight", cat_stats.get("spotlight", 0))
    col4.metric("Highlight", cat_stats.get("highlight", 0))
    col5.metric("Poster", cat_stats.get("poster", 0))

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("类别分布")
        if cat_stats:
            fig = px.pie(
                values=list(cat_stats.values()),
                names=list(cat_stats.keys()),
                color_discrete_sequence=px.colors.qualitative.Set3,
            )
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("年份 / 会议分布")
        df = pd.DataFrame(papers)
        if "year" in df.columns and "conference" in df.columns:
            group = df.groupby(["conference", "year"]).size().reset_index(name="count")
            fig = px.bar(group, x="year", y="count", color="conference", barmode="group")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("主题频次（规则标签）")
    topic_freq = compute_topic_frequency(papers, CONFIG_DIR)
    if topic_freq:
        tf_df = pd.DataFrame(list(topic_freq.items()), columns=["topic", "count"]).sort_values("count", ascending=False)
        fig = px.bar(tf_df, x="topic", y="count", color="count", color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)


# ================================================================== 模块 2：主题地图
def page_topic_map(conference, year):
    st.title("🗺️ 主题地图")

    df = load_clusters_df()
    if df.empty:
        st.warning("暂无聚类数据。请先运行 `python main.py cluster`。")
        return

    if conference:
        df = df[df["conference"] == conference]
    if year:
        df = df[df["year"] == year]

    if df.empty:
        st.info("当前筛选条件下无聚类数据。")
        return

    # 过滤噪声（cluster_id == -1）
    show_noise = st.checkbox("显示噪声点（cluster_id=-1）", value=False)
    if not show_noise:
        df = df[df["cluster_id"] != -1]

    fig = px.scatter(
        df,
        x="umap_x",
        y="umap_y",
        color="topic_label",
        hover_data={"title": True, "normalized_category": True, "umap_x": False, "umap_y": False},
        title="UMAP 聚类分布图（每点代表一篇论文）",
        height=700,
        opacity=0.7,
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(legend=dict(orientation="v", x=1.02))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("论文详情")
    selected_cluster = st.selectbox(
        "选择一个主题簇查看论文",
        options=sorted(df["cluster_id"].unique()),
        format_func=lambda cid: df[df["cluster_id"] == cid]["topic_label"].iloc[0] if len(df[df["cluster_id"] == cid]) > 0 else f"Topic {cid}",
    )
    cluster_papers = df[df["cluster_id"] == selected_cluster][["title", "normalized_category", "conference", "year"]].head(20)
    st.dataframe(cluster_papers, use_container_width=True)


# ================================================================== 模块 3：热点榜
def page_hotspot(conference, year):
    st.title("🔥 热点主题榜")

    papers = load_papers(conference, year)
    if not papers:
        st.warning("暂无数据。")
        return

    st.subheader("规则标签主题频次")
    topic_freq = compute_topic_frequency(papers, CONFIG_DIR)
    if topic_freq:
        tf_df = pd.DataFrame(list(topic_freq.items()), columns=["主题", "论文数"]).sort_values("论文数", ascending=True)
        fig = px.bar(tf_df, x="论文数", y="主题", orientation="h", color="论文数", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("高频词组（bi-gram）")
    texts = [f"{p.get('title','')} {p.get('abstract','')}" for p in papers]
    ngrams = extract_ngrams(texts, n=2, top_k=30)
    if ngrams:
        ng_df = pd.DataFrame(ngrams, columns=["词组", "频次"])
        fig = px.bar(ng_df.head(20), x="频次", y="词组", orientation="h",
                     color="频次", color_continuous_scale="Oranges")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("高频关键词（来自 keywords 表）")
    kws = load_top_keywords(conference, year)
    if kws:
        kw_df = pd.DataFrame(kws).head(30)
        fig = px.bar(kw_df, x="total_score", y="keyword", orientation="h",
                     color="paper_count", color_continuous_scale="Purples")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("聚类主题分布")
    df = load_clusters_df()
    if not df.empty:
        if conference:
            df = df[df["conference"] == conference]
        if year:
            df = df[df["year"] == year]
        df = df[df["cluster_id"] != -1]
        cluster_count = df.groupby(["cluster_id", "topic_label"]).size().reset_index(name="论文数")
        cluster_count = cluster_count.sort_values("论文数", ascending=False).head(20)
        fig = px.bar(cluster_count, x="论文数", y="topic_label", orientation="h",
                     color="论文数", color_continuous_scale="Greens")
        st.plotly_chart(fig, use_container_width=True)


# ================================================================== 模块 4：搜索筛选
def page_search(conference, year):
    st.title("🔎 搜索 & 筛选")

    col1, col2, col3 = st.columns(3)
    with col1:
        title_kw = st.text_input("标题关键词")
    with col2:
        author_kw = st.text_input("作者名")
    with col3:
        cat_filter = st.selectbox("类别", ["全部", "oral", "spotlight", "highlight", "poster"])

    papers = load_papers(conference, year)
    if not papers:
        st.info("暂无数据。")
        return

    # 筛选
    results = papers
    if title_kw:
        results = [p for p in results if title_kw.lower() in p.get("title", "").lower()]
    if author_kw:
        results = [
            p for p in results
            if any(author_kw.lower() in a.lower() for a in p.get("authors", []))
        ]
    if cat_filter != "全部":
        results = [p for p in results if p.get("normalized_category") == cat_filter]

    st.write(f"找到 **{len(results)}** 篇论文")

    if results:
        df = pd.DataFrame(results)[["title", "normalized_category", "session", "conference", "year", "pdf_url"]]
        df.columns = ["标题", "类别", "Session", "会议", "年份", "PDF"]

        # 使 PDF 列可点击
        st.dataframe(
            df,
            column_config={
                "PDF": st.column_config.LinkColumn("PDF"),
            },
            use_container_width=True,
        )

        # 论文详情展开
        st.subheader("论文详情")
        selected_idx = st.number_input("查看第 N 篇（从 1 开始）", min_value=1, max_value=len(results), value=1) - 1
        p = results[int(selected_idx)]
        st.markdown(f"### {p['title']}")
        st.markdown(f"**类别**: {p.get('normalized_category', '')} | **Session**: {p.get('session', '')} | **年份**: {p.get('year', '')}")
        st.markdown(f"**作者**: {', '.join(p.get('authors', []))}")
        if p.get("pdf_url"):
            st.markdown(f"[📄 查看 PDF]({p['pdf_url']})")
        st.markdown("**摘要**:")
        st.write(p.get("abstract") or "_摘要暂缺_")


# ================================================================== 模块 5：趋势对比
def page_trends(conference, year):
    st.title("📈 趋势对比")

    papers_all = get_store().query_papers(limit=100000)
    if not papers_all:
        st.warning("暂无数据。")
        return

    st.subheader("主题跨年趋势")
    trend_df = build_trend_df(DB_PATH, CONFIG_DIR)
    if not trend_df.empty:
        topics_all = sorted(trend_df["topic"].unique())
        selected_topics = st.multiselect("选择主题", topics_all, default=topics_all[:5])
        filtered = trend_df[trend_df["topic"].isin(selected_topics)]
        fig = px.line(
            filtered,
            x="year",
            y="count",
            color="topic",
            line_dash="conference",
            markers=True,
            title="各主题论文数随年份变化",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("关键词追踪")
    kw = st.text_input("输入关键词（如 diffusion, NeRF, VLM）", value="diffusion")
    if kw:
        kw_df = build_keyword_trend_df(DB_PATH, kw)
        if not kw_df.empty:
            fig = px.bar(kw_df, x="year", y="count", color="conference", barmode="group",
                         title=f'"{kw}" 出现频次（按年份 & 会议）')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("未找到该关键词的趋势数据。")


# ================================================================== 主入口
def main():
    conference, year = sidebar_filters()

    page = st.sidebar.radio(
        "导航",
        ["📊 数据总览", "🗺️ 主题地图", "🔥 热点榜", "🔎 搜索", "📈 趋势"],
    )

    if page == "📊 数据总览":
        page_overview(conference, year)
    elif page == "🗺️ 主题地图":
        page_topic_map(conference, year)
    elif page == "🔥 热点榜":
        page_hotspot(conference, year)
    elif page == "🔎 搜索":
        page_search(conference, year)
    elif page == "📈 趋势":
        page_trends(conference, year)


if __name__ == "__main__":
    main()
