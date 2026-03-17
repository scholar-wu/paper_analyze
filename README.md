# Paper Insight

论文采集 + 语义聚类 + 可视化分析 一体化研究系统。

支持会议：**CVPR / ICCV / ECCV**（可通过 `configs/conferences.yaml` 扩展）

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> macOS arm64 建议用 conda 安装科学计算包：
> ```bash
> conda install -c conda-forge umap-learn hdbscan
> pip install bertopic sentence-transformers
> ```

### 2. 采集论文

```bash
python main.py collect --conference CVPR --year 2025
```

### 3. 补全摘要

```bash
python main.py enrich --conference CVPR --year 2025
```

### 4. 生成 Embedding

```bash
python main.py embed --conference CVPR --year 2025
```

### 5. 聚类分析

```bash
python main.py cluster --conference CVPR --year 2025
```

### 6. 启动可视化

```bash
python main.py app
```

浏览器打开 `http://localhost:8501` 即可使用。

### 一键全流程

```bash
python main.py run-all --conference CVPR --year 2025
```

---

## 目录结构

```
paper_analyze/
├── configs/                  # 配置文件
│   ├── conferences.yaml      # 会议源配置
│   ├── topics.yaml           # 主题规则标签
│   └── settings.yaml         # 系统配置
├── data/
│   ├── raw/                  # 原始爬取数据
│   ├── normalized/           # 标准化 JSONL
│   ├── embeddings/           # 向量文件（Parquet）
│   └── db/papers.db          # SQLite 数据库
├── src/
│   ├── adapters/             # 数据源适配器
│   ├── pipeline/             # 采集/分析流水线
│   ├── analysis/             # 主题/热点/趋势分析
│   ├── storage/              # 数据存储层
│   └── app/                  # Streamlit 应用
├── tests/                    # 单元测试
├── main.py                   # CLI 入口
└── requirements.txt
```

---

## 配置说明

### 修改 Embedding 模型

编辑 `configs/settings.yaml`：

```yaml
embedding:
  model_name: "BAAI/bge-large-en-v1.5"  # 可改为 "allenai-specter" 等
  device: "mps"                          # M 系列芯片用 "mps"，CUDA 用 "cuda"
```

### 添加新会议

在 `configs/conferences.yaml` 中按格式添加新会议配置即可。

---

## 运行测试

```bash
python -m pytest tests/ -v
```

---

## 导出数据

```bash
python main.py export --conference CVPR --year 2025 --format csv
python main.py export --conference CVPR --year 2025 --format json
```

## 查看统计

```bash
python main.py stats --conference CVPR --year 2025
```
