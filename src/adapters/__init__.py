from .base import BaseAdapter, Paper
from .cvpr import CVPRAdapter
from .cvf_openaccess import CVFOpenAccessAdapter
from .openreview import OpenReviewAdapter
from .arxiv import ArxivAdapter

ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {
    "cvpr": CVPRAdapter,
    "cvf_openaccess": CVFOpenAccessAdapter,
    "openreview": OpenReviewAdapter,
    "arxiv": ArxivAdapter,
}

__all__ = [
    "BaseAdapter", "Paper",
    "CVPRAdapter", "CVFOpenAccessAdapter", "OpenReviewAdapter", "ArxivAdapter",
    "ADAPTER_REGISTRY",
]
