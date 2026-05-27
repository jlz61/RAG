"""检索模块：封装 FAISS 建库、加载、召回，并预留 Hybrid Search 接口。"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import List, Tuple

warnings.filterwarnings(
    "ignore",
    message="`langchain-community` is being sunset*",
    category=DeprecationWarning,
)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class KnowledgeRetriever:
    """团队知识库向量检索器。"""

    def __init__(self, embeddings: Embeddings, index_dir: Path):
        self.embeddings = embeddings
        self.index_dir = index_dir
        self.vectorstore: FAISS | None = None
        self.load()

    def build(self, documents: List[Document]) -> int:
        """从 chunk 构建 FAISS 索引并持久化。"""

        documents = [doc for doc in documents if isinstance(doc.page_content, str) and doc.page_content.strip()]
        if not documents:
            self.vectorstore = None
            return 0
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        self.vectorstore.save_local(str(self.index_dir))
        return len(documents)

    def load(self) -> bool:
        """从本地加载 FAISS 索引。"""

        index_file = self.index_dir / "index.faiss"
        pkl_file = self.index_dir / "index.pkl"
        if not index_file.exists() or not pkl_file.exists():
            self.vectorstore = None
            return False

        self.vectorstore = FAISS.load_local(
            str(self.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        return True

    def clear(self) -> None:
        """删除本地索引。"""

        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)
        self.vectorstore = None

    def search(self, query: str, top_k: int = 4) -> List[dict]:
        """向量召回 Top-K 文档片段。"""

        if self.vectorstore is None:
            return []

        docs_with_scores: List[Tuple[Document, float]] = self.vectorstore.similarity_search_with_score(
            query,
            k=top_k,
        )
        return [self._format_result(doc, score, source_type="team_doc") for doc, score in docs_with_scores]

    def hybrid_search(self, query: str, top_k: int = 4) -> List[dict]:
        """Hybrid Search 预留接口。

        当前 Demo 首版只实现向量检索；后续可在这里融合 BM25 分数和向量相似度。
        """

        return self.search(query, top_k=top_k)

    @staticmethod
    def _format_result(doc: Document, score: float, source_type: str) -> dict:
        # FAISS 返回的是距离，转换成 0-1 区间的相似度展示分，便于前端解释。
        similarity_score = 1.0 / (1.0 + float(score))
        return {
            "content": doc.page_content,
            "metadata": dict(doc.metadata),
            "score": similarity_score,
            "raw_distance": float(score),
            "source_type": source_type,
        }
