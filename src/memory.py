"""Memory 模块：显式区分短期记忆和长期记忆。"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import List

warnings.filterwarnings(
    "ignore",
    message="`langchain-community` is being sunset*",
    category=DeprecationWarning,
)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ShortTermMemory:
    """短期记忆：保存最近 N 轮对话，提升多轮问答连贯性。"""

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.messages: list[tuple[str, str]] = []

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        self.messages.append((user_message, assistant_message))
        self.messages = self.messages[-self.window_size :]

    def clear(self) -> None:
        self.messages.clear()

    def format_history(self) -> str:
        if not self.messages:
            return "暂无历史对话。"
        lines = []
        for user_message, assistant_message in self.messages:
            lines.append(f"用户：{user_message}")
            lines.append(f"助手：{assistant_message}")
        return "\n".join(lines)


class LongTermMemory:
    """长期记忆：将用户显式标记的重要信息写入独立向量库。"""

    def __init__(self, embeddings: Embeddings, index_dir: Path):
        self.embeddings = embeddings
        self.index_dir = index_dir
        self.vectorstore: FAISS | None = None
        self.memory_count = 0
        self.load()

    def load(self) -> bool:
        index_file = self.index_dir / "index.faiss"
        pkl_file = self.index_dir / "index.pkl"
        if not index_file.exists() or not pkl_file.exists():
            self.vectorstore = None
            self.memory_count = 0
            return False

        self.vectorstore = FAISS.load_local(
            str(self.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.memory_count = len(self.vectorstore.index_to_docstore_id)
        return True

    def add_memory(self, text: str) -> int:
        """写入一条长期记忆。"""

        text = text.strip()
        if not text:
            return self.memory_count

        doc = Document(
            page_content=text,
            metadata={
                "file_name": "long_term_memory",
                "source_path": "memory://long_term",
                "chunk_id": self.memory_count,
                "memory_type": "long_term_memory",
            },
        )

        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents([doc], self.embeddings)
        else:
            self.vectorstore.add_documents([doc])

        self.memory_count += 1
        self.vectorstore.save_local(str(self.index_dir))
        return self.memory_count

    def search(self, query: str, top_k: int = 2) -> List[dict]:
        """检索长期记忆。"""

        if self.vectorstore is None:
            return []

        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=top_k)
        results = []
        for doc, score in docs_with_scores:
            # FAISS 返回距离；前端展示转换后的相似度分，原始距离保留给调试。
            similarity_score = 1.0 / (1.0 + float(score))
            results.append(
                {
                    "content": doc.page_content,
                    "metadata": dict(doc.metadata),
                    "score": similarity_score,
                    "raw_distance": float(score),
                    "source_type": "long_term_memory",
                }
            )
        return results
