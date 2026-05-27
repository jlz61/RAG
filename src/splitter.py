"""文档切分模块：使用 LangChain TextSplitter 做语义分块。"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document

try:
    # 新版 LangChain 将 TextSplitter 拆到了独立包 langchain-text-splitters。
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # 兼容旧版 LangChain。
    from langchain.text_splitter import RecursiveCharacterTextSplitter


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """将原始文档切分为 chunk，并补充 chunk_id metadata。"""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for chunk_id, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata)
        metadata["chunk_id"] = chunk_id
        metadata.setdefault("file_name", "unknown")
        metadata.setdefault("source_path", "unknown")
        chunk.metadata = metadata

    return chunks
