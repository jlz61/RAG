"""文档加载模块：支持 txt、md、pdf，并统一输出 LangChain Document。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.utils import clean_text


SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}

# pypdf 在修复部分 PDF 结构时会输出大量非致命日志，避免干扰 Demo 运行体验。
logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("pypdf._reader").setLevel(logging.ERROR)


def load_documents(file_paths: Iterable[Path]) -> List[Document]:
    """加载上传文件，并为每个 Document 写入基础 metadata。"""

    documents: List[Document] = []
    for file_path in file_paths:
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            continue

        if suffix == ".pdf":
            documents.extend(_load_pdf(file_path))
        else:
            documents.append(_load_text_file(file_path))

    return [doc for doc in documents if doc.page_content.strip()]


def _load_text_file(file_path: Path) -> Document:
    """加载 txt/md 文档。"""

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return Document(
        page_content=clean_text(text),
        metadata={
            "file_name": file_path.name,
            "source_path": str(file_path),
            "file_type": file_path.suffix.lower().lstrip("."),
        },
    )


def _load_pdf(file_path: Path) -> List[Document]:
    """加载 PDF，并保留页码信息，便于后续定位来源。"""

    loader = PyPDFLoader(str(file_path))
    pages = loader.load()
    docs: List[Document] = []
    for page in pages:
        metadata = dict(page.metadata)
        metadata.update(
            {
                "file_name": file_path.name,
                "source_path": str(file_path),
                "file_type": "pdf",
            }
        )
        docs.append(Document(page_content=clean_text(page.page_content), metadata=metadata))
    return docs
