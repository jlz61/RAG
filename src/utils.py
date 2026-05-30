"""通用工具：环境变量、Mock 模型、文件保存和文本清洗。"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
TEAM_DOCS_INDEX_DIR = VECTORSTORE_DIR / "team_docs_faiss"
LONG_TERM_MEMORY_INDEX_DIR = VECTORSTORE_DIR / "long_term_memory_faiss"
MBA_POLICY_STATS_PATH = VECTORSTORE_DIR / "mba_policy_stats.json"


@dataclass(frozen=True)
class AppSettings:
    """应用配置，全部从环境变量读取，便于替换 OpenAI 兼容模型服务。"""

    openai_api_key: str
    openai_base_url: str
    embedding_api_key: str
    embedding_base_url: str
    chat_model: str
    embedding_model: str
    embedding_dimensions: int
    embedding_batch_size: int
    top_k: int
    short_term_memory_window: int
    mba_epsilon: float
    mba_min_epsilon: float
    mba_cost_lambda: float
    mba_deep_max_sub_queries: int
    mba_deep_top_k_per_query: int
    mba_deep_min_new_chunks: int
    mba_context_max_chunks: int

    @property
    def use_mock_llm(self) -> bool:
        return not bool(self.openai_api_key)

    @property
    def use_mock_embedding(self) -> bool:
        return not bool(self.embedding_api_key)


def load_settings() -> AppSettings:
    """加载 .env 配置；没有 API_KEY 时自动进入 mock 模式。"""

    load_dotenv(PROJECT_ROOT / ".env")
    openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1").strip()
    return AppSettings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=openai_base_url,
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", openai_base_url).strip(),
        chat_model=os.getenv("CHAT_MODEL", "deepseek-v4").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "10")),
        top_k=int(os.getenv("TOP_K", "4")),
        short_term_memory_window=int(os.getenv("SHORT_TERM_MEMORY_WINDOW", "5")),
        mba_epsilon=float(os.getenv("MBA_EPSILON", "0.15")),
        mba_min_epsilon=float(os.getenv("MBA_MIN_EPSILON", "0.05")),
        mba_cost_lambda=float(os.getenv("MBA_COST_LAMBDA", "0.12")),
        mba_deep_max_sub_queries=int(os.getenv("MBA_DEEP_MAX_SUB_QUERIES", "3")),
        mba_deep_top_k_per_query=int(os.getenv("MBA_DEEP_TOP_K_PER_QUERY", "3")),
        mba_deep_min_new_chunks=int(os.getenv("MBA_DEEP_MIN_NEW_CHUNKS", "1")),
        mba_context_max_chunks=int(os.getenv("MBA_CONTEXT_MAX_CHUNKS", "10")),
    )


def ensure_project_dirs() -> None:
    """确保上传目录和向量库目录存在。"""

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)


def get_embeddings(settings: AppSettings) -> Embeddings:
    """返回真实 Embedding 或确定性 Mock Embedding。"""

    if settings.use_mock_embedding:
        return MockEmbeddings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        dimensions=settings.embedding_dimensions,
        chunk_size=settings.embedding_batch_size,
        model_kwargs={"encoding_format": "float"},
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
        skip_empty=True,
    )


def get_chat_llm(settings: AppSettings) -> ChatOpenAI | None:
    """返回 OpenAI 兼容 Chat 模型；无 Key 时由 RAG 层使用 mock 回答。"""

    if settings.use_mock_llm:
        return None
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.2,
    )


class MockEmbeddings(Embeddings):
    """无 API_KEY 时使用的确定性 Embedding，保证 Demo 可离线跑通。

    它不是语义模型，只用于演示 FAISS 建库和检索链路。
    """

    dimension: int = 384

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        tokens = tokenize_for_mock_embedding(text)
        if not tokens:
            tokens = [text or "empty"]

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[slot] += sign

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def tokenize_for_mock_embedding(text: str) -> List[str]:
    """中英文混合的轻量分词，用于 mock embedding。"""

    lowered = text.lower()
    english_or_number = re.findall(r"[a-z0-9_./:-]+", lowered)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    return english_or_number + chinese_chars


def clean_text(text: str) -> str:
    """清洗文档文本，去掉多余空白，降低噪声。"""

    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def save_uploaded_files(files: Iterable[object] | None) -> List[Path]:
    """保存 Gradio 上传文件到 data/uploads，返回本地路径列表。"""

    ensure_project_dirs()
    saved_paths: List[Path] = []
    if not files:
        return saved_paths

    for file_obj in files:
        src_path = Path(getattr(file_obj, "name", str(file_obj)))
        if not src_path.exists():
            continue
        target_path = UPLOAD_DIR / src_path.name
        if src_path.resolve() != target_path.resolve():
            shutil.copy2(src_path, target_path)
        saved_paths.append(target_path)

    return saved_paths


def format_sources_for_answer(retrieved_items: list[dict]) -> str:
    """将召回来源压缩为回答末尾可读的引用信息。"""

    seen = set()
    sources = []
    for item in retrieved_items:
        metadata = item.get("metadata", {})
        file_name = metadata.get("file_name", "unknown")
        chunk_id = metadata.get("chunk_id", "unknown")
        key = (file_name, chunk_id)
        if key in seen:
            continue
        seen.add(key)
        sources.append(f"- {file_name} / chunk_{chunk_id}")
    return "\n".join(sources) if sources else "- 暂无引用来源"


def mock_llm_response(question: str, context: str, retrieved_items: list[dict]) -> str:
    """无 API_KEY 时的模拟回答，用于完整演示 RAG 链路。"""

    preview = context[:500] if context else "知识库中没有检索到可用上下文。"
    sources = format_sources_for_answer(retrieved_items)
    return (
        "【Mock 回答】当前未配置 OPENAI_API_KEY，因此没有调用真实大模型。\n\n"
        f"问题：{question}\n\n"
        "根据已召回的知识库片段，可以优先参考以下内容：\n"
        f"{preview}\n\n"
        "引用来源：\n"
        f"{sources}"
    )
