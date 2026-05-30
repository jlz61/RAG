from pathlib import Path

from langchain_core.documents import Document

from src.memory import LongTermMemory, ShortTermMemory
from src.rag_chain import TeamKnowledgeRAGChain
from src.retriever import KnowledgeRetriever
from src.utils import AppSettings, MockEmbeddings


def make_settings() -> AppSettings:
    return AppSettings(
        openai_api_key="",
        openai_base_url="",
        embedding_api_key="",
        embedding_base_url="",
        chat_model="mock",
        embedding_model="mock",
        embedding_dimensions=384,
        embedding_batch_size=10,
        top_k=4,
        short_term_memory_window=5,
        mba_epsilon=0.0,
        mba_min_epsilon=0.0,
        mba_cost_lambda=0.12,
        mba_deep_max_sub_queries=3,
        mba_deep_top_k_per_query=3,
        mba_deep_min_new_chunks=1,
        mba_context_max_chunks=10,
    )


def make_chain(tmp_path: Path) -> TeamKnowledgeRAGChain:
    embeddings = MockEmbeddings()
    retriever = KnowledgeRetriever(embeddings, tmp_path / "docs")
    retriever.build(
        [
            Document(
                page_content="LangChain provides chains, tools, agents and application orchestration.",
                metadata={"file_name": "langchain.md", "chunk_id": 1, "source_path": "langchain.md"},
            ),
            Document(
                page_content="LlamaIndex provides indexing, retrieval and data connectors for RAG.",
                metadata={"file_name": "llamaindex.md", "chunk_id": 2, "source_path": "llamaindex.md"},
            ),
            Document(
                page_content="Migration design should compare components, retrieval, agents and observability.",
                metadata={"file_name": "migration.md", "chunk_id": 3, "source_path": "migration.md"},
            ),
        ]
    )
    chain = TeamKnowledgeRAGChain(
        make_settings(),
        retriever,
        ShortTermMemory(),
        LongTermMemory(embeddings, tmp_path / "memory"),
    )
    chain.mba_router.store.path = tmp_path / "mba_stats.json"
    return chain


def test_deep_retrieval_uses_multiple_queries_and_deduplicates(tmp_path: Path):
    chain = make_chain(tmp_path)

    result = chain.answer(
        "compare LlamaIndex and LangChain architecture differences and provide summary migration design"
    )

    strategy = result["strategy_info"]
    assert strategy["arm"] == "deep_retrieval"
    assert strategy["multi_retrieval_enabled"] is True
    assert strategy["retrieval_rounds"] >= 2
    keys = [
        (
            item["metadata"]["file_name"],
            item["metadata"]["chunk_id"],
            item["metadata"]["source_path"],
        )
        for item in result["retrieved_items"]
    ]
    assert len(keys) == len(set(keys))
    assert all("retrieval_round" in item["metadata"] for item in result["retrieved_items"])


def test_standard_retrieval_uses_single_query(tmp_path: Path):
    chain = make_chain(tmp_path)

    result = chain.answer("LangChain core modules")

    strategy = result["strategy_info"]
    assert strategy["arm"] in {"light_retrieval", "standard_retrieval"}
    assert strategy["multi_retrieval_enabled"] is False
    assert strategy["retrieval_rounds"] == 1

