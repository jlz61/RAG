"""RAG 编排模块：Query Rewrite、Retriever、Context Packing、LLM 生成。"""

from __future__ import annotations

from typing import List

from langchain_core.output_parsers import StrOutputParser

from src.mba_router import MBARouter
from src.memory import LongTermMemory, ShortTermMemory
from src.prompts import LONG_TERM_MEMORY_PROMPT, QUERY_REWRITE_PROMPT, RAG_QA_PROMPT
from src.retriever import KnowledgeRetriever
from src.utils import AppSettings, MBA_POLICY_STATS_PATH, format_sources_for_answer, get_chat_llm, mock_llm_response


class TeamKnowledgeRAGChain:
    """团队知识库 RAG 主流程。"""

    def __init__(
        self,
        settings: AppSettings,
        retriever: KnowledgeRetriever,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
    ):
        self.settings = settings
        self.retriever = retriever
        self.short_term_memory = short_term_memory
        self.long_term_memory = long_term_memory
        self.llm = get_chat_llm(settings)
        self.mba_router = MBARouter(
            stats_path=MBA_POLICY_STATS_PATH,
            epsilon=settings.mba_epsilon,
            cost_lambda=settings.mba_cost_lambda,
        )

    def answer(self, question: str) -> dict:
        """执行完整在线 RAG：长期记忆写入/问题改写/召回/生成回答。"""

        memory_text = self.extract_memory_text(question)
        if memory_text:
            count = self.long_term_memory.add_memory(memory_text)
            answer = f"已写入长期记忆：{memory_text}\n当前长期记忆数量：{count}"
            self.short_term_memory.add_turn(question, answer)
            return {
                "answer": answer,
                "rewritten_query": "",
                "retrieved_items": [],
                "strategy_info": {},
            }

        rewritten_query = self.rewrite_query(question)
        chat_history = self.short_term_memory.format_history()
        route_decision = self.mba_router.route(
            query=rewritten_query,
            chat_history=chat_history,
            default_top_k=self.settings.top_k,
        )

        team_doc_items = []
        memory_items = []
        if route_decision.arm.name != "no_retrieval":
            team_doc_items = self.retriever.hybrid_search(rewritten_query, top_k=route_decision.arm.top_k)
            if route_decision.arm.use_memory:
                memory_items = self.long_term_memory.search(
                    rewritten_query,
                    top_k=route_decision.arm.memory_top_k,
                )

        retrieved_items = team_doc_items + memory_items
        context = self.pack_context(retrieved_items)

        if self.llm is None:
            answer = mock_llm_response(question=question, context=context, retrieved_items=retrieved_items)
        else:
            chain = RAG_QA_PROMPT | self.llm | StrOutputParser()
            answer = chain.invoke(
                {
                    "chat_history": chat_history,
                    "context": context,
                    "question": question,
                }
            )
            if "引用来源" not in answer:
                answer = f"{answer.rstrip()}\n\n引用来源：\n{format_sources_for_answer(retrieved_items)}"

        reward_info = self.mba_router.update_reward(route_decision, retrieved_items, answer)
        strategy_info = {
            **route_decision.to_dict(),
            **reward_info,
        }

        self.short_term_memory.add_turn(question, answer)
        return {
            "answer": answer,
            "rewritten_query": rewritten_query,
            "retrieved_items": retrieved_items,
            "strategy_info": strategy_info,
        }

    def rewrite_query(self, question: str) -> str:
        """将用户问题改写成更适合检索的 query。"""

        if self.llm is None:
            return question.strip()

        chain = QUERY_REWRITE_PROMPT | self.llm | StrOutputParser()
        rewritten = chain.invoke(
            {
                "chat_history": self.short_term_memory.format_history(),
                "question": question,
            }
        )
        return rewritten.strip() or question.strip()

    def extract_memory_text(self, message: str) -> str:
        """识别用户是否显式要求保存长期记忆。"""

        stripped = message.strip()
        prefixes = ["记住：", "记住:", "remember:", "Remember:"]
        for prefix in prefixes:
            if stripped.startswith(prefix):
                return stripped[len(prefix) :].strip()

        if self.llm is None:
            return ""

        chain = LONG_TERM_MEMORY_PROMPT | self.llm | StrOutputParser()
        return chain.invoke({"message": message}).strip()

    @staticmethod
    def pack_context(retrieved_items: List[dict]) -> str:
        """将召回片段打包进 Prompt。"""

        if not retrieved_items:
            return "暂无召回上下文。"

        blocks = []
        for index, item in enumerate(retrieved_items, start=1):
            metadata = item.get("metadata", {})
            file_name = metadata.get("file_name", "unknown")
            chunk_id = metadata.get("chunk_id", "unknown")
            source_type = item.get("source_type", "team_doc")
            score = item.get("score", 0.0)
            blocks.append(
                f"【片段 {index} | {source_type} | {file_name} | chunk_{chunk_id} | score={score:.4f}】\n"
                f"{item.get('content', '')}"
            )
        return "\n\n".join(blocks)
