"""RAG 编排模块：Query Rewrite、Retriever、Context Packing、LLM 生成。"""

from __future__ import annotations

import re
from typing import List

from langchain_core.output_parsers import StrOutputParser

from src.mba_router import MBARouter
from src.memory import LongTermMemory, ShortTermMemory
from src.prompts import LONG_TERM_MEMORY_PROMPT, MULTI_QUERY_PROMPT, QUERY_REWRITE_PROMPT, RAG_QA_PROMPT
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
            min_epsilon=settings.mba_min_epsilon,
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

        retrieved_items, retrieval_metrics = self.retrieve_with_strategy(
            question=question,
            rewritten_query=rewritten_query,
            route_decision=route_decision,
        )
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

        reward_info = self.mba_router.update_reward(
            route_decision,
            retrieved_items,
            answer,
            retrieval_metrics=retrieval_metrics,
            query=question,
        )
        strategy_info = {
            **route_decision.to_dict(),
            **retrieval_metrics,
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

    def retrieve_with_strategy(self, question: str, rewritten_query: str, route_decision) -> tuple[list[dict], dict]:
        """根据 arm 执行单次或多次检索，并返回真实检索开销。"""

        if route_decision.arm.name == "no_retrieval":
            return [], self._retrieval_metrics(
                multi_retrieval_enabled=False,
                queries=[],
                round_details=[],
                memory_searches=0,
                retrieved_items=[],
            )

        if route_decision.arm.name != "deep_retrieval":
            items = self._search_team_docs(rewritten_query, route_decision.arm.top_k, retrieval_round=1)
            memory_searches = 0
            if route_decision.arm.use_memory:
                memory_items = self._search_memory(rewritten_query, route_decision.arm.memory_top_k)
                memory_searches = 1
                items.extend(memory_items)
            return items, self._retrieval_metrics(
                multi_retrieval_enabled=False,
                queries=[rewritten_query],
                round_details=[{"round": 1, "query": rewritten_query, "new_chunks": len(items)}],
                memory_searches=memory_searches,
                retrieved_items=items,
            )

        sub_queries = self.generate_sub_queries(question, rewritten_query)
        queries = self._unique_queries([rewritten_query, *sub_queries])
        round_results: list[list[dict]] = []
        round_details = []
        unique_keys: set[tuple] = set()

        for retrieval_round, query in enumerate(queries, start=1):
            items = self._search_team_docs(
                query,
                top_k=self.settings.mba_deep_top_k_per_query,
                retrieval_round=retrieval_round,
            )
            new_keys = {self._item_key(item) for item in items} - unique_keys
            unique_keys.update(new_keys)
            round_results.append(items)
            round_details.append(
                {
                    "round": retrieval_round,
                    "query": query,
                    "new_chunks": len(new_keys),
                }
            )
            if retrieval_round > 1 and len(new_keys) < self.settings.mba_deep_min_new_chunks:
                break
            if len(unique_keys) >= self.settings.mba_context_max_chunks:
                break

        items = self._merge_with_rrf(round_results)[: self.settings.mba_context_max_chunks]
        memory_searches = 0
        if route_decision.arm.use_memory:
            items.extend(self._search_memory(rewritten_query, route_decision.arm.memory_top_k))
            memory_searches = 1

        return items, self._retrieval_metrics(
            multi_retrieval_enabled=True,
            queries=[detail["query"] for detail in round_details],
            round_details=round_details,
            memory_searches=memory_searches,
            retrieved_items=items,
        )

    def generate_sub_queries(self, question: str, rewritten_query: str) -> list[str]:
        """将复杂问题拆成最多 N 个向量检索子查询。"""

        max_queries = self.settings.mba_deep_max_sub_queries
        if max_queries <= 0:
            return []

        if self.llm is not None:
            chain = MULTI_QUERY_PROMPT | self.llm | StrOutputParser()
            raw = chain.invoke(
                {
                    "max_queries": max_queries,
                    "question": question,
                    "rewritten_query": rewritten_query,
                }
            )
            queries = [
                re.sub(r"^\s*(?:[-*]|\d+[.、)])\s*", "", line).strip()
                for line in raw.splitlines()
            ]
            return self._unique_queries([query for query in queries if query])[:max_queries]

        normalized = question.lower()
        if any(keyword in normalized for keyword in ["对比", "区别", "差异", "compare", "vs"]):
            suffixes = ["核心架构和组件", "关键差异和适用场景", "迁移建议和选型权衡"]
        elif any(keyword in normalized for keyword in ["流程", "步骤", "如何", "方案", "迁移", "design"]):
            suffixes = ["核心概念", "实施步骤和边界条件", "实践建议和常见问题"]
        else:
            suffixes = ["核心概念", "关键组件", "实践建议"]
        return [f"{rewritten_query} {suffix}" for suffix in suffixes[:max_queries]]

    def _search_team_docs(self, query: str, top_k: int, retrieval_round: int) -> list[dict]:
        items = self.retriever.hybrid_search(query, top_k=top_k)
        for item in items:
            item["metadata"] = {
                **item.get("metadata", {}),
                "retrieval_round": retrieval_round,
                "retrieval_query": query,
                "retrieval_strategy": "vector_search",
            }
        return items

    def _search_memory(self, query: str, top_k: int) -> list[dict]:
        items = self.long_term_memory.search(query, top_k=top_k)
        for item in items:
            item["metadata"] = {
                **item.get("metadata", {}),
                "retrieval_round": "memory",
                "retrieval_query": query,
                "retrieval_strategy": "long_term_memory",
            }
        return items

    def _merge_with_rrf(self, round_results: list[list[dict]]) -> list[dict]:
        """用简化 Reciprocal Rank Fusion 融合多轮检索结果。"""

        merged: dict[tuple, dict] = {}
        for items in round_results:
            for rank, item in enumerate(items, start=1):
                key = self._item_key(item)
                rrf_score = 1.0 / (60 + rank)
                if key not in merged:
                    merged[key] = {
                        **item,
                        "fusion_score": rrf_score,
                        "retrieval_queries": [item["metadata"].get("retrieval_query", "")],
                        "retrieval_rounds": [item["metadata"].get("retrieval_round")],
                    }
                    continue
                merged[key]["fusion_score"] += rrf_score
                merged[key]["score"] = max(float(merged[key].get("score", 0.0)), float(item.get("score", 0.0)))
                merged[key]["retrieval_queries"].append(item["metadata"].get("retrieval_query", ""))
                merged[key]["retrieval_rounds"].append(item["metadata"].get("retrieval_round"))

        return sorted(
            merged.values(),
            key=lambda item: (float(item.get("fusion_score", 0.0)), float(item.get("score", 0.0))),
            reverse=True,
        )

    def _retrieval_metrics(
        self,
        multi_retrieval_enabled: bool,
        queries: list[str],
        round_details: list[dict],
        memory_searches: int,
        retrieved_items: list[dict],
    ) -> dict:
        vector_searches = len(round_details)
        successful_rounds = sum(1 for detail in round_details if detail["new_chunks"] > 0)
        coverage = successful_rounds / vector_searches if vector_searches else 1.0
        return {
            "multi_retrieval_enabled": multi_retrieval_enabled,
            "retrieval_queries": queries,
            "retrieval_rounds": vector_searches,
            "round_details": round_details,
            "vector_searches": vector_searches,
            "memory_searches": memory_searches,
            "retrieved_chunks": len(retrieved_items),
            "context_coverage": round(coverage, 4),
        }

    @staticmethod
    def _item_key(item: dict) -> tuple:
        metadata = item.get("metadata", {})
        return (
            metadata.get("file_name"),
            metadata.get("chunk_id"),
            metadata.get("source_path"),
        )

    @staticmethod
    def _unique_queries(queries: list[str]) -> list[str]:
        seen = set()
        unique = []
        for query in queries:
            normalized = query.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(normalized)
        return unique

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
