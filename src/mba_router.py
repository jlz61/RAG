"""MBA-RAG Demo：复杂度感知的 contextual bandit 检索策略路由。"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.mba_policy_store import ARM_NAMES, MBAPolicyStore


@dataclass(frozen=True)
class RetrievalArm:
    """一个可选择的检索策略 arm。"""

    name: str
    label: str
    base_cost: float
    top_k: int
    use_memory: bool
    memory_top_k: int
    target_complexity: float

    @property
    def cost(self) -> float:
        """兼容初版公开字段名。"""

        return self.base_cost


@dataclass
class RouteDecision:
    """MBA-RAG 路由决策结果。"""

    arm: RetrievalArm
    complexity_score: float
    complexity_bucket: str
    mode: str
    epsilon: float
    reason: str
    historical_average_reward: float
    historical_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm.name,
            "arm_label": self.arm.label,
            "cost": self.arm.base_cost,
            "top_k": self.arm.top_k,
            "use_memory": self.arm.use_memory,
            "memory_top_k": self.arm.memory_top_k,
            "complexity_score": self.complexity_score,
            "complexity_bucket": self.complexity_bucket,
            "mode": self.mode,
            "epsilon": self.epsilon,
            "reason": self.reason,
            "historical_average_reward": self.historical_average_reward,
            "historical_count": self.historical_count,
        }


class MBARouter:
    """用 epsilon-greedy 模拟 MBA-RAG 的 contextual bandit 策略选择。"""

    def __init__(
        self,
        stats_path: Path,
        epsilon: float = 0.15,
        min_epsilon: float = 0.05,
        cost_lambda: float = 0.12,
        random_seed: int | None = None,
    ):
        self.store = MBAPolicyStore(stats_path)
        self.epsilon = max(0.0, min(1.0, epsilon))
        self.min_epsilon = max(0.0, min(self.epsilon, min_epsilon))
        self.cost_lambda = max(0.0, cost_lambda)
        self.random = random.Random(random_seed)
        self.arms = {
            "no_retrieval": RetrievalArm("no_retrieval", "No Retrieval", 0.0, 0, False, 0, 0.05),
            "light_retrieval": RetrievalArm("light_retrieval", "Light Retrieval", 1.0, 2, False, 0, 0.28),
            "standard_retrieval": RetrievalArm("standard_retrieval", "Standard Retrieval", 2.0, 4, True, 1, 0.55),
            "deep_retrieval": RetrievalArm("deep_retrieval", "Deep Retrieval", 3.0, 7, True, 2, 0.85),
        }

    def route(self, query: str, chat_history: str, default_top_k: int) -> RouteDecision:
        """根据问题复杂度和历史 reward 选择检索策略。"""

        complexity_score, reason = self.score_complexity(query, chat_history)
        bucket = self.complexity_bucket(complexity_score)
        policy = self.store.load()
        effective_epsilon = self._effective_epsilon(self.store.total_count(policy))

        if self.random.random() < effective_epsilon:
            arm = self.random.choice(list(self.arms.values()))
            mode = "exploration"
        else:
            arm = self._select_best_arm(complexity_score, bucket, policy)
            mode = "exploitation"

        arm = self._apply_runtime_top_k(arm, default_top_k)
        arm_stats = policy["global_stats"][arm.name]
        return RouteDecision(
            arm=arm,
            complexity_score=complexity_score,
            complexity_bucket=bucket,
            mode=mode,
            epsilon=effective_epsilon,
            reason=reason,
            historical_average_reward=float(arm_stats.get("average_reward", 0.0)),
            historical_count=int(arm_stats.get("count", 0)),
        )

    def score_complexity(self, query: str, chat_history: str) -> tuple[float, str]:
        """可解释的 query complexity 打分，用于 Demo 展示。"""

        normalized = query.strip().lower()
        score = 0.12
        reasons: list[str] = []

        if not normalized:
            return 0.0, "空问题，跳过检索。"
        if re.fullmatch(r"(你好|hi|hello|在吗|谢谢|thanks|thank you)[。！？!?.\s]*", normalized):
            return 0.03, "寒暄或非知识库问题，优先降低检索成本。"

        length = len(query)
        if length <= 12:
            score += 0.08
            reasons.append("问题较短")
        elif length <= 40:
            score += 0.22
            reasons.append("中等长度问题")
        else:
            score += 0.36
            reasons.append("长问题")

        keyword_groups = [
            (["对比", "区别", "差异", "compare", "versus", "vs"], 0.18, "比较类问题"),
            (["总结", "归纳", "概括", "梳理", "summary"], 0.16, "总结归纳类问题"),
            (["流程", "步骤", "如何", "怎么", "方案", "迁移", "设计"], 0.14, "流程/方案类问题"),
            (["为什么", "原因", "影响", "权衡", "优缺点"], 0.14, "原因/权衡类问题"),
            (["多跳", "多个", "同时", "结合", "分别", "综合"], 0.16, "多条件问题"),
        ]
        for keywords, weight, label in keyword_groups:
            if any(keyword in normalized for keyword in keywords):
                score += weight
                reasons.append(label)

        if any(marker in normalized for marker in ["这个", "上面", "刚才", "继续", "它"]):
            score += 0.08
            reasons.append("依赖上下文指代")
        if chat_history and chat_history != "暂无历史对话。":
            score += 0.04
            reasons.append("存在历史对话")

        score = max(0.0, min(1.0, score))
        return score, "；".join(reasons) if reasons else "简单事实型问题"

    def update_reward(
        self,
        decision: RouteDecision,
        retrieved_items: list[dict],
        answer: str,
        retrieval_metrics: dict[str, Any],
        query: str,
    ) -> dict[str, Any]:
        """根据真实检索开销和代理质量指标更新 bandit reward。"""

        retrieval_quality = self._retrieval_quality(retrieved_items)
        answer_quality = self._answer_quality(answer)
        context_coverage = float(retrieval_metrics.get("context_coverage", 1.0))
        actual_cost = self._actual_cost(retrieval_metrics)
        auto_reward = (
            retrieval_quality * 0.45
            + context_coverage * 0.25
            + answer_quality * 0.30
            - self.cost_lambda * actual_cost
        )
        auto_reward = round(max(-1.0, min(1.0, auto_reward)), 4)
        event_id = uuid4().hex
        event = {
            "event_id": event_id,
            "query": query,
            "arm": decision.arm.name,
            "complexity_bucket": decision.complexity_bucket,
            "auto_reward": auto_reward,
            "final_reward": auto_reward,
            "feedback": None,
            "retrieval_metrics": retrieval_metrics,
        }
        stats = self.store.record_event(event)
        current_stats = stats[decision.arm.name]
        return {
            "event_id": event_id,
            "reward": auto_reward,
            "auto_reward": auto_reward,
            "final_reward": auto_reward,
            "retrieval_quality": round(retrieval_quality, 4),
            "context_coverage": round(context_coverage, 4),
            "answer_quality": round(answer_quality, 4),
            "actual_cost": round(actual_cost, 4),
            "updated_average_reward": current_stats["average_reward"],
            "updated_count": current_stats["count"],
            "global_stats": stats,
        }

    def apply_feedback(self, event_id: str, liked: bool) -> dict[str, Any] | None:
        return self.store.apply_feedback(event_id, liked)

    def reset_stats(self) -> dict[str, Any]:
        return self.store.snapshot(self.store.reset())

    def global_stats(self) -> dict[str, Any]:
        return self.store.snapshot()

    @staticmethod
    def complexity_bucket(score: float) -> str:
        if score <= 0.30:
            return "simple"
        if score <= 0.65:
            return "normal"
        return "complex"

    def _select_best_arm(self, complexity_score: float, bucket: str, policy: dict[str, Any]) -> RetrievalArm:
        best_arm = None
        best_value = float("-inf")
        for arm_name in ARM_NAMES:
            arm = self.arms[arm_name]
            global_stats = policy["global_stats"][arm_name]
            bucket_stats = policy["bucket_stats"][bucket][arm_name]
            global_reward = float(global_stats.get("average_reward", 0.0)) if global_stats["count"] else 0.5
            bucket_reward = float(bucket_stats.get("average_reward", 0.0)) if bucket_stats["count"] else global_reward
            fit_bonus = 1.0 - abs(complexity_score - arm.target_complexity)
            value = 0.30 * bucket_reward + 0.15 * global_reward + fit_bonus - 0.04 * arm.base_cost
            if value > best_value:
                best_value = value
                best_arm = arm
        return best_arm or self.arms["standard_retrieval"]

    def _effective_epsilon(self, total_count: int) -> float:
        decayed = self.epsilon / (1.0 + total_count / 50.0)
        return round(max(self.min_epsilon, decayed), 4)

    def _apply_runtime_top_k(self, arm: RetrievalArm, default_top_k: int) -> RetrievalArm:
        if arm.name == "standard_retrieval":
            return RetrievalArm(**{**arm.__dict__, "top_k": max(1, default_top_k)})
        return arm

    @staticmethod
    def _retrieval_quality(retrieved_items: list[dict]) -> float:
        if not retrieved_items:
            return 0.25
        top_scores = [float(item.get("score", 0.0)) for item in retrieved_items[:3]]
        average_top_score = sum(top_scores) / len(top_scores)
        source_bonus = min(0.2, len({item.get("metadata", {}).get("file_name") for item in retrieved_items}) * 0.05)
        return max(0.0, min(1.0, average_top_score + source_bonus))

    @staticmethod
    def _answer_quality(answer: str) -> float:
        if not answer.strip():
            return 0.0
        if "知识库中没有足够依据" in answer:
            return 0.35
        length_score = min(0.4, len(answer) / 1200)
        citation_bonus = 0.25 if "引用来源" in answer else 0.0
        structure_bonus = 0.15 if any(marker in answer for marker in ["1.", "一、", "-", "###"]) else 0.05
        return max(0.0, min(1.0, 0.25 + length_score + citation_bonus + structure_bonus))

    @staticmethod
    def _actual_cost(metrics: dict[str, Any]) -> float:
        vector_searches = int(metrics.get("vector_searches", 0))
        memory_searches = int(metrics.get("memory_searches", 0))
        retrieved_chunks = int(metrics.get("retrieved_chunks", 0))
        raw_cost = vector_searches + memory_searches * 0.5 + min(retrieved_chunks, 10) / 10
        return min(1.0, raw_cost / 5.5)
