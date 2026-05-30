"""MBA-RAG Demo 近似实现：基于 query 复杂度的 bandit 检索策略路由。"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RetrievalArm:
    """一个可选择的检索策略 arm。"""

    name: str
    label: str
    cost: int
    top_k: int
    use_memory: bool
    memory_top_k: int
    target_complexity: float


@dataclass
class RouteDecision:
    """MBA-RAG 路由决策结果。"""

    arm: RetrievalArm
    complexity_score: float
    mode: str
    reason: str
    historical_average_reward: float
    historical_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm.name,
            "arm_label": self.arm.label,
            "cost": self.arm.cost,
            "top_k": self.arm.top_k,
            "use_memory": self.arm.use_memory,
            "memory_top_k": self.arm.memory_top_k,
            "complexity_score": self.complexity_score,
            "mode": self.mode,
            "reason": self.reason,
            "historical_average_reward": self.historical_average_reward,
            "historical_count": self.historical_count,
        }


class MBARouter:
    """用 epsilon-greedy 模拟 MBA-RAG 的 multi-armed bandit 策略选择。"""

    def __init__(
        self,
        stats_path: Path,
        epsilon: float = 0.15,
        cost_lambda: float = 0.12,
        random_seed: int = 42,
    ):
        self.stats_path = stats_path
        self.epsilon = max(0.0, min(1.0, epsilon))
        self.cost_lambda = max(0.0, cost_lambda)
        self.random = random.Random(random_seed)
        self.arms = {
            "no_retrieval": RetrievalArm(
                name="no_retrieval",
                label="No Retrieval",
                cost=0,
                top_k=0,
                use_memory=False,
                memory_top_k=0,
                target_complexity=0.05,
            ),
            "light_retrieval": RetrievalArm(
                name="light_retrieval",
                label="Light Retrieval",
                cost=1,
                top_k=2,
                use_memory=False,
                memory_top_k=0,
                target_complexity=0.28,
            ),
            "standard_retrieval": RetrievalArm(
                name="standard_retrieval",
                label="Standard Retrieval",
                cost=2,
                top_k=4,
                use_memory=True,
                memory_top_k=1,
                target_complexity=0.55,
            ),
            "deep_retrieval": RetrievalArm(
                name="deep_retrieval",
                label="Deep Retrieval",
                cost=3,
                top_k=7,
                use_memory=True,
                memory_top_k=2,
                target_complexity=0.85,
            ),
        }

    def route(self, query: str, chat_history: str, default_top_k: int) -> RouteDecision:
        """根据问题复杂度和历史 reward 选择检索策略。"""

        complexity_score, reason = self.score_complexity(query, chat_history)
        stats = self._load_stats()

        if self.random.random() < self.epsilon:
            arm = self.random.choice(list(self.arms.values()))
            mode = "exploration"
        else:
            arm = self._select_best_arm(complexity_score, stats)
            mode = "exploitation"

        arm = self._apply_runtime_top_k(arm, default_top_k)
        arm_stats = stats.get(arm.name, {})
        return RouteDecision(
            arm=arm,
            complexity_score=complexity_score,
            mode=mode,
            reason=reason,
            historical_average_reward=float(arm_stats.get("average_reward", 0.5)),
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
    ) -> dict[str, Any]:
        """用代理指标更新 bandit reward。"""

        retrieval_quality = self._retrieval_quality(retrieved_items)
        answer_quality = self._answer_quality(answer)
        reward = retrieval_quality * 0.55 + answer_quality * 0.45 - self.cost_lambda * decision.arm.cost
        reward = max(-1.0, min(1.0, reward))

        stats = self._load_stats()
        arm_stats = stats.get(decision.arm.name, {"count": 0, "average_reward": 0.0})
        count = int(arm_stats.get("count", 0)) + 1
        old_avg = float(arm_stats.get("average_reward", 0.0))
        new_avg = old_avg + (reward - old_avg) / count
        stats[decision.arm.name] = {
            "count": count,
            "average_reward": round(new_avg, 4),
            "last_reward": round(reward, 4),
            "last_complexity_score": round(decision.complexity_score, 4),
            "last_mode": decision.mode,
        }
        self._save_stats(stats)
        return {
            "reward": round(reward, 4),
            "retrieval_quality": round(retrieval_quality, 4),
            "answer_quality": round(answer_quality, 4),
            "updated_average_reward": round(new_avg, 4),
            "updated_count": count,
        }

    def _select_best_arm(self, complexity_score: float, stats: dict[str, Any]) -> RetrievalArm:
        best_arm = None
        best_value = float("-inf")
        for arm in self.arms.values():
            arm_stats = stats.get(arm.name, {})
            avg_reward = float(arm_stats.get("average_reward", 0.5))
            fit_bonus = 1.0 - abs(complexity_score - arm.target_complexity)
            # Demo 版优先保证“问题复杂度 -> 检索策略”的可解释映射；
            # 历史 reward 作为辅助信号，避免早期少量统计压过复杂度判断。
            value = 0.45 * avg_reward + fit_bonus - 0.04 * arm.cost
            if value > best_value:
                best_value = value
                best_arm = arm
        return best_arm or self.arms["standard_retrieval"]

    def _apply_runtime_top_k(self, arm: RetrievalArm, default_top_k: int) -> RetrievalArm:
        if arm.name == "standard_retrieval":
            return RetrievalArm(**{**arm.__dict__, "top_k": max(1, default_top_k)})
        if arm.name == "deep_retrieval":
            return RetrievalArm(**{**arm.__dict__, "top_k": max(default_top_k + 3, 6)})
        return arm

    def _load_stats(self) -> dict[str, Any]:
        if not self.stats_path.exists():
            return {}
        try:
            return json.loads(self.stats_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_stats(self, stats: dict[str, Any]) -> None:
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        self.stats_path.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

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
