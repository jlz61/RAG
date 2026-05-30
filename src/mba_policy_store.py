"""MBA-RAG 策略统计持久化：版本迁移、原子写入和用户反馈修正。"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any


POLICY_VERSION = 2
ARM_NAMES = (
    "no_retrieval",
    "light_retrieval",
    "standard_retrieval",
    "deep_retrieval",
)
BUCKET_NAMES = ("simple", "normal", "complex")
MAX_RECENT_EVENTS = 100


class MBAPolicyStore:
    """管理 MBA-RAG 的本地策略统计。"""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict[str, Any]:
        """读取统计文件；自动迁移旧版 arm-only JSON。"""

        if not self.path.exists():
            return self._empty_policy()

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return self._empty_policy()

        if raw.get("version") == POLICY_VERSION:
            return self._normalize_policy(raw)
        return self._migrate_legacy_policy(raw)

    def save(self, policy: dict[str, Any]) -> None:
        """使用临时文件和原子替换，避免中断时损坏统计 JSON。"""

        normalized = self._normalize_policy(policy)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temp_path.write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp_path, self.path)

    def reset(self) -> dict[str, Any]:
        """显式重置全部 MBA-RAG 统计。"""

        policy = self._empty_policy()
        self.save(policy)
        return policy

    def record_event(
        self,
        event: dict[str, Any],
    ) -> dict[str, Any]:
        """记录一次自动 reward，并更新全局和复杂度分桶统计。"""

        policy = self.load()
        arm_name = event["arm"]
        bucket = event["complexity_bucket"]
        reward = float(event["final_reward"])

        self._add_reward(policy["global_stats"][arm_name], reward)
        self._add_reward(policy["bucket_stats"][bucket][arm_name], reward)
        policy["recent_events"].append(event)
        policy["recent_events"] = policy["recent_events"][-MAX_RECENT_EVENTS:]
        self.save(policy)
        return self.snapshot(policy)

    def apply_feedback(self, event_id: str, liked: bool) -> dict[str, Any] | None:
        """用点赞/点踩修正已有事件 reward，不重复增加选择次数。"""

        policy = self.load()
        for event in reversed(policy["recent_events"]):
            if event.get("event_id") != event_id:
                continue

            old_reward = float(event["final_reward"])
            feedback_reward = 1.0 if liked else 0.0
            new_reward = float(event["auto_reward"]) * 0.7 + feedback_reward * 0.3
            new_reward = round(max(-1.0, min(1.0, new_reward)), 4)
            delta = new_reward - old_reward

            arm_name = event["arm"]
            bucket = event["complexity_bucket"]
            self._adjust_reward(policy["global_stats"][arm_name], delta)
            self._adjust_reward(policy["bucket_stats"][bucket][arm_name], delta)
            event["feedback"] = "like" if liked else "dislike"
            event["feedback_reward"] = feedback_reward
            event["final_reward"] = new_reward
            self.save(policy)
            return {
                "event_id": event_id,
                "feedback": event["feedback"],
                "final_reward": new_reward,
                "stats": self.snapshot(policy),
            }
        return None

    def snapshot(self, policy: dict[str, Any] | None = None) -> dict[str, Any]:
        """返回适合前端展示的全局统计快照。"""

        data = policy or self.load()
        return {
            arm_name: {
                "count": int(data["global_stats"][arm_name]["count"]),
                "average_reward": float(data["global_stats"][arm_name]["average_reward"]),
                "last_reward": float(data["global_stats"][arm_name]["last_reward"]),
            }
            for arm_name in ARM_NAMES
        }

    def total_count(self, policy: dict[str, Any] | None = None) -> int:
        data = policy or self.load()
        return sum(int(stats["count"]) for stats in data["global_stats"].values())

    def _migrate_legacy_policy(self, raw: dict[str, Any]) -> dict[str, Any]:
        policy = self._empty_policy()
        for arm_name in ARM_NAMES:
            legacy = raw.get(arm_name, {})
            count = int(legacy.get("count", 0))
            average_reward = float(legacy.get("average_reward", 0.0))
            policy["global_stats"][arm_name] = {
                **self._empty_stats(),
                **legacy,
                "count": count,
                "sum_reward": round(average_reward * count, 6),
                "average_reward": round(average_reward, 4),
            }
        self.save(policy)
        return policy

    def _normalize_policy(self, policy: dict[str, Any]) -> dict[str, Any]:
        normalized = self._empty_policy()
        normalized["version"] = POLICY_VERSION

        for arm_name in ARM_NAMES:
            normalized["global_stats"][arm_name] = self._normalize_stats(
                policy.get("global_stats", {}).get(arm_name, {})
            )
        for bucket in BUCKET_NAMES:
            for arm_name in ARM_NAMES:
                normalized["bucket_stats"][bucket][arm_name] = self._normalize_stats(
                    policy.get("bucket_stats", {}).get(bucket, {}).get(arm_name, {})
                )
        normalized["recent_events"] = deepcopy(policy.get("recent_events", []))[-MAX_RECENT_EVENTS:]
        return normalized

    @staticmethod
    def _add_reward(stats: dict[str, Any], reward: float) -> None:
        stats["count"] = int(stats["count"]) + 1
        stats["sum_reward"] = round(float(stats["sum_reward"]) + reward, 6)
        stats["average_reward"] = round(stats["sum_reward"] / stats["count"], 4)
        stats["last_reward"] = round(reward, 4)

    @staticmethod
    def _adjust_reward(stats: dict[str, Any], delta: float) -> None:
        if int(stats["count"]) <= 0:
            return
        stats["sum_reward"] = round(float(stats["sum_reward"]) + delta, 6)
        stats["average_reward"] = round(stats["sum_reward"] / stats["count"], 4)
        stats["last_reward"] = round(float(stats["last_reward"]) + delta, 4)

    @classmethod
    def _empty_policy(cls) -> dict[str, Any]:
        return {
            "version": POLICY_VERSION,
            "global_stats": {arm_name: cls._empty_stats() for arm_name in ARM_NAMES},
            "bucket_stats": {
                bucket: {arm_name: cls._empty_stats() for arm_name in ARM_NAMES}
                for bucket in BUCKET_NAMES
            },
            "recent_events": [],
        }

    @staticmethod
    def _empty_stats() -> dict[str, Any]:
        return {
            "count": 0,
            "sum_reward": 0.0,
            "average_reward": 0.0,
            "last_reward": 0.0,
        }

    @staticmethod
    def _normalize_stats(stats: dict[str, Any]) -> dict[str, Any]:
        count = int(stats.get("count", 0))
        average_reward = float(stats.get("average_reward", 0.0))
        sum_reward = float(stats.get("sum_reward", average_reward * count))
        return {
            **stats,
            "count": count,
            "sum_reward": round(sum_reward, 6),
            "average_reward": round(sum_reward / count, 4) if count else 0.0,
            "last_reward": round(float(stats.get("last_reward", 0.0)), 4),
        }

