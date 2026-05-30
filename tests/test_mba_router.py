from pathlib import Path

from src.mba_policy_store import MBAPolicyStore
from src.mba_router import MBARouter


def test_complex_query_routes_to_deep_retrieval_when_exploiting(tmp_path: Path):
    router = MBARouter(stats_path=tmp_path / "stats.json", epsilon=0.0)

    decision = router.route(
        query="对比 LangChain 0.x 和 1.0 的架构变化，并总结迁移建议",
        chat_history="暂无历史对话。",
        default_top_k=4,
    )

    assert decision.arm.name == "deep_retrieval"
    assert decision.mode == "exploitation"
    assert decision.complexity_score > 0.7


def test_greeting_query_can_skip_retrieval(tmp_path: Path):
    router = MBARouter(stats_path=tmp_path / "stats.json", epsilon=0.0)

    decision = router.route(
        query="你好",
        chat_history="暂无历史对话。",
        default_top_k=4,
    )

    assert decision.arm.name == "no_retrieval"
    assert decision.arm.cost == 0


def test_reward_update_persists_policy_stats(tmp_path: Path):
    stats_path = tmp_path / "stats.json"
    router = MBARouter(stats_path=stats_path, epsilon=0.0)
    decision = router.route(
        query="LangGraph 的核心模块有哪些",
        chat_history="暂无历史对话。",
        default_top_k=4,
    )

    reward_info = router.update_reward(
        decision,
        retrieved_items=[
            {
                "score": 0.8,
                "metadata": {"file_name": "guide.md"},
            }
        ],
        answer="LangGraph 的核心模块包括 State、Node 和 Edge。\n\n引用来源：\n- guide.md / chunk_0",
        retrieval_metrics={
            "vector_searches": 1,
            "memory_searches": 0,
            "retrieved_chunks": 1,
            "context_coverage": 1.0,
        },
        query="LangGraph 的核心模块有哪些",
    )

    assert stats_path.exists()
    assert reward_info["updated_count"] == 1
    assert "reward" in reward_info

    reloaded = MBARouter(stats_path=stats_path, epsilon=0.0)
    assert reloaded.global_stats()[decision.arm.name]["count"] == 1


def test_legacy_stats_are_migrated(tmp_path: Path):
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(
        '{"deep_retrieval": {"count": 2, "average_reward": 0.4, "last_reward": 0.5}}',
        encoding="utf-8",
    )

    policy = MBAPolicyStore(stats_path).load()

    assert policy["version"] == 2
    assert policy["global_stats"]["deep_retrieval"]["count"] == 2
    assert policy["global_stats"]["deep_retrieval"]["average_reward"] == 0.4


def test_feedback_adjusts_reward_without_incrementing_count(tmp_path: Path):
    stats_path = tmp_path / "stats.json"
    router = MBARouter(stats_path=stats_path, epsilon=0.0)
    decision = router.route("LangGraph 核心模块", "暂无历史对话。", 4)
    reward_info = router.update_reward(
        decision,
        retrieved_items=[],
        answer="回答内容\n\n引用来源：\n- guide.md / chunk_0",
        retrieval_metrics={
            "vector_searches": 1,
            "memory_searches": 0,
            "retrieved_chunks": 0,
            "context_coverage": 0.0,
        },
        query="LangGraph 核心模块",
    )
    before = router.global_stats()[decision.arm.name]

    result = router.apply_feedback(reward_info["event_id"], liked=True)
    after = router.global_stats()[decision.arm.name]

    assert result is not None
    assert after["count"] == before["count"]
    assert result["final_reward"] > reward_info["auto_reward"]
