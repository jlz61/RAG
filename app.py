"""Gradio 入口：团队知识库 RAG Demo。"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from src.document_loader import load_documents
from src.memory import LongTermMemory, ShortTermMemory
from src.rag_chain import TeamKnowledgeRAGChain
from src.retriever import KnowledgeRetriever
from src.splitter import split_documents
from src.unit_test_agent import UnitTestAgent
from src.utils import (
    LONG_TERM_MEMORY_INDEX_DIR,
    TEAM_DOCS_INDEX_DIR,
    ensure_project_dirs,
    get_embeddings,
    load_settings,
    save_uploaded_files,
)


settings = load_settings()
ensure_project_dirs()
embeddings = get_embeddings(settings)
team_retriever = KnowledgeRetriever(embeddings=embeddings, index_dir=TEAM_DOCS_INDEX_DIR)
short_term_memory = ShortTermMemory(window_size=settings.short_term_memory_window)
long_term_memory = LongTermMemory(embeddings=embeddings, index_dir=LONG_TERM_MEMORY_INDEX_DIR)
rag_chain = TeamKnowledgeRAGChain(
    settings=settings,
    retriever=team_retriever,
    short_term_memory=short_term_memory,
    long_term_memory=long_term_memory,
)
unit_test_agent = UnitTestAgent(settings=settings)


def build_knowledge_base(files):
    """上传文件并构建团队文档向量库。"""

    try:
        saved_paths = save_uploaded_files(files)
        if not saved_paths:
            return "请先上传 txt、md 或 pdf 文件。"

        documents = load_documents(saved_paths)
        if not documents:
            return "没有从上传文件中解析到有效文本，请确认文件格式为 txt、md 或 pdf。"

        chunks = split_documents(documents)
        chunk_count = team_retriever.build(chunks)
        file_names = ", ".join(path.name for path in saved_paths)
        embedding_mode = "mock embedding" if settings.use_mock_embedding else settings.embedding_model
        return (
            f"知识库构建完成：{len(saved_paths)} 个文件，{chunk_count} 个 chunk。\n"
            f"Embedding：{embedding_mode}\n"
            f"文件：{file_names}"
        )
    except Exception as exc:
        return f"知识库构建失败：{type(exc).__name__}: {exc}"


def rebuild_knowledge_base(files):
    """清空旧索引后重新构建知识库。"""

    team_retriever.clear()
    return build_knowledge_base(files)


def clear_chat_memory():
    """清空短期对话记忆。"""

    short_term_memory.clear()
    return [], "短期对话记忆已清空。"


def chat(user_message, chat_history):
    """Gradio 聊天回调：执行 RAG 并更新右侧召回面板。"""

    chat_history = chat_history or []
    if not user_message or not user_message.strip():
        return chat_history, "", "请输入问题。"

    try:
        result = rag_chain.answer(user_message.strip())
        answer = result["answer"]
        retrieved_markdown = format_retrieved_items(
            result["rewritten_query"],
            result["retrieved_items"],
            result.get("strategy_info", {}),
        )
    except Exception as exc:
        answer = f"聊天处理失败：{type(exc).__name__}: {exc}"
        retrieved_markdown = "本轮聊天处理失败，未生成召回结果。"

    chat_history = chat_history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": answer},
    ]
    return chat_history, "", retrieved_markdown


def format_retrieved_items(
    rewritten_query: str,
    retrieved_items: list[dict],
    strategy_info: dict | None = None,
) -> str:
    """格式化右侧召回结果。"""

    lines = []
    if strategy_info:
        lines.append(format_mba_strategy_info(strategy_info))

    if not retrieved_items:
        if rewritten_query:
            lines.append(f"### Query Rewrite\n{rewritten_query}\n\n暂无召回片段。")
        else:
            lines.append("暂无召回片段。")
        return "\n\n".join(lines)

    if rewritten_query:
        lines.append(f"### Query Rewrite\n{rewritten_query}\n")

    for index, item in enumerate(retrieved_items, start=1):
        metadata = item.get("metadata", {})
        file_name = metadata.get("file_name", "unknown")
        chunk_id = metadata.get("chunk_id", "unknown")
        source_type = item.get("source_type", "team_doc")
        source_path = metadata.get("source_path", "unknown")
        score = item.get("score", 0.0)
        content = item.get("content", "")
        snippet = content[:700] + ("..." if len(content) > 700 else "")
        lines.append(
            f"### Top {index}: {file_name} / chunk_{chunk_id}\n"
            f"- 类型：{source_type}\n"
            f"- 分数：{score:.4f}\n"
            f"- 路径：`{source_path}`\n\n"
            f"```text\n{snippet}\n```\n"
        )
    return "\n".join(lines)


def format_mba_strategy_info(strategy_info: dict) -> str:
    """格式化 MBA-RAG 策略信息。"""

    use_memory = "是" if strategy_info.get("use_memory") else "否"
    return (
        "### MBA-RAG 策略信息\n"
        f"- 选择 arm：`{strategy_info.get('arm_label', strategy_info.get('arm', 'unknown'))}`\n"
        f"- 模式：`{strategy_info.get('mode', 'unknown')}`\n"
        f"- Query 复杂度：{float(strategy_info.get('complexity_score', 0.0)):.3f}\n"
        f"- 检索成本：{strategy_info.get('cost', 0)}，Top-K：{strategy_info.get('top_k', 0)}，检索长期记忆：{use_memory}\n"
        f"- 本轮 reward：{float(strategy_info.get('reward', 0.0)):.3f}\n"
        f"- 历史平均 reward：{float(strategy_info.get('updated_average_reward', strategy_info.get('historical_average_reward', 0.0))):.3f}\n"
        f"- 历史选择次数：{strategy_info.get('updated_count', strategy_info.get('historical_count', 0))}\n"
        f"- 选择原因：{strategy_info.get('reason', '未记录')}"
    )


def run_unit_test_agent(file_obj, target: str, business_context: str):
    """Gradio 回调：运行单文件单元测试生成 Agent。"""

    if file_obj is None:
        return "请先上传一个 Python .py 文件。", "", "", "", ""

    file_path = Path(getattr(file_obj, "name", str(file_obj)))
    try:
        result = unit_test_agent.run(
            file_path=file_path,
            target=target or "",
            business_context=business_context or "",
        )
        return (
            result.status,
            result.analysis_markdown,
            result.test_code,
            result.run_log,
            result.coverage_summary,
        )
    except Exception as exc:
        return (
            f"单元测试 Agent 运行失败：{type(exc).__name__}: {exc}",
            "",
            "",
            "",
            "",
        )


with gr.Blocks(title="团队知识库 RAG") as demo:
    gr.Markdown("# 团队知识库 RAG")

    with gr.Tabs():
        with gr.Tab("团队知识库 RAG"):
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    gr.Markdown("## 知识库")
                    file_upload = gr.File(
                        label="上传团队文档（txt / md / pdf）",
                        file_count="multiple",
                        file_types=[".txt", ".md", ".pdf"],
                    )
                    build_button = gr.Button("构建知识库", variant="primary")
                    rebuild_button = gr.Button("重建知识库")
                    clear_memory_button = gr.Button("清空对话记忆")
                    build_status = gr.Textbox(label="状态", lines=8)

                with gr.Column(scale=2, min_width=460):
                    gr.Markdown("## 问答")
                    chatbot = gr.Chatbot(label="聊天窗口", height=400)
                    with gr.Row():
                        user_input = gr.Textbox(
                            label="输入问题",
                            placeholder="例如：我们的代码规范里怎么要求接口返回？也可以输入：记住：团队接口统一返回 code/message/data",
                            scale=8,
                        )
                        send_button = gr.Button("发送", variant="primary", scale=1)

                with gr.Column(scale=1, min_width=320):
                    gr.Markdown("## 本轮召回")
                    retrieved_panel = gr.Markdown("暂无召回片段。")

            build_button.click(build_knowledge_base, inputs=[file_upload], outputs=[build_status])
            rebuild_button.click(rebuild_knowledge_base, inputs=[file_upload], outputs=[build_status])
            clear_memory_button.click(clear_chat_memory, outputs=[chatbot, build_status])
            send_button.click(chat, inputs=[user_input, chatbot], outputs=[chatbot, user_input, retrieved_panel])
            user_input.submit(chat, inputs=[user_input, chatbot], outputs=[chatbot, user_input, retrieved_panel])

        with gr.Tab("单元测试 Agent"):
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    gr.Markdown("## 输入")
                    code_file_upload = gr.File(
                        label="上传 Python 文件（.py）",
                        file_count="single",
                        file_types=[".py"],
                    )
                    test_target = gr.Textbox(
                        label="重点测试目标（可选）",
                        placeholder="例如：重点测试 calculate_discount 和异常输入",
                        lines=2,
                    )
                    business_context = gr.Textbox(
                        label="业务背景说明（可选）",
                        placeholder="例如：金额必须大于等于 0，会员折扣范围为 0-1",
                        lines=5,
                    )
                    run_test_agent_button = gr.Button("生成并运行测试", variant="primary")
                    unit_status = gr.Textbox(label="运行状态", lines=5)

                with gr.Column(scale=2, min_width=520):
                    gr.Markdown("## Agent 输出")
                    analysis_output = gr.Markdown("等待上传 Python 文件。")
                    coverage_output = gr.Textbox(label="覆盖率报告", lines=8)

                with gr.Column(scale=2, min_width=520):
                    generated_test_code = gr.Code(label="生成的 pytest 测试代码", language="python", lines=24)
                    pytest_log = gr.Textbox(label="pytest 运行日志", lines=16)

            run_test_agent_button.click(
                run_unit_test_agent,
                inputs=[code_file_upload, test_target, business_context],
                outputs=[unit_status, analysis_output, generated_test_code, pytest_log, coverage_output],
            )


if __name__ == "__main__":
    demo.launch()
