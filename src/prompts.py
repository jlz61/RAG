"""集中管理 RAG Demo 使用的 Prompt 模板。"""

from langchain_core.prompts import PromptTemplate


QUERY_REWRITE_PROMPT = PromptTemplate.from_template(
    """你是团队知识库检索助手。请把用户的口语化问题改写成适合向量检索的中文检索 query。

要求：
1. 保留关键实体、技术名词、项目名、约束条件。
2. 不要回答问题，只输出改写后的检索 query。
3. 如果原问题已经清晰，可以轻微规范表达。

最近对话：
{chat_history}

用户问题：
{question}

改写后的检索 query："""
)


RAG_QA_PROMPT = PromptTemplate.from_template(
    """你是一个面向研发团队的知识库 AI Agent 助手。请基于给定上下文回答用户问题。

回答原则：
1. 优先使用【团队文档】和【长期记忆】中的事实。
2. 如果上下文不足，请明确说明“知识库中没有足够依据”，再给出合理建议。
3. 回答要结构清晰，适合研发团队阅读。
4. 必须在回答末尾列出“引用来源”，格式为：文件名 / chunk_id。

短期对话记忆：
{chat_history}

召回上下文：
{context}

用户问题：
{question}

请给出回答："""
)


LONG_TERM_MEMORY_PROMPT = PromptTemplate.from_template(
    """请判断用户输入是否是在要求保存长期记忆。

规则：
1. 以“记住：”“记住:”“remember:”或“Remember:”开头，视为需要保存。
2. 只输出需要保存的核心内容，不要保留触发词。
3. 如果不需要保存，只输出空字符串。

用户输入：
{message}

需要保存的长期记忆："""
)


MULTI_QUERY_PROMPT = PromptTemplate.from_template(
    """你是复杂问题检索规划助手。请把用户问题拆成最多 {max_queries} 个适合向量检索的子查询。

要求：
1. 每行只输出一个子查询，不要编号，不要解释。
2. 子查询应覆盖不同信息侧面，避免重复。
3. 比较类问题应分别覆盖各对象及最终比较维度。
4. 总结或方案类问题应覆盖核心概念、关键步骤和实践建议。

用户问题：
{question}

Rewrite Query：
{rewritten_query}

子查询："""
)
