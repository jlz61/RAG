# 团队知识库 RAG Demo

这是一个面向团队研发知识管理的 AI Agent 助手 Demo。它支持上传团队文档、项目说明、代码规范、FAQ 等资料，并基于本地向量库完成知识库问答。项目重点展示 RAG 召回、Query Rewrite、短期记忆、长期记忆、Prompt Engineering 和团队知识库问答能力。

## 功能特性

- 文档上传：支持 `txt`、`md`、`pdf`。
- 知识库构建：文档清洗、语义分块、Embedding、FAISS 本地向量入库。
- RAG 问答：Query Rewrite、Top-K 向量召回、Context Packing、LLM 生成。
- 引用来源：回答和右侧召回面板都会展示来源文件、chunk_id、相似度分数。
- 短期记忆：保存最近 N 轮对话，支持多轮追问。
- 长期记忆：用户输入 `记住：xxx` 或 `remember: xxx` 后写入长期记忆向量库。
- Mock 降级：没有 API Key 时仍可运行完整 Demo 链路。

## 项目结构

```text
team_knowledge_rag_demo/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── data/
│   └── uploads/
├── vectorstore/
└── src/
    ├── document_loader.py
    ├── splitter.py
    ├── retriever.py
    ├── rag_chain.py
    ├── memory.py
    ├── prompts.py
    └── utils.py
```

## 运行方式

建议使用 conda：

```bash
conda create -n team-rag-demo python=3.10 -y
conda activate team-rag-demo
cd team_knowledge_rag_demo
pip install -r requirements.txt
python app.py
```

配置真实模型：

```bash
cp .env.example .env
```

然后填写：

```env
OPENAI_API_KEY=你的 API Key
OPENAI_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-v4

EMBEDDING_API_KEY=你的 Embedding API Key
EMBEDDING_BASE_URL=你的 Embedding 服务地址
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1024
EMBEDDING_BATCH_SIZE=10

TOP_K=4
SHORT_TERM_MEMORY_WINDOW=5
```

如果不配置 `OPENAI_API_KEY`，系统会自动使用 mock LLM。  
如果不配置 `EMBEDDING_API_KEY`，系统会自动使用 mock embedding，保证上传、建库、检索流程可以演示。

注意：DeepSeek 聊天模型接口通常不等于 Embedding 接口。你可以只配置 DeepSeek 的 `OPENAI_API_KEY` 用于回答，让知识库构建先走 mock embedding；如果需要更好的真实召回效果，再单独接入 OpenAI 兼容 Embedding 服务。

如果使用阿里云百炼 `text-embedding-v4`，建议配置：

```env
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024
EMBEDDING_BATCH_SIZE=10
```

`text-embedding-v4` 的 OpenAI 兼容接口要求输入是字符串或字符串列表，且一次最多 10 条。代码中已关闭 LangChain 的 tiktoken token-id 输入转换，并固定按 10 条以内批量请求。

## RAG 流程

离线阶段：

1. 用户通过 Gradio 上传团队文档。
2. `document_loader.py` 加载 `txt/md/pdf`，统一转成 LangChain `Document`。
3. `splitter.py` 使用 `RecursiveCharacterTextSplitter` 进行 chunk 切分。
4. 每个 chunk 写入 metadata：`file_name`、`chunk_id`、`source_path`。
5. `retriever.py` 使用 OpenAI 兼容 Embedding 将 chunk 向量化，并写入 FAISS；未配置 `EMBEDDING_API_KEY` 时使用 mock embedding 跑通 Demo。

在线阶段：

1. 用户输入问题。
2. `rag_chain.py` 先执行 Query Rewrite，把口语化问题改写成更适合检索的 query。
3. Retriever 从团队文档向量库召回 Top-K chunk。
4. 同时检索长期记忆向量库，补充团队沉淀信息。
5. 将召回内容进行 Context Packing，拼接到 Prompt。
6. 调用 OpenAI 兼容 LLM，例如 `deepseek-v4`，生成最终回答。
7. 回答末尾展示引用来源，右侧面板展示本轮召回片段和分数。

## Memory 设计

短期记忆 `short_term_memory`：

- 位于 `src/memory.py` 的 `ShortTermMemory`。
- 使用滑动窗口保存最近 N 轮对话。
- 主要解决多轮追问、上下文省略、问题指代不明确的问题。

长期记忆 `long_term_memory`：

- 位于 `src/memory.py` 的 `LongTermMemory`。
- 用户显式输入 `记住：我们的后端接口规范是 xxx` 时，写入长期记忆 FAISS 库。
- 后续提问时，系统会同时检索团队文档和长期记忆。
- 适合保存团队约定、项目背景、接口规范、业务口径等高价值知识。

## Hybrid Search 说明

首版 Demo 在 `KnowledgeRetriever.hybrid_search()` 中保留了接口，目前内部走向量检索。后续可以加入 BM25：

- BM25 负责关键词精确匹配，例如接口名、错误码、配置项。
- 向量检索负责语义召回，例如口语化问题、近义表达。
- 最后对 BM25 分数和向量分数做归一化融合排序。

## 如何向面试官介绍这个项目

这是一个团队知识库 RAG Demo，用来解决研发团队文档分散、规范难查、经验难沉淀的问题。

离线阶段，我实现了文档上传、清洗、切分、Embedding 和向量入库。每个 chunk 都带有文件名、chunk_id、来源路径等 metadata，方便回答时做引用溯源。

在线阶段，我把用户问题先做 Query Rewrite，再通过 Retriever 召回相关片段，随后做 Context Packing，把上下文注入 Prompt，最后调用 LLM 生成答案。这个流程可以体现完整的 RAG 工程链路。

Memory 方面，我区分了短期记忆和长期记忆。短期记忆保证多轮对话连贯，长期记忆用于沉淀团队显式确认的重要信息，例如接口规范、业务口径、项目约定。

这个项目也可以迁移到广告诊断 Data Agent 场景：团队文档知识库可以替换成广告业务 SOP、指标口径、投放诊断规则；当前的 RAG 召回和 Prompt 编排可以扩展成诊断 Agent；CodeReview Harness 的思想可以迁移成 Agent 评估 Harness，用固定案例评估召回质量、答案准确性和诊断稳定性。

## AI CodeReview 思路

后续可以为这个 Demo 增加 CodeReview Harness：

- 准备一组固定问题和标准答案，覆盖召回准确率、引用正确性、长期记忆命中、多轮追问。
- 每次修改 Prompt、chunk 参数或模型后自动跑评估。
- 记录答案是否引用正确 chunk，是否出现幻觉，是否遗漏关键约束。
- 用这套 Harness 评估 Agent 版本迭代质量。
