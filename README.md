# 团队知识库 RAG Demo

这是一个面向团队研发知识管理和研发效率提升的 AI Agent Demo。它包含两个 Gradio Tab：团队知识库 RAG 和单元测试生成 Agent。项目重点展示 RAG 召回、Query Rewrite、MBA-RAG 自适应检索策略、短期记忆、长期记忆、Prompt Engineering、自动化测试生成和执行反馈修复能力。

## 功能特性

- 文档上传：支持 `txt`、`md`、`pdf`。
- 知识库构建：文档清洗、语义分块、Embedding、FAISS 本地向量入库。
- RAG 问答：Query Rewrite、Top-K 向量召回、Context Packing、LLM 生成。
- MBA-RAG 策略：根据问题复杂度选择 no/light/standard/deep retrieval，并用 bandit reward 更新策略统计。
- 引用来源：回答和右侧召回面板都会展示来源文件、chunk_id、相似度分数。
- 短期记忆：保存最近 N 轮对话，支持多轮追问。
- 长期记忆：用户输入 `记住：xxx` 或 `remember: xxx` 后写入长期记忆向量库。
- 单元测试 Agent：上传单个 Python 文件，自动分析代码、生成 pytest、运行测试并按失败日志修复。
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
    ├── mba_router.py
    ├── memory.py
    ├── prompts.py
    ├── code_analyzer.py
    ├── unit_test_agent.py
    ├── test_runner.py
    ├── test_prompts.py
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
MBA_EPSILON=0.15
MBA_MIN_EPSILON=0.05
MBA_COST_LAMBDA=0.12
MBA_DEEP_MAX_SUB_QUERIES=3
MBA_DEEP_TOP_K_PER_QUERY=3
MBA_DEEP_MIN_NEW_CHUNKS=1
MBA_CONTEXT_MAX_CHUNKS=10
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

## MBA-RAG 策略优化

本项目参考 MBA-RAG 论文《MBA-RAG: a Bandit Approach for Adaptive Retrieval-Augmented Generation through Question Complexity》的思想做了 Demo 近似实现。论文将不同检索/生成策略视为 multi-armed bandit 的不同 arm，通过 epsilon-greedy 平衡探索与利用，并用“答案质量 - 检索成本惩罚”的 reward 来优化策略选择。

当前 Demo 不复刻 DistilBERT 训练路由器，而是使用可解释的启发式复杂度评分：

- `no_retrieval`：不检索，适合寒暄或非知识库问题，成本为 0。
- `light_retrieval`：Top-2 检索，适合简单事实问题。
- `standard_retrieval`：默认 Top-K 检索，适合一般知识库问答。
- `deep_retrieval`：更高 Top-K + 长期记忆检索，适合总结、对比、迁移建议、多步骤问题。

策略统计保存在 `vectorstore/mba_policy_stats.json`。文件使用版本化结构和原子写入，记录全局 arm 统计、`simple / normal / complex` 复杂度分桶统计以及最近回答事件。旧版统计 JSON 会在启动时自动迁移，不会丢失历史。

右侧“本轮召回”区域会展示 MBA-RAG 策略信息，包括复杂度、选择 arm、探索/利用模式、真实检索成本、reward、子查询和每轮新增 chunk。页面同时展示四个 arm 的全局累计统计，并提供显式“重置 MBA-RAG 统计”按钮。

对于 `deep_retrieval`，系统会执行更高预算的多次检索：

1. 使用原始 Rewrite Query 进行首轮召回。
2. 由 LLM 将复杂问题拆成最多 3 个子查询；无 API Key 时使用启发式 fallback。
3. 对子查询分别检索，使用 Reciprocal Rank Fusion 合并排名并按 chunk metadata 去重。
4. 如果新一轮没有新增有效 chunk，或达到上下文预算，则提前停止。
5. 将融合后的上下文交给 LLM 回答。

Reward 使用可解释代理指标：

```text
auto_reward =
  retrieval_quality * 0.45
  + context_coverage * 0.25
  + answer_quality * 0.30
  - MBA_COST_LAMBDA * normalized_actual_cost
```

真实检索成本由向量检索轮数、长期记忆检索次数和召回 chunk 数计算，不再按 Deep arm 固定扣分。聊天窗口支持点赞/点踩反馈：点赞或点踩会修正对应回答的 final reward，但不会重复增加 arm 选择次数。

可调参数：

```env
MBA_EPSILON=0.15
MBA_COST_LAMBDA=0.12
```

`MBA_EPSILON` 控制探索概率，`MBA_COST_LAMBDA` 控制检索成本惩罚强度。

`MBA_MIN_EPSILON` 控制探索概率衰减下限。其余 `MBA_DEEP_*` 和 `MBA_CONTEXT_MAX_CHUNKS` 参数控制深度检索的子查询数量、单轮召回数量、提前停止阈值和上下文预算。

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

## 单元测试 Agent 流程

单元测试 Agent 位于 Gradio 的 `单元测试 Agent` Tab，首版只支持上传可信的单个 Python `.py` 文件。

执行流程：

1. 上传 Python 文件，并可选填写重点测试目标和业务背景。
2. `code_analyzer.py` 使用 `ast` 静态分析函数、类、参数、docstring、异常路径和分支数量。
3. `unit_test_agent.py` 将静态分析摘要、源码、测试目标拼接进 Prompt，调用 LLM 生成 pytest 测试。
4. `test_runner.py` 把源码复制为临时目录中的 `target_module.py`，写入生成的 `test_target_module.py`。
5. 使用 `python -m pytest --cov=target_module --cov-report=term-missing` 运行测试。
6. 如果测试失败，Agent 将失败日志和当前测试代码交给 LLM，最多自动修复 2 轮。
7. 页面输出静态分析摘要、生成的测试代码、pytest 日志、覆盖率报告和最终状态。

无 API Key 时，系统会生成基础 mock pytest 模板，覆盖模块导入、函数可调用性和部分异常路径，保证 Demo 可运行。

安全边界：

- 首版只面向可信代码文件，不执行未知来源代码。
- 测试只在临时目录运行，不修改上传的源码。
- 不自动安装缺失依赖；如果被测代码依赖第三方包，运行日志会展示缺失依赖。
- 当前没有系统级沙箱或网络隔离，不建议上传不可信代码。

## Hybrid Search 说明

首版 Demo 在 `KnowledgeRetriever.hybrid_search()` 中保留了接口，目前内部走向量检索。后续可以加入 BM25：

- BM25 负责关键词精确匹配，例如接口名、错误码、配置项。
- 向量检索负责语义召回，例如口语化问题、近义表达。
- 最后对 BM25 分数和向量分数做归一化融合排序。

## 如何向面试官介绍这个项目

这是一个团队知识库 RAG Demo，用来解决研发团队文档分散、规范难查、经验难沉淀的问题。

离线阶段，我实现了文档上传、清洗、切分、Embedding 和向量入库。每个 chunk 都带有文件名、chunk_id、来源路径等 metadata，方便回答时做引用溯源。

在线阶段，我把用户问题先做 Query Rewrite，再通过 Retriever 召回相关片段，随后做 Context Packing，把上下文注入 Prompt，最后调用 LLM 生成答案。这个流程可以体现完整的 RAG 工程链路。

MBA-RAG 方面，我参考论文把检索策略抽象为多个 arm，让系统根据问题复杂度在 no-retrieval、light、standard、deep retrieval 之间动态选择。对于复杂问题，deep retrieval 会进一步拆分子查询、执行多轮检索、融合去重并动态停止。策略通过真实检索成本、代理 reward 和用户点赞/点踩持续更新，重点展示 adaptive retrieval、成本意识和在线 bandit 学习思想。

Memory 方面，我区分了短期记忆和长期记忆。短期记忆保证多轮对话连贯，长期记忆用于沉淀团队显式确认的重要信息，例如接口规范、业务口径、项目约定。

这个项目也可以迁移到广告诊断 Data Agent 场景：团队文档知识库可以替换成广告业务 SOP、指标口径、投放诊断规则；当前的 RAG 召回和 Prompt 编排可以扩展成诊断 Agent；CodeReview Harness 的思想可以迁移成 Agent 评估 Harness，用固定案例评估召回质量、答案准确性和诊断稳定性。

单元测试 Agent 可以作为研发提效能力补充来介绍：Agent 先静态理解代码结构和边界条件，再生成 pytest 测试并执行，根据失败日志继续修复测试。这体现了“代码理解 → 测试生成 → 工具调用 → 反馈修正”的 Agent 闭环，和 CodeReview / Evaluation Harness 的思路一致。

## AI CodeReview 思路

后续可以为这个 Demo 增加 CodeReview Harness：

- 准备一组固定问题和标准答案，覆盖召回准确率、引用正确性、长期记忆命中、多轮追问。
- 每次修改 Prompt、chunk 参数或模型后自动跑评估。
- 记录答案是否引用正确 chunk，是否出现幻觉，是否遗漏关键约束。
- 用这套 Harness 评估 Agent 版本迭代质量。
