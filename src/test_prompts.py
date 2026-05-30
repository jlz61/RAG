"""单元测试生成 Agent 使用的 Prompt。"""

from langchain_core.prompts import PromptTemplate


GENERATE_TEST_PROMPT = PromptTemplate.from_template(
    """你是资深 Python 测试工程师。请为给定的单文件 Python 代码生成 pytest 单元测试。

要求：
1. 只输出一个完整的 Python 测试文件代码块，不要解释。
2. 被测代码在测试运行目录中固定命名为 target_module.py。
3. 测试代码应从 target_module 导入函数或类。
4. 覆盖正常路径、边界值、异常路径；必要时使用 monkeypatch 或 unittest.mock。
5. 不要修改被测源码，不要访问网络，不要依赖真实外部服务。

测试目标：
{target}

业务背景：
{business_context}

静态分析摘要：
{analysis}

源码：
```python
{source_code}
```

pytest 测试文件："""
)


FIX_TEST_PROMPT = PromptTemplate.from_template(
    """你是资深 Python 测试工程师。下面的 pytest 测试运行失败了，请只修复测试代码。

要求：
1. 只输出一个完整的 Python 测试文件代码块，不要解释。
2. 不要修改 target_module.py 的业务源码。
3. 如果失败是缺少第三方依赖，尽量用 monkeypatch/mock 隔离。
4. 保留已有有效测试，修复导入、断言、mock 或边界假设。

静态分析摘要：
{analysis}

源码：
```python
{source_code}
```

当前测试代码：
```python
{test_code}
```

pytest 失败日志：
```text
{run_log}
```

修复后的 pytest 测试文件："""
)

