"""单元测试生成 Agent：分析代码、生成测试、运行并按失败日志修复。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser

from src.code_analyzer import CodeAnalysis, FunctionInfo, analyze_python_file
from src.test_prompts import FIX_TEST_PROMPT, GENERATE_TEST_PROMPT
from src.test_runner import TestRunResult, run_pytest_for_single_file
from src.utils import AppSettings, get_chat_llm


@dataclass
class UnitTestAgentResult:
    """单元测试 Agent 输出。"""

    status: str
    analysis_markdown: str
    test_code: str
    run_log: str
    coverage_summary: str
    fix_rounds: int


class UnitTestAgent:
    """编排单文件 Python 单元测试生成与修复。"""

    def __init__(self, settings: AppSettings, max_fix_rounds: int = 2):
        self.settings = settings
        self.max_fix_rounds = max_fix_rounds
        self.llm = get_chat_llm(settings)

    def run(
        self,
        file_path: Path,
        target: str = "",
        business_context: str = "",
    ) -> UnitTestAgentResult:
        """执行完整 Agent 流程。"""

        if file_path.suffix.lower() != ".py":
            return UnitTestAgentResult(
                status="失败：首版仅支持上传单个 .py 文件。",
                analysis_markdown="",
                test_code="",
                run_log="",
                coverage_summary="",
                fix_rounds=0,
            )

        source_code = file_path.read_text(encoding="utf-8", errors="ignore")
        analysis = analyze_python_file(file_path)
        analysis_markdown = analysis.to_markdown()
        if analysis.syntax_error:
            return UnitTestAgentResult(
                status="失败：源码存在语法错误，无法生成可运行测试。",
                analysis_markdown=analysis_markdown,
                test_code="",
                run_log=analysis.syntax_error,
                coverage_summary="未生成覆盖率报告。",
                fix_rounds=0,
            )

        test_code = self._generate_test_code(
            source_code=source_code,
            analysis=analysis,
            analysis_markdown=analysis_markdown,
            target=target.strip() or "尽量覆盖所有可测试函数和类",
            business_context=business_context.strip() or "未提供额外业务背景",
        )

        run_result = run_pytest_for_single_file(file_path, test_code)
        fix_rounds = 0
        while not run_result.passed and fix_rounds < self.max_fix_rounds and self.llm is not None:
            fix_rounds += 1
            test_code = self._fix_test_code(
                source_code=source_code,
                analysis_markdown=analysis_markdown,
                test_code=test_code,
                run_log=run_result.log,
            )
            run_result = run_pytest_for_single_file(file_path, test_code)

        status = self._format_status(run_result, fix_rounds)
        return UnitTestAgentResult(
            status=status,
            analysis_markdown=analysis_markdown,
            test_code=test_code,
            run_log=run_result.log,
            coverage_summary=run_result.coverage_summary,
            fix_rounds=fix_rounds,
        )

    def _generate_test_code(
        self,
        source_code: str,
        analysis: CodeAnalysis,
        analysis_markdown: str,
        target: str,
        business_context: str,
    ) -> str:
        if self.llm is None:
            return _mock_test_code(analysis)

        chain = GENERATE_TEST_PROMPT | self.llm | StrOutputParser()
        raw = chain.invoke(
            {
                "target": target,
                "business_context": business_context,
                "analysis": analysis_markdown,
                "source_code": source_code,
            }
        )
        return _extract_python_code(raw)

    def _fix_test_code(
        self,
        source_code: str,
        analysis_markdown: str,
        test_code: str,
        run_log: str,
    ) -> str:
        chain = FIX_TEST_PROMPT | self.llm | StrOutputParser()
        raw = chain.invoke(
            {
                "analysis": analysis_markdown,
                "source_code": source_code,
                "test_code": test_code,
                "run_log": run_log[-6000:],
            }
        )
        return _extract_python_code(raw)

    @staticmethod
    def _format_status(run_result: TestRunResult, fix_rounds: int) -> str:
        final_state = "通过" if run_result.passed else "失败"
        return (
            f"最终状态：{final_state}\n"
            f"pytest 返回码：{run_result.return_code}\n"
            f"自动修复轮次：{fix_rounds}"
        )


def _extract_python_code(raw: str) -> str:
    """从 LLM 输出中提取 Python 代码块。"""

    match = re.search(r"```(?:python)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    code = match.group(1) if match else raw
    return code.strip()


def _mock_test_code(analysis: CodeAnalysis) -> str:
    """无 API Key 时生成基础 pytest 模板，保证 Demo 可运行。"""

    functions = [item for item in analysis.functions if not item.is_method]
    lines = [
        '"""Auto-generated pytest tests by mock UnitTestAgent."""',
        "",
        "import inspect",
        "",
        "import pytest",
        "",
        "import target_module",
        "",
        "",
        "def test_module_imports_successfully():",
        "    assert target_module is not None",
        "",
    ]

    if not functions:
        lines.extend(
            [
                "def test_module_has_public_members():",
                "    public_members = [name for name in dir(target_module) if not name.startswith('_')]",
                "    assert public_members",
                "",
            ]
        )
        return "\n".join(lines)

    for function in functions[:8]:
        lines.extend(_mock_test_for_function(function))

    return "\n".join(lines)


def _mock_test_for_function(function: FunctionInfo) -> list[str]:
    test_name = re.sub(r"[^a-zA-Z0-9_]", "_", function.name)
    lines = [
        f"def test_{test_name}_is_callable():",
        f"    assert callable(target_module.{function.name})",
        f"    signature = inspect.signature(target_module.{function.name})",
        f"    assert signature is not None",
        "",
    ]

    if not function.args:
        lines.extend(
            [
                f"def test_{test_name}_can_be_called_without_arguments():",
                f"    target_module.{function.name}()",
                "",
            ]
        )
    elif function.raises:
        args = ", ".join("None" for _ in function.args)
        lines.extend(
            [
                f"def test_{test_name}_documents_exception_path():",
                "    with pytest.raises(Exception):",
                f"        target_module.{function.name}({args})",
                "",
            ]
        )

    return lines

