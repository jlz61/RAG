"""代码静态分析模块：用 ast 提取测试生成所需的结构信息。"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class FunctionInfo:
    """函数或方法的静态分析结果。"""

    name: str
    args: list[str]
    defaults_count: int
    docstring: str
    raises: list[str]
    branches: int
    returns: int
    is_method: bool = False
    class_name: str | None = None


@dataclass
class CodeAnalysis:
    """单文件代码分析结果。"""

    file_name: str
    module_name: str
    imports: list[str]
    functions: list[FunctionInfo]
    classes: list[str]
    syntax_error: str | None = None

    def to_markdown(self) -> str:
        if self.syntax_error:
            return f"### 静态分析失败\n\n```text\n{self.syntax_error}\n```"

        lines = [
            "### 文件信息",
            f"- 文件名：`{self.file_name}`",
            f"- 临时测试模块名：`{self.module_name}`",
            "",
            "### 依赖导入",
        ]
        if self.imports:
            lines.extend(f"- `{item}`" for item in self.imports)
        else:
            lines.append("- 未发现显式 import")

        lines.extend(["", "### 函数 / 方法"])
        if not self.functions:
            lines.append("- 未发现可测试的函数或方法")
        for item in self.functions:
            owner = f"{item.class_name}." if item.class_name else ""
            args = ", ".join(item.args)
            lines.append(f"- `{owner}{item.name}({args})`")
            lines.append(
                f"  - 分支数：{item.branches}，返回语句：{item.returns}，显式异常：{len(item.raises)}"
            )
            if item.raises:
                lines.append(f"  - 异常类型：{', '.join(item.raises)}")
            if item.docstring:
                lines.append(f"  - Docstring：{item.docstring[:120]}")

        if self.classes:
            lines.extend(["", "### 类"])
            lines.extend(f"- `{class_name}`" for class_name in self.classes)

        return "\n".join(lines)


def analyze_python_file(file_path: Path, module_name: str = "target_module") -> CodeAnalysis:
    """读取 Python 文件并提取函数、类、依赖和边界线索。"""

    source = file_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError as exc:
        return CodeAnalysis(
            file_name=file_path.name,
            module_name=module_name,
            imports=[],
            functions=[],
            classes=[],
            syntax_error=f"{exc.__class__.__name__}: {exc}",
        )

    imports = _extract_imports(tree)
    functions: list[FunctionInfo] = []
    classes: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(_analyze_function(node))
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(_analyze_function(child, class_name=node.name))

    return CodeAnalysis(
        file_name=file_path.name,
        module_name=module_name,
        imports=imports,
        functions=functions,
        classes=classes,
    )


def _extract_imports(tree: ast.AST) -> list[str]:
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports.append(f"{'.' * node.level}{module}")
    return sorted(set(imports))


def _analyze_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str | None = None,
) -> FunctionInfo:
    args = [arg.arg for arg in _iter_args(node.args)]
    if class_name and args and args[0] in {"self", "cls"}:
        args = args[1:]

    raises = []
    for child in ast.walk(node):
        if isinstance(child, ast.Raise) and child.exc is not None:
            raises.append(_expr_name(child.exc))

    branches = sum(isinstance(child, (ast.If, ast.For, ast.While, ast.Try, ast.Match)) for child in ast.walk(node))
    returns = sum(isinstance(child, ast.Return) for child in ast.walk(node))
    docstring = ast.get_docstring(node) or ""

    return FunctionInfo(
        name=node.name,
        args=args,
        defaults_count=len(node.args.defaults) + len(node.args.kw_defaults),
        docstring=docstring,
        raises=sorted(set(raises)),
        branches=branches,
        returns=returns,
        is_method=class_name is not None,
        class_name=class_name,
    )


def _iter_args(args: ast.arguments) -> Iterable[ast.arg]:
    yield from args.posonlyargs
    yield from args.args
    yield from args.kwonlyargs


def _expr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        return _expr_name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.__class__.__name__

