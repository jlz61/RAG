"""pytest 执行模块：在临时目录运行生成的测试代码。"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TestRunResult:
    """pytest 执行结果。"""

    passed: bool
    return_code: int
    log: str
    coverage_summary: str
    temp_dir: str


def run_pytest_for_single_file(
    source_path: Path,
    test_code: str,
    timeout_seconds: int = 30,
) -> TestRunResult:
    """复制源码和测试到临时目录，运行 pytest + coverage。"""

    with tempfile.TemporaryDirectory(prefix="unit_test_agent_") as tmp:
        tmp_path = Path(tmp)
        target_module = tmp_path / "target_module.py"
        test_file = tmp_path / "test_target_module.py"

        shutil.copy2(source_path, target_module)
        test_file.write_text(test_code, encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "pytest",
            str(test_file.name),
            "--cov=target_module",
            "--cov-report=term-missing",
            "-q",
        ]
        try:
            completed = subprocess.run(
                cmd,
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            log = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
            return TestRunResult(
                passed=completed.returncode == 0,
                return_code=completed.returncode,
                log=log.strip(),
                coverage_summary=_extract_coverage_summary(log),
                temp_dir=str(tmp_path),
            )
        except subprocess.TimeoutExpired as exc:
            log = f"pytest 执行超时：超过 {timeout_seconds} 秒。\n{exc.stdout or ''}\n{exc.stderr or ''}"
            return TestRunResult(
                passed=False,
                return_code=124,
                log=log.strip(),
                coverage_summary="未生成覆盖率报告。",
                temp_dir=str(tmp_path),
            )


def _extract_coverage_summary(log: str) -> str:
    lines = log.splitlines()
    capture = []
    in_coverage = False
    for line in lines:
        if line.startswith("Name ") or line.startswith("Name\t"):
            in_coverage = True
        if in_coverage:
            capture.append(line)
        if in_coverage and line.startswith("TOTAL"):
            break
    return "\n".join(capture).strip() or "未生成覆盖率报告。"

