"""
命令执行工具 — 让 agent 能运行 Shell 命令。

1 个工具:
  run_command — 在安全沙箱内执行命令，返回 stdout/stderr + exit code

安全设计:
  - 工作目录限制在 allowed_directories 内
  - 超时保护（默认 120s，最大 600s）
  - 危险命令拦截
  - 输出截断保护

用法:
    from tools.execution_tools import create_execution_tools
"""

import os
import subprocess
import shlex
from pathlib import Path

from .registry import BaseTool


# ── 安全黑名单 ──────────────────────────────────────────

_DANGEROUS_PATTERNS = [
    # 破坏性文件操作（递归强制删除）
    ("rm", "-rf", "/"),
    ("rm", "-rf", "~"),
    ("rm", "-rf", "*"),
    # 格式化磁盘
    ("mkfs",),
    ("format",),
    # fork 炸弹
    (":(){ :|:& };:",),
    # 覆盖系统文件
    (">", "/dev/sda"),
    # 关机/重启
    ("shutdown",),
    ("reboot",),
    ("halt",),
    # 提权
    ("sudo", "rm"),
    ("sudo", "dd"),
    # 下载 + 执行（管道）
    ("curl", "|", "sh"),
    ("wget", "|", "sh"),
    # 修改系统关键文件
    ("/etc/passwd",),
    ("/etc/shadow",),
    ("/etc/sudoers",),
    ("chmod", "777", "/"),
    ("chown", "-R", "/"),
]


def _is_dangerous(command: str) -> str | None:
    """
    检查命令是否包含危险模式。

    Returns:
        危险原因字符串，安全则返回 None
    """
    cmd_lower = command.lower()
    for pattern in _DANGEROUS_PATTERNS:
        if all(p.lower() in cmd_lower for p in pattern):
            return f"拦截危险命令: 包含 '{' '.join(pattern)}'"
    return None


# ── 工具实现 ──────────────────────────────────────────


class RunCommandTool(BaseTool):
    """
    Shell 命令执行工具。

    agent 可以用它来:
    - 运行测试 (pytest, python -m unittest)
    - 验证语法 (python -m py_compile)
    - 安装依赖 (pip install)
    - git 操作 (git status, git diff)
    - 列出文件 (ls, dir)
    - 任何其他开发相关的 shell 命令
    """

    name = "run_command"
    description = (
        "执行一条 Shell 命令并返回输出。适用于运行测试、验证语法、"
        "git 操作、安装依赖等开发场景。命令在 workspace 目录下执行。"
        "长时间运行的命令会在超时后被终止。"
    )

    parameters = {
        "command": {
            "type": "string",
            "description": "要执行的 shell 命令。如 'pytest test.py' 或 'git status'",
            "required": True,
        },
        "working_dir": {
            "type": "string",
            "description": "工作目录（相对于 workspace），不填则使用默认 workspace",
        },
        "timeout_ms": {
            "type": "integer",
            "description": "超时毫秒数，默认 120000（2 分钟），最大 600000（10 分钟）",
        },
    }

    def __init__(
        self,
        allowed_dirs: list[str],
        default_timeout_ms: int = 120_000,
        max_timeout_ms: int = 600_000,
    ):
        self._allowed = allowed_dirs
        self._default_timeout = default_timeout_ms
        self._max_timeout = max_timeout_ms

    def execute(
        self,
        command: str,
        working_dir: str = "",
        timeout_ms: int | None = None,
    ) -> str:
        # 1. 安全检查
        danger = _is_dangerous(command)
        if danger:
            return f"[安全拦截] {danger}"

        # 2. 确定工作目录
        if working_dir:
            cwd = Path(self._allowed[0]) / working_dir
            cwd = cwd.resolve()
            # 确保在 allowed_dirs 内
            allowed = False
            for ad in self._allowed:
                try:
                    cwd.relative_to(Path(ad).resolve())
                    allowed = True
                    break
                except ValueError:
                    continue
            if not allowed:
                cwd = Path(self._allowed[0]).resolve()
        else:
            cwd = Path(self._allowed[0]).resolve()

        # 确保目录存在
        cwd.mkdir(parents=True, exist_ok=True)

        # 3. 超时
        if timeout_ms is None:
            timeout_ms = self._default_timeout
        timeout_ms = min(timeout_ms, self._max_timeout)
        timeout_sec = timeout_ms / 1000.0

        # 4. 执行
        try:
            # Windows: 使用 cmd.exe；POSIX: 使用 /bin/sh
            if os.name == "nt":
                proc = subprocess.run(
                    command,
                    shell=True,
                    cwd=str(cwd),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    encoding="utf-8",
                    errors="replace",
                )
            else:
                proc = subprocess.run(
                    command,
                    shell=True,
                    cwd=str(cwd),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    executable="/bin/bash",
                )

        except subprocess.TimeoutExpired:
            return (
                f"[超时] 命令在 {timeout_ms}ms 后未完成，已被终止。\n"
                f"命令: {command}\n"
                f"提示: 对于长时间任务，尝试增加 timeout_ms 参数（最大 {self._max_timeout}ms）"
            )
        except FileNotFoundError:
            return f"[错误] 命令或可执行文件未找到: {command.split()[0] if command else ''}"
        except Exception as e:
            return f"[错误] 命令执行异常: {e}"

        # 5. 格式化输出
        parts = [f"=== 命令执行结果 ==="]
        parts.append(f"工作目录: {cwd}")
        parts.append(f"退出码: {proc.returncode}")
        parts.append(f"耗时: {timeout_ms}ms 内")

        # stdout
        stdout = (proc.stdout or "").strip()
        if stdout:
            # 截断过长的输出
            if len(stdout) > 8000:
                stdout = stdout[:8000] + "\n\n... [stdout 已截断，共 {} 字符]".format(
                    len(proc.stdout)
                )
            parts.append(f"\n--- stdout ---")
            parts.append(stdout)

        # stderr
        stderr = (proc.stderr or "").strip()
        if stderr:
            if len(stderr) > 4000:
                stderr = stderr[:4000] + "\n\n... [stderr 已截断，共 {} 字符]".format(
                    len(proc.stderr)
                )
            parts.append(f"\n--- stderr ---")
            parts.append(stderr)

        if not stdout and not stderr:
            parts.append("\n(无输出)")

        return "\n".join(parts)


# ── 工厂函数 ──────────────────────────────────────────


def create_execution_tools(
    allowed_dirs: list[str],
    default_timeout_ms: int = 120_000,
) -> list[BaseTool]:
    """创建命令执行工具"""
    return [
        RunCommandTool(allowed_dirs, default_timeout_ms=default_timeout_ms),
    ]
