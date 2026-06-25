"""
用户交互工具 — 让 agent 能在执行中反问用户、跟踪任务进度。

2 个工具:
  ask_user    — 遇到歧义时反问用户，获取澄清
  todo_write  — 维护任务列表，跟踪多步骤任务进度

用法:
    from tools.user_tools import create_user_tools
"""

import json
import os
from datetime import datetime
from pathlib import Path

from .registry import BaseTool


# ================================================================
#  ask_user — 执行中反问用户
# ================================================================


class AskUserTool(BaseTool):
    """
    执行中反问用户。

    当 agent 遇到以下情况时应使用此工具：
    - 用户指令存在歧义（多个可能的解释）
    - 需要用户在多个选项中选择
    - 需要确认高风险操作（如删除文件）
    - 需要用户补充关键信息

    在 CLI 模式下，此工具会阻塞并等待用户输入。
    """

    name = "ask_user"
    description = (
        "当遇到歧义、需要选择、或需要用户确认时，向用户提问。"
        "在继续执行前获取用户明确的回答。"
    )

    parameters = {
        "question": {
            "type": "string",
            "description": "要问用户的问题",
            "required": True,
        },
        "header": {
            "type": "string",
            "description": "简短的问题标题（最多 12 字符），如 '文件选择'、'确认删除'",
        },
        "options": {
            "type": "array",
            "description": "可选的选项列表，如 ['config.yaml', 'settings.json']。不提供则让用户自由输入",
            "items": {"type": "string"},
        },
    }

    def execute(
        self,
        question: str,
        header: str = "",
        options: list[str] | None = None,
    ) -> str:
        # 构建提示
        header_str = f"[{header}] " if header else ""
        print(f"\n  ❓ {header_str}{question}")

        if options:
            print(f"  选项:")
            for i, opt in enumerate(options, 1):
                print(f"    {i}. {opt}")
            print(f"  请输入数字 (1-{len(options)}) 或直接输入其他答案:")

            try:
                answer = input("  👤 > ").strip()
            except (EOFError, KeyboardInterrupt):
                return "[用户取消] 输入被中断"

            # 尝试解析为数字选项
            try:
                idx = int(answer) - 1
                if 0 <= idx < len(options):
                    selected = options[idx]
                    return f"[用户选择] 选项 {idx + 1}: {selected}"
            except ValueError:
                pass

            # 检查是否直接输入了某个选项的值
            if answer in options:
                return f"[用户选择] {answer}"

            return f"[用户回答] {answer}"
        else:
            print(f"  请输入你的回答:")
            try:
                answer = input("  👤 > ").strip()
            except (EOFError, KeyboardInterrupt):
                return "[用户取消] 输入被中断"

            if not answer:
                return "[用户未回答]"
            return f"[用户回答] {answer}"


# ================================================================
#  todo_write — 任务进度跟踪
# ================================================================


class TodoWriteTool(BaseTool):
    """
    多步骤任务跟踪。

    agent 在执行复杂任务时可以用此工具：
    - 开始任务时列出计划步骤
    - 完成每一步后更新状态
    - 确保不会遗漏步骤
    """

    name = "todo_write"
    description = (
        "维护一个任务列表，跟踪多步骤任务的进度。"
        "适用于 3+ 步骤的复杂任务——列出所有步骤，逐项标记完成。"
    )

    parameters = {
        "todos": {
            "type": "array",
            "description": "任务列表的 JSON 数组",
            "required": True,
            "items": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "任务描述",
                    },
                    "status": {
                        "type": "string",
                        "description": "任务状态: pending, in_progress, completed",
                        "enum": ["pending", "in_progress", "completed"],
                    },
                },
                "required": ["content", "status"],
            },
        },
    }

    def __init__(self, storage_path: str = "./memory_data"):
        self._storage = Path(storage_path)
        self._storage.mkdir(parents=True, exist_ok=True)
        self._todos_file = self._storage / "current_todos.json"

    def execute(self, todos: list[dict]) -> str:
        if not todos:
            return "[错误] todos 列表不能为空"

        # 验证格式
        for i, t in enumerate(todos):
            if "content" not in t or "status" not in t:
                return f"[错误] 第 {i+1} 个任务缺少 content 或 status 字段"
            if t["status"] not in ("pending", "in_progress", "completed"):
                return f"[错误] 第 {i+1} 个任务状态无效: {t['status']}"

        # 持久化
        data = {
            "updated_at": datetime.now().isoformat(),
            "todos": todos,
        }
        with open(self._todos_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # 格式化输出
        status_icons = {
            "pending": "⏳",
            "in_progress": "🔄",
            "completed": "✅",
        }
        completed = sum(1 for t in todos if t["status"] == "completed")
        total = len(todos)

        lines = [f"=== 任务进度: {completed}/{total} 完成 ==="]
        for i, t in enumerate(todos, 1):
            icon = status_icons.get(t["status"], "❓")
            lines.append(f"  {icon} {i}. {t['content']}")

        return "\n".join(lines)


# ── 工厂函数 ──────────────────────────────────────────


def create_user_tools(storage_path: str = "./memory_data") -> list[BaseTool]:
    """创建用户交互工具"""
    return [
        AskUserTool(),
        TodoWriteTool(storage_path=storage_path),
    ]
