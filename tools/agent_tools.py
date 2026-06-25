"""
Agent 间协作工具 — 让主 agent 能把子任务委派给子 agent。

1 个工具:
  delegate_task — 将独立子任务委派给子 agent 执行，返回结论

适用场景:
  - 大规模代码搜索（子 agent 用受限工具集批量扫描）
  - 独立分析任务（不污染主 agent 的对话历史）
  - 并行执行（多个子 agent 同时处理不同文件/维度）

用法:
    from tools.agent_tools import DelegateTaskTool

    tool = DelegateTaskTool(sub_agent_manager)
    result = tool.execute(task="搜索所有 TODO 注释")
"""

from .registry import BaseTool


class DelegateTaskTool(BaseTool):
    """
    子 Agent 委派工具。

    主 agent 可以调用此工具将独立子任务发给子 agent 执行。
    子 agent 有独立的对话上下文，不会污染主 agent 的历史。
    """

    name = "delegate_task"
    description = (
        "将独立子任务委派给子 agent 执行。适用于：大规模文件搜索、"
        "独立代码分析、跨文件信息收集等可以独立完成的任务。"
        "子 agent 有独立的对话上下文，不会污染主 agent 的消息历史。"
        "每次委派只做一件事，保持任务聚焦。"
    )

    parameters = {
        "task": {
            "type": "string",
            "description": "要委派的任务描述。要具体、可验证。如 '搜索 src/ 下所有 TODO 注释并归类'",
            "required": True,
        },
        "tool_allowlist": {
            "type": "array",
            "description": "允许子 agent 使用的工具名列表。如 ['read_file', 'grep_search']。默认只给只读工具",
            "items": {"type": "string"},
        },
        "model_hint": {
            "type": "string",
            "description": "建议子 agent 使用的模型（可选）。复杂任务用更强大的模型",
        },
    }

    def __init__(self, sub_agent_manager=None):
        """
        Args:
            sub_agent_manager: SubAgentManager 实例（由 main.py 注入）
        """
        self._manager = sub_agent_manager

    def execute(
        self,
        task: str,
        tool_allowlist: list[str] | None = None,
        model_hint: str = "",
    ) -> str:
        if self._manager is None:
            return (
                "[错误] 子 Agent 管理器未初始化。"
                "请确保在 main.py 中正确创建了 SubAgentManager 并注入了 DelegateTaskTool。"
            )

        # 默认只给只读工具
        if tool_allowlist is None:
            tool_allowlist = [
                "read_file",
                "glob_search",
                "grep_search",
                "list_directory",
            ]

        model_id = model_hint if model_hint else None

        print(f"\n  🤖 [Delegate] 委派任务: {task[:80]}...")

        result = self._manager.delegate(
            task=task,
            tools=tool_allowlist,
            model_id=model_id,
        )

        if result.success:
            return (
                f"=== 子 Agent 执行结果 ===\n"
                f"任务: {task}\n"
                f"模型: {result.model_used}\n"
                f"工具调用: {result.tool_calls_made} 次\n"
                f"结果:\n{result.output}"
            )
        else:
            return (
                f"=== 子 Agent 执行失败 ===\n"
                f"任务: {task}\n"
                f"错误: {result.error}\n"
                f"输出: {result.output}"
            )
