"""
跨文件事实记忆工具 — 让 agent 能主动记住跨会话的信息。

这是「跨文件记忆」的第一层：agent 在对话中自己判断某件事值得记住时，
调用 remember() 存储为声明性事实，下次对话启动时通过 embedding 检索召回。

对标 Claude Code 的 "Writing memory" 行为。

用法:
    from tools.remember import RememberTool
    tool = RememberTool(super_memory_manager)
    tool_registry.register(tool)
"""

from .registry import BaseTool


class RememberTool(BaseTool):
    """
    跨文件记忆工具。当 agent 发现以下信息对未来会话有用时，主动调用：
      - 项目配置/约定（"测试用 pytest 不是 unittest"）
      - 用户偏好（"用户喜欢用 Class-based View"）
      - 已知问题/陷阱（"Python 版本必须 3.10+ 因为用了 match 语句"）
      - 环境信息（"API key 在 .env 文件里"）

    存入的内容会在下次对话启动时自动检索召回，不需要用户手动管理。
    """

    name = "remember"
    description = (
        "永久记住一条信息，使其能在未来的对话中被自动检索到。"
        "当你了解到以后可能有用的项目配置、用户偏好、已知问题、环境信息时，"
        "主动调用此工具保存。每条信息附带标签以便精确检索。"
        "不要记琐碎的一次性信息——只记真正对以后有帮助的。"
    )

    parameters = {
        "fact": {
            "type": "string",
            "description": "要记住的事实。写成完整的、自包含的句子，包含足够的上下文使未来的自己能理解。例: '项目 test 框架是 pytest，运行命令是 pytest tests/ -v'",
            "required": True,
        },
        "tags": {
            "type": "array",
            "description": "检索标签，如 ['python', 'test', 'pytest']。帮助未来精确检索",
            "items": {"type": "string"},
        },
    }

    def __init__(self, sm_manager=None):
        """
        Args:
            sm_manager: SuperMemoryManager 实例（由 main.py 注入）
        """
        self._manager = sm_manager

    def execute(self, fact: str, tags: list[str] | None = None) -> str:
        if self._manager is None:
            return "[错误] 超级记忆管理器未初始化，无法存储事实。"

        if not fact or not fact.strip():
            return "[错误] fact 不能为空。请提供一条有意义的事实。"

        fact_id = self._manager.store_fact(
            content=fact.strip(),
            tags=tags or [],
            source="agent",
        )

        if fact_id:
            tags_str = f"（标签: {', '.join(tags or [])}）" if tags else ""
            return (
                f"[OK] 已记住: {fact.strip()[:100]} {tags_str}\n"
                f"   ID: {fact_id}\n"
                f"   下次对话将自动检索到这个信息。"
            )
        else:
            return "[提示] 超级记忆已禁用，事实未存储。"
