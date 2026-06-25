"""
显性回忆工具 — 让 Agent 主动调用以检索跨会话记忆。

这是记忆加载显性化的核心：
  - 不再被动把记忆注入 system prompt（Agent 无意识）
  - 改为 Agent 主动调用 recall_memory，获取相关记忆内容
  - 配合 system prompt 中的声明，让 Agent 产生"我有记忆"的自我认知

用法:
    from tools.recall_memory import RecallMemoryTool
    tool = RecallMemoryTool(super_memory_manager)
    tool_registry.register(tool)
"""

from .registry import BaseTool


class RecallMemoryTool(BaseTool):
    """
    从超级记忆系统中检索相关记忆。

    Agent 在以下情况应调用此工具：
      - 开始新任务时，想确认是否有过往经验可参考
      - 遇到错误时，想查看是否有已知的恢复策略
      - 用户提到某个项目/技术时，想回忆相关配置或偏好
      - 不确定当前环境约束时，查看已记住的事实
    """

    name = "recall_memory"
    description = (
        "从长期记忆系统中检索相关记忆。"
        "当你觉得需要参考过往经验、已知事实、项目配置或用户偏好时调用此工具。"
        "传入当前任务的主题或关键词，系统会返回最相关的历史经验和事实。"
        "这是你的'主动回忆'能力——只有调用它，你才能获取跨会话的长期记忆。"
    )

    parameters = {
        "query": {
            "type": "string",
            "description": (
                "检索关键词。用自然语言描述你当前的任务主题或需要回忆的内容。"
                "例: 'pytest 测试配置'、'YAML 编辑技巧'、'用户偏好'"
            ),
            "required": True,
        },
        "top_k": {
            "type": "integer",
            "description": "最多返回多少条记忆，默认 3，最大 10",
        },
    }

    def __init__(self, sm_manager=None):
        """
        Args:
            sm_manager: SuperMemoryManager 实例（由 main.py 注入）
        """
        self._manager = sm_manager

    def execute(self, query: str, top_k: int = 3) -> str:
        if self._manager is None:
            return (
                "[错误] 超级记忆管理器未初始化，无法检索记忆。"
                "请确保在 main.py 中正确创建了 SuperMemoryManager 并注入了 RecallMemoryTool。"
            )

        if not self._manager.enabled:
            return "[提示] 超级记忆系统当前已禁用，无历史记忆可检索。"

        top_k = max(1, min(top_k, 10))

        # 检索过程性经验 + 声明性事实
        insights = self._manager.retrieve_relevant(query, top_k=top_k)
        facts = self._manager.retrieve_facts(query, top_k=top_k)

        if not insights and not facts:
            return (
                f"[提示] 未找到与 '{query}' 相关的历史记忆。\n"
                f"  可能原因: 1) 这是全新话题 2) 记忆尚未积累足够 3) 查询词太具体\n"
                f"  建议: 尝试用更宽泛的关键词再试一次，或直接继续任务。"
            )

        # 格式化记忆内容（已压缩）
        formatted = self._manager.format_for_prompt(insights=insights, facts=facts)
        return formatted
