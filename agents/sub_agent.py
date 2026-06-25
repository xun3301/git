"""
子 Agent 委派系统

让主 agent 能把任务委派给独立上下文的子 agent 执行。
适用于:
  - 大规模代码搜索（子 agent 用便宜模型批量扫描）
  - 独立分析任务（不污染主 agent 的对话历史）
  - 并行执行（多个子 agent 同时处理不同维度）

关键设计:
  - 子 agent 是独立的 AgentLoop 实例，有完全隔离的消息历史
  - 可指定不同的模型（搜索用 Haiku，推理用 Opus）
  - 可限制工具集（如只给子 agent 读工具）
  - 子 agent 只返回结论，不返回完整对话过程

用法:
    from agents.sub_agent import SubAgentManager
    manager = SubAgentManager(router, prompt_builder, registry)
    result = manager.delegate("搜索所有 Python 文件", tools=["read_file", "glob_search"])
"""

from dataclasses import dataclass
from typing import Optional

from core.model_router import ModelRouter
from core.agent_loop import AgentLoop
from tools.registry import ToolRegistry


@dataclass
class SubAgentResult:
    """子 agent 执行结果"""
    task: str
    output: str
    tool_calls_made: int
    iterations_used: int
    model_used: str
    success: bool
    error: Optional[str] = None


class SubAgentManager:
    """
    子 Agent 管理器。

    核心方法 delegate() 创建独立 AgentLoop，运行任务，返回结论。
    """

    def __init__(
        self,
        model_router: ModelRouter,
        tool_registry: ToolRegistry,
    ):
        self._router = model_router
        self._tool_registry = tool_registry

    def delegate(
        self,
        task: str,
        tools: Optional[list[str]] = None,
        model_id: Optional[str] = None,
        system_prompt: str = "你是一个专业的分析助手。只返回分析结论，不要闲聊。",
        max_iterations: int = 10,
        max_tokens: int = 8000,
    ) -> SubAgentResult:
        """
        委派任务给子 agent。

        Args:
            task: 任务描述
            tools: 允许子 agent 使用的工具名列表，None = 不限制
            model_id: 为子 agent 指定的模型，None = 使用默认
            system_prompt: 子 agent 的 system prompt
            max_iterations: 最大工具调用循环数
            max_tokens: 最大输出 token

        Returns:
            SubAgentResult
        """
        # 构建子 agent 的工具集
        sub_tool_schemas = []
        if tools is not None:
            all_schemas = self._tool_registry.get_tool_schemas()
            tool_name_set = set(tools)
            for s in all_schemas:
                if s["name"] in tool_name_set:
                    sub_tool_schemas.append(s)
        else:
            sub_tool_schemas = self._tool_registry.get_tool_schemas()

        # 创建独立的 AgentLoop
        sub_agent = AgentLoop(
            model_router=self._router,
            system_prompt=system_prompt,
            tools=sub_tool_schemas,
            model_id=model_id,
            max_iterations=max_iterations,
            max_tokens=max_tokens,
        )
        sub_agent.set_tool_registry(self._tool_registry)

        # 运行
        try:
            print(f"\n  [SubAgent] 开始任务: {task[:80]}...")
            response = sub_agent.run(task, model_id=model_id)
            success = response.stop_reason == "end_turn"
            print(
                f"  [SubAgent] 完成: "
                f"tools={len(response.tool_calls)}, "
                f"iter_used={len(response.tool_calls)}, "
                f"ok={success}"
            )

            return SubAgentResult(
                task=task,
                output=response.text,
                tool_calls_made=len(response.tool_calls),
                iterations_used=len(response.tool_calls),
                model_used=response.model_used,
                success=success,
                error=None if success else f"stop_reason={response.stop_reason}",
            )
        except Exception as e:
            print(f"  [SubAgent] 异常: {e}")
            return SubAgentResult(
                task=task,
                output="",
                tool_calls_made=0,
                iterations_used=0,
                model_used=model_id or "unknown",
                success=False,
                error=str(e),
            )

    def delegate_parallel(
        self,
        tasks: list[str],
        tools: Optional[list[str]] = None,
        model_id: Optional[str] = None,
        **kwargs,
    ) -> list[SubAgentResult]:
        """
        并行委派多个任务。

        Args:
            tasks: 多个任务描述
            tools: 统一的工具限制
            model_id: 统一的模型选择
            **kwargs: 传给每个 delegate() 的额外参数

        Returns:
            结果列表（与 tasks 同序）
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = [None] * len(tasks)

        def _run_one(idx: int, task: str) -> tuple[int, SubAgentResult]:
            return idx, self.delegate(task, tools=tools, model_id=model_id, **kwargs)

        with ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as executor:
            futures = {
                executor.submit(_run_one, i, t): i
                for i, t in enumerate(tasks)
            }
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        return results
