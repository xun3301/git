"""
Agent Loop — 框架心脏。

实现 "感知 → 思考 → 行动 → 观察" 的闭环：

    user_msg → [模型推理] → text? → 返回给用户（结束）
                         → tool_use? → 执行工具 → tool_result → 继续循环

这是一个手动的 agentic loop（不依赖 SDK 的 tool_runner 黑盒），
每一步都显式可控，适合学习 agent 的内部机制。

用法:
    from core.model_router import ModelRouter
    from core.config import load_config
    from core.agent_loop import AgentLoop

    config = load_config()
    router = ModelRouter(config)
    agent = AgentLoop(router, system_prompt="你是一个助手")
    response = agent.run("帮我分析这段代码")
"""

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from anthropic import Anthropic
from anthropic.types import Message

from .model_router import ModelRouter
from .config import Config


@dataclass
class ToolCall:
    """单次工具调用记录"""
    name: str
    input: dict
    tool_use_id: str
    result: str = ""


@dataclass
class AgentResponse:
    """Agent 运行结果"""
    text: str                          # 最终文本回复
    tool_calls: list[ToolCall] = field(default_factory=list)  # 本轮所有工具调用
    stop_reason: str = ""              # end_turn / tool_use / max_tokens / refusal
    usage: dict = field(default_factory=dict)  # token 用量
    model_used: str = ""               # 实际使用的模型
    streamed: bool = False             # 文本是否已在流式输出中打印过


class AgentLoop:
    """
    核心 Agent 对话循环。

    特性:
    - 手动工具循环（完全可控）
    - 对话历史管理
    - Tool schema 注入
    - 迭代上限保护
    - Hook 注入点（为后续步骤预留）
    """

    def __init__(
        self,
        model_router: ModelRouter,
        system_prompt: str = "",
        tools: Optional[list[dict]] = None,
        model_id: Optional[str] = None,
        max_iterations: int = 25,
        max_tokens: int = 16000,
        streaming: bool = False,
    ):
        self._router = model_router
        self._system_prompt = system_prompt
        self._tools = tools or []
        self._model_id = model_router.resolve_model_id(model_id)
        self._max_iterations = max_iterations
        self._max_tokens = max_tokens
        self._streaming = streaming

        # 对话历史
        self._messages: list[dict] = []

        # Hook 系统（Step 7 注入）
        self._hook_system = None

        # 工具注册中心（Step 3 注入）
        self._tool_registry = None

        # 权限管理器（Step 5 注入）
        self._permission_manager = None

    # ── 公共入口 ────────────────────────────────────────

    def run(self, user_message: str, model_id: Optional[str] = None) -> AgentResponse:
        """
        运行一次完整的 agent 对话。

        Args:
            user_message: 用户输入
            model_id: 覆盖默认模型（如 "deepseek-v4-pro"）

        Returns:
            AgentResponse，包含最终文本、工具调用记录、用量等
        """
        actual_model = model_id or self._model_id

        # 触发 on_agent_start hook
        self._trigger_hook("on_agent_start", user_message=user_message)

        # 追加用户消息到历史（保留多轮上下文，不要重置）
        self._messages.append(
            {"role": "user", "content": user_message}
        )

        client = self._router.get_client(actual_model)
        model_info = self._router.get_model_info(actual_model)
        all_tool_calls: list[ToolCall] = []
        total_usage = {"input_tokens": 0, "output_tokens": 0}

        # ── 主循环 ──────────────────────────────────
        for iteration in range(1, self._max_iterations + 1):
            self._trigger_hook("on_iteration_start", iteration_num=iteration)

            # 调用模型
            self._trigger_hook(
                "pre_llm_call",
                messages=self._messages,
                tools=self._tools,
                model=actual_model,
            )

            try:
                response = self._call_model(client, actual_model, model_info)
            except Exception as e:
                print(f"  [ERROR] 模型调用失败: {e}")
                self._trigger_hook("on_agent_end", text="", tool_calls=all_tool_calls)
                return AgentResponse(
                    text=f"[模型调用失败] {e}",
                    tool_calls=all_tool_calls,
                    stop_reason="error",
                    usage=total_usage,
                    model_used=actual_model,
                )

            self._trigger_hook(
                "post_llm_call", response=response, messages=self._messages
            )

            # 累计 token
            if hasattr(response, "usage"):
                total_usage["input_tokens"] += response.usage.input_tokens
                total_usage["output_tokens"] += response.usage.output_tokens

            stop_reason = response.stop_reason
            print(f"  [Loop #{iteration}] stop_reason={stop_reason}")

            # 处理响应
            if stop_reason == "end_turn":
                # 模型已完成，返回文本
                text = self._extract_text(response)
                self._messages.append({
                    "role": "assistant",
                    "content": response.content
                })
                self._trigger_hook("on_agent_end", text=text, tool_calls=all_tool_calls)
                return AgentResponse(
                    text=text,
                    tool_calls=all_tool_calls,
                    stop_reason=stop_reason,
                    usage=total_usage,
                    model_used=actual_model,
                    streamed=self._streaming,
                )

            elif stop_reason == "tool_use":
                # 模型请求调用工具
                tool_calls_this_round = self._process_tool_calls(response)
                all_tool_calls.extend(tool_calls_this_round)

            elif stop_reason == "max_tokens":
                # 达到 token 上限
                text = self._extract_text(response)
                print(f"  [WARN] 达到 max_tokens 限制")
                return AgentResponse(
                    text=text + "\n\n[已达到最大 token 限制，回复可能不完整]",
                    tool_calls=all_tool_calls,
                    stop_reason=stop_reason,
                    usage=total_usage,
                    model_used=actual_model,
                )

            elif stop_reason == "refusal":
                # 模型拒绝回答
                text = self._extract_text(response)
                print(f"  [WARN] 模型拒绝回答")
                return AgentResponse(
                    text=f"[模型拒绝]: {text}",
                    tool_calls=all_tool_calls,
                    stop_reason=stop_reason,
                    usage=total_usage,
                    model_used=actual_model,
                )

            else:
                # 未知 stop_reason
                print(f"  [WARN] 未知 stop_reason: {stop_reason}")
                text = self._extract_text(response)
                if text:
                    return AgentResponse(
                        text=text,
                        tool_calls=all_tool_calls,
                        stop_reason=stop_reason,
                        usage=total_usage,
                        model_used=actual_model,
                    )
                # 实在没有内容，结束
                return AgentResponse(
                    text=f"[意外状态: {stop_reason}]",
                    tool_calls=all_tool_calls,
                    stop_reason=stop_reason,
                    usage=total_usage,
                    model_used=actual_model,
                )

        # 超过最大迭代次数
        return AgentResponse(
            text=f"[已达到最大迭代次数 {self._max_iterations}]",
            tool_calls=all_tool_calls,
            stop_reason="max_iterations",
            usage=total_usage,
            model_used=actual_model,
        )

    # ── 内部方法 ────────────────────────────────────────

    def _call_model(self, client: Anthropic, model_id: str, model_info) -> Message:
        """调用 SDK 发送消息"""
        kwargs = {
            "model": model_id,
            "max_tokens": self._max_tokens,
            "system": self._system_prompt,
            "messages": self._messages,
        }
        if self._tools:
            kwargs["tools"] = self._tools

        if self._streaming:
            # 流式模式：边流边打印，在 with 块内取回最终消息
            with client.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                final = stream.get_final_message()
            print()  # 流结束后换行
            return final
        else:
            return client.messages.create(**kwargs)

    def _extract_text(self, response) -> str:
        """从 SDK 响应中提取纯文本"""
        texts = []
        for block in response.content:
            if hasattr(block, 'type') and block.type == "text":
                texts.append(block.text)
            # 有些版本的 SDK 用 dict
            elif isinstance(block, dict) and block.get("type") == "text":
                texts.append(block.get("text", ""))
        return "\n".join(texts)

    def _process_tool_calls(self, response) -> list[ToolCall]:
        """处理模型发起的工具调用，返回调用记录"""
        tool_calls_this_round = []

        # 1. 把 assistant 消息加入历史
        self._messages.append({
            "role": "assistant",
            "content": response.content
        })

        # 2. 提取 tool_use blocks
        tool_use_blocks = []
        text_blocks = []

        for block in response.content:
            if hasattr(block, 'type'):
                if block.type == "tool_use":
                    tool_use_blocks.append(block)
                elif block.type == "text":
                    text_blocks.append(block)

        # 3. 执行每个工具
        tool_results_content = []
        for block in tool_use_blocks:
            name = block.name
            inp = block.input if isinstance(block.input, dict) else dict(block.input)
            tool_id = block.id

            print(f"\n  🔧 [{name}] {json.dumps(inp, ensure_ascii=False)[:100]}")

            # Hook: before_tool
            self._trigger_hook("pre_tool_execute", tool_name=name, tool_input=inp)

            # Permission check —— 用工具输入里的真实路径，而非整个 dict 的字符串
            if self._permission_manager:
                check_path = inp.get("path", "") if isinstance(inp, dict) else ""
                decision = self._permission_manager.check(check_path, name)
                if decision.allowed:
                    result = self._execute_tool(name, inp)
                elif decision.requires_confirmation:
                    approved = self._permission_manager.request_confirmation(
                        check_path, name
                    )
                    result = (
                        self._execute_tool(name, inp)
                        if approved
                        else "[用户取消操作]"
                    )
                else:
                    result = f"[权限拒绝] {decision.reason}"
            else:
                result = self._execute_tool(name, inp)

            print(f"  📋 结果: {result[:200]}")

            # Hook: after_tool
            self._trigger_hook(
                "post_tool_execute",
                tool_name=name,
                tool_input=inp,
                result=result,
            )

            tool_calls_this_round.append(ToolCall(
                name=name,
                input=inp,
                tool_use_id=tool_id,
                result=result,
            ))

            tool_results_content.append({
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": result,
            })

        # 如果有文本 + 工具调用，需要先加文本
        if text_blocks:
            # 文本已经包含在 assistant content 中
            pass

        # 4. 把 tool_result 作为 user 消息追加
        if tool_results_content:
            self._messages.append({
                "role": "user",
                "content": tool_results_content
            })

        return tool_calls_this_round

    def _execute_tool(self, name: str, inp: dict) -> str:
        """执行工具（委托给 ToolRegistry）"""
        if self._tool_registry:
            return self._tool_registry.execute(name, inp)
        return f"[错误] 没有注册工具注册中心，无法执行 '{name}'"

    def _trigger_hook(self, event: str, **kwargs):
        """触发 hook（如果 hook_system 已注入）"""
        if self._hook_system:
            self._hook_system.trigger(event, **kwargs)

    # ── 便捷方法 ────────────────────────────────────────

    def set_tool_registry(self, registry):
        """注入工具注册中心"""
        self._tool_registry = registry

    def set_permission_manager(self, pm):
        """注入权限管理器"""
        self._permission_manager = pm

    def set_hook_system(self, hooks):
        """注入钩子系统"""
        self._hook_system = hooks

    def set_tools(self, tools: list[dict]):
        """设置工具 schema 列表"""
        self._tools = tools

    def set_system_prompt(self, prompt: str):
        """动态替换 system prompt"""
        self._system_prompt = prompt

    def get_history(self) -> list[dict]:
        """获取当前对话历史"""
        return list(self._messages)

    def set_history(self, messages: list[dict]):
        """用已有的消息列表替换当前对话历史（如从 memory 恢复会话）"""
        self._messages = list(messages)

    def clear_history(self):
        """清空对话历史"""
        self._messages = []
