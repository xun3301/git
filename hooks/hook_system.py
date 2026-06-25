"""
事件驱动钩子系统

在 agent 生命周期的关键节点插入自定义逻辑，无需修改核心代码。

支持的事件:
  - pre_llm_call       发送到模型之前
  - post_llm_call      收到模型回复之后
  - pre_tool_execute   工具执行之前
  - post_tool_execute  工具执行之后
  - on_iteration_start 每次循环迭代开始
  - on_iteration_end   每次循环迭代结束
  - on_agent_start     agent.run() 开始
  - on_agent_end       agent.run() 结束

用法:
    from hooks.hook_system import HookSystem
    hooks = HookSystem()
    hooks.on("post_tool_execute", lambda **kw: print(f"[LOG] {kw['tool_name']}"))

    # 注入到 AgentLoop
    agent.set_hook_system(hooks)
"""

import time
from collections import defaultdict
from typing import Any, Callable


class HookSystem:
    """
    基于回调的轻量钩子系统。

    每个事件可以有多个回调，按 priority 排序执行。
    回调签名: Callable[..., Any]，接收 **kwargs，可返回任意值。
    """

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        # event_name → [(priority, callback), ...]
        self._callbacks: dict[str, list[tuple[int, Callable]]] = defaultdict(list)

    def on(self, event: str, callback: Callable[..., Any], priority: int = 0):
        """
        注册一个事件回调。

        Args:
            event: 事件名
            callback: 回调函数，接收 **kwargs
            priority: 优先级（数字越小越先执行）
        """
        self._callbacks[event].append((priority, callback))
        self._callbacks[event].sort(key=lambda x: x[0])

    def off(self, event: str, callback: Callable):
        """移除回调"""
        if event in self._callbacks:
            self._callbacks[event] = [
                (p, cb) for p, cb in self._callbacks[event] if cb is not callback
            ]

    def trigger(self, event: str, **kwargs) -> list[Any]:
        """
        触发事件。

        Args:
            event: 事件名
            **kwargs: 传递给回调的参数

        Returns:
            所有回调的返回值列表
        """
        if not self._enabled:
            return []

        results = []
        for _, callback in self._callbacks.get(event, []):
            try:
                result = callback(**kwargs)
                results.append(result)
            except Exception as e:
                print(f"[HookSystem] 回调异常 ({event}): {e}")
        return results

    def list_events(self) -> list[str]:
        """列出所有已注册的事件"""
        return list(self._callbacks.keys())

    def event_info(self, event: str) -> str:
        """查看某事件的注册回调数"""
        count = len(self._callbacks.get(event, []))
        return f"{event}: {count} 个回调"

    def clear(self):
        """清空所有回调"""
        self._callbacks.clear()

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def __repr__(self) -> str:
        total = sum(len(v) for v in self._callbacks.values())
        return f"HookSystem(enabled={self._enabled}, {len(self._callbacks)} events, {total} callbacks)"


# ── 内置便捷钩子 ──────────────────────────────────────


def create_logging_hooks(verbose: bool = False):
    """
    创建一个预设的 logging hooks 实例。

    用法:
        hooks = create_logging_hooks(verbose=True)
        agent.set_hook_system(hooks)
    """
    hooks = HookSystem(enabled=True)

    # 记录每次 LLM 调用耗时
    _timers = {}

    hooks.on("pre_llm_call", lambda **kw: _timers.update(
        {id(kw.get("messages", [])): time.time()}
    ))

    hooks.on("post_llm_call", lambda **kw: print(
        f"  ⏱️  LLM 调用耗时: {time.time() - _timers.pop(id(kw.get('messages', [])), 0):.1f}s"
    ) if id(kw.get("messages", [])) in _timers else None
    )

    # 记录工具调用
    hooks.on("pre_tool_execute", lambda **kw: print(
        f"  🔧 即将执行: {kw.get('tool_name')}({str(kw.get('tool_input', {}))[:80]})"
    ) if verbose else None
    )

    hooks.on("post_tool_execute", lambda **kw: print(
        f"  📋 工具完成: {kw.get('tool_name')} → {str(kw.get('result', ''))[:100]}"
    ) if verbose else None
    )

    # Agent 开始/结束
    hooks.on("on_agent_start", lambda **kw: print(
        f"\n🚀 Agent 开始: {kw.get('user_message', '')[:80]}"
    ))

    hooks.on("on_agent_end", lambda **kw: print(
        f"🏁 Agent 完成: {len(kw.get('tool_calls', []))} 次工具调用"
    ))

    return hooks
