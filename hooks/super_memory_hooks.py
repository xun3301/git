"""
超级记忆 Hook 回调 — 将 SuperMemoryManager 连接到 AgentLoop 生命周期。

通过 HookSystem 注册，无需修改 AgentLoop 核心代码。

事件流:
  on_agent_start     → 1. 重置会话 + 清除上轮注入的经验段（#1 fix）
                        2. 生成 PlanState（独立轻量 LLM 调用）
                        3. 检索相关经验（embedding search）
                        4. 将经验注入 system prompt

  pre_tool_execute   → 5. 记录轨迹开始时间
  post_tool_execute  → 6. 记录轨迹完成 + 结果
                        7. 检测已知错误模式 → 设置恢复建议

  pre_llm_call       → 8. 注入待处理的恢复建议（改为普通 user 文本消息，#2 fix）

  on_agent_end       → 9. 同步 learned pitfalls（#8）
                       10. 门槛判定 + 对比学习（#7，后台线程异步执行）
                       11. 提炼 LearnedInsight → 存入超级记忆
                       12. 展示学习结果给用户

用法:
    from hooks.super_memory_hooks import setup_super_memory_hooks

    sm_manager = SuperMemoryManager(router, memory)
    setup_super_memory_hooks(
        hooks=hook_system,
        sm_manager=sm_manager,
        agent=agent_loop,
    )
"""

import threading
from typing import Optional

from memory.super_memory import SuperMemoryManager, match_pitfall


# 存储 agent 引用（用于注入 system prompt 和消息历史）
_agent_ref: Optional[object] = None
_system_prompt_base: str = ""
_lock = threading.Lock()


def setup_super_memory_hooks(
    hooks,
    sm_manager: SuperMemoryManager,
    agent=None,
    system_prompt_base: str = "",
):
    """
    将超级记忆的所有回调注册到 HookSystem。

    Args:
        hooks: HookSystem 实例
        sm_manager: SuperMemoryManager 实例
        agent: AgentLoop 实例（用于修改 system prompt 和消息历史）
        system_prompt_base: 原始 system prompt（拼接经验时使用）
    """
    global _agent_ref, _system_prompt_base
    _agent_ref = agent
    _system_prompt_base = system_prompt_base

    # ── on_agent_start ──────────────────────────────────
    hooks.on(
        "on_agent_start",
        lambda **kw: _on_agent_start(sm_manager, kw.get("user_message", "")),
        priority=10,
    )

    # ── 轨迹记录 ────────────────────────────────────────
    hooks.on(
        "pre_tool_execute",
        lambda **kw: sm_manager.record_step_start(
            str(kw.get("tool_name", "unknown")),
            dict(kw.get("tool_input", {})),
        ),
        priority=5,
    )

    hooks.on(
        "post_tool_execute",
        lambda **kw: _post_tool_execute(
            sm_manager,
            str(kw.get("tool_name", "unknown")),
            dict(kw.get("tool_input", {})),
            str(kw.get("result", "")),
        ),
        priority=5,
    )

    # ── 记忆提示注入（pre_llm_call）──────────────────────
    # 在第一轮 LLM 调用前提示模型有可用记忆，引导其主动调用 recall_memory
    hooks.on(
        "pre_llm_call",
        lambda **kw: _pre_llm_call_memory_hint(sm_manager, kw.get("messages", [])),
        priority=15,  # 在 recovery（priority=20）之前执行
    )

    # ── Recovery 注入（pre_llm_call）────────────────────
    hooks.on(
        "pre_llm_call",
        lambda **kw: _pre_llm_call_recovery(sm_manager, kw.get("messages", [])),
        priority=20,  # 在 logging 之前执行
    )

    # ── on_agent_end ────────────────────────────────────
    hooks.on(
        "on_agent_end",
        lambda **kw: _on_agent_end(
            sm_manager,
            str(kw.get("text", "")),
            list(kw.get("tool_calls", [])),
        ),
        priority=10,
    )

    print(f"[SuperMemory] Hook 注册完成（含 pitfall 检测 + recovery 注入）")


def _on_agent_start(sm_manager: SuperMemoryManager, user_message: str):
    """会话开始时的超级记忆处理"""
    if not user_message:
        return

    # 重置会话状态
    sm_manager.reset_session()

    # #1 fix: 无条件先恢复到 base prompt，清除上轮可能残留的经验注入
    _clear_memory_from_prompt()

    if not sm_manager.enabled:
        return

    # 1. 生成结构化计划（独立轻量 LLM 调用）
    plan = sm_manager.generate_plan(user_message)
    if plan:
        print(f"[SuperMemory] 📋 计划生成: {len(plan.subgoals)} 个子目标")
        for i, sg in enumerate(plan.subgoals, 1):
            print(f"  {i}. {sg}")
        if plan.uncertainties:
            print(f"  ⚠️ 不确定点: {', '.join(plan.uncertainties[:3])}")

    # 2. 检索相关经验 + 声明性事实（跨文件记忆）
    #    只构建简洁摘要提示，不注入完整内容到 system prompt。
    #    完整内容由 Agent 通过 recall_memory 工具主动获取（显性化记忆）。
    insights = sm_manager.retrieve_relevant(user_message)
    facts = sm_manager.retrieve_facts(user_message)
    if insights or facts:
        hint = _build_memory_hint(insights, facts)
        sm_manager.set_pending_memory_hint(hint)
        # 打印提示给控制台（用户可见），但模型看不到——它需要在 pre_llm_call 时被注入
        previews = []
        for f, _ in (facts or [])[:2]:
            previews.append(f.content[:40] + "...")
        print(f"[SuperMemory] 📥 检索到 {len(insights) + len(facts)} 条相关记忆"
              f"（将提示 Agent 主动调用 recall_memory）")
    else:
        sm_manager.set_pending_memory_hint("")


def _build_memory_hint(insights: list, facts: list) -> str:
    """构建极简记忆提示——只给数量和最简主题，引导 Agent 调用 recall_memory。"""
    total = len(insights) + len(facts)
    topics = []
    for ins, _ in (insights or [])[:2]:
        if ins.task_pattern and ins.task_pattern != "通用":
            topics.append(ins.task_pattern[:20])
    for f, _ in (facts or [])[:1]:
        topics.append(f.content[:30])
    detail = f" ({', '.join(topics)})" if topics else ""
    return f"[记忆] {total}条相关{detail}。需要时 recall_memory"


def _post_tool_execute(
    sm_manager: SuperMemoryManager,
    tool_name: str,
    tool_input: dict,
    result: str,
):
    """工具执行后：记录轨迹 + 检测已知错误模式"""
    # 5. 记录轨迹
    sm_manager.record_step_end(tool_name, tool_input, result)

    # 6. 检测已知错误模式
    pitfall = match_pitfall(tool_name, result)
    if pitfall:
        print(f"\n  ⚡ [SuperMemory] 检测到已知错误: {pitfall['cause']}")
        print(f"  💡 {pitfall['recovery']}")

        # 设置恢复建议（在 pre_llm_call 中注入到消息历史）
        if pitfall["severity"] == "high":
            sm_manager.set_pending_recovery(pitfall["recovery"])


def _pre_llm_call_recovery(sm_manager: SuperMemoryManager, messages: list):
    """
    LLM 调用前：注入待处理的恢复建议。

    #2 fix: 改为追加一条真实的 user 文本消息，而非伪造 tool_result id。
    伪造 tool_use_id="__recovery__" 的做法在 Anthropic 侧会因为找不到对应
    的 tool_use 而触发 400 错误。
    """
    hint = sm_manager.consume_pending_recovery()
    if not hint:
        return

    global _agent_ref
    if not _agent_ref:
        return

    with _lock:
        try:
            history = _agent_ref.get_history()
            if not history:
                return

            # 追加一条普通的 user 文本消息，内容是恢复建议
            # 在 Claude API 中连续两条 user 消息是合法的（中间有 tool_result 消息时）
            # 为了绝对安全，检查最后一条是否已经是 user 角色的 tool_result
            last_msg = history[-1]
            if last_msg.get("role") == "user" and isinstance(last_msg.get("content"), list):
                # 最后是 tool_result 列表，在其后追加纯文本 user 消息
                history.append({
                    "role": "user",
                    "content": f"[系统提示] {hint}",
                })
            else:
                # 最后是 assistant 消息（不应该发生，但做个 fallback）
                history.append({
                    "role": "user",
                    "content": f"[系统提示] {hint}",
                })

            _agent_ref.set_history(history)
            print(f"  ♻️ [SuperMemory] 已将恢复建议注入下一轮 LLM 调用（user 消息）")
        except Exception as e:
            print(f"[SuperMemory] 恢复建议注入失败: {e}")


def _pre_llm_call_memory_hint(sm_manager: SuperMemoryManager, messages: list):
    """
    LLM 调用前：注入记忆可用提示。

    只在第一轮调用时触发（还没有任何工具调用轨迹），
    把记忆提示追加到用户的第一条消息末尾，引导模型主动调用 recall_memory。

    与 _pre_llm_call_recovery 同样操作 messages 列表（引用传递），
    但负责不同的提示类型：memory_hint 是"可用的记忆列表"，recovery 是"出错后的修复建议"。
    """
    if not sm_manager.enabled:
        return

    hint = sm_manager.get_pending_memory_hint()
    if not hint:
        return

    # 只在本轮第一次 LLM 调用时注入（还没有任何工具调用轨迹）
    if sm_manager.trajectory:
        return

    # 找到第一条 user 消息（在 messages 列表开头），将提示追加进去
    for msg in messages:
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            msg["content"] += f"\n\n[记忆提示] {hint}"
            break

    # 消费掉，避免重复注入
    sm_manager.consume_pending_memory_hint()


def _on_agent_end(sm_manager: SuperMemoryManager, final_text: str, tool_calls: list):
    """
    会话结束时的超级记忆处理。

    #7: compare_and_learn 放到后台线程执行，不阻塞用户获取响应。
    #8: 同步 learned pitfalls 到静态匹配表。
    """
    if not sm_manager.enabled:
        return

    if not sm_manager.trajectory:
        print("[SuperMemory] 无轨迹数据，跳过学习")
        return

    # #0: 同步持久化原始轨迹（在后台线程之前，确保轨迹不丢失）
    sm_manager.save_trajectory(session_id="")

    # #8: 同步高可信 learned recovery 进 pitfall 匹配表（低开销，同步执行）
    sm_manager.sync_learned_pitfalls()

    # #7: 对比学习异步化 + 第二层：自动提取声明性事实
    def _learn_async():
        try:
            # 7a: 过程性经验学习（已有）
            insights = sm_manager.compare_and_learn(final_text)
            for insight in insights:
                sm_manager.store_insight(insight)
            if insights:
                print(f"\n{'─' * 50}")
                print(f"🧠 超级记忆 — 本轮学习总结（后台完成）")
                for i, ins in enumerate(insights, 1):
                    print(f"  💡 经验 {i}: [{ins.task_pattern}]")
                    if ins.winning_strategy:
                        print(f"     ✅ 策略: {ins.winning_strategy[:80]}")
                    if ins.pitfall:
                        print(f"     ⚠️ 陷阱: {ins.pitfall[:80]}")
                    if ins.recovery:
                        print(f"     🔧 恢复: {ins.recovery[:80]}")
                print(f"{'─' * 50}\n")

            # 7b: 第二层——自动提取声明性事实（对标 Claude Code 的后台提取器）
            if sm_manager._router:
                try:
                    extracted = _extract_facts_from_conversation(sm_manager, final_text)
                    if extracted:
                        print(f"[SuperMemory] 📌 自动提取了 {extracted} 条事实")
                except Exception as e:
                    print(f"[SuperMemory] 自动提取事实异常: {e}")
        except Exception as e:
            print(f"[SuperMemory] 后台学习异常: {e}")

    t = threading.Thread(target=_learn_async, daemon=True)
    t.start()
    print("[SuperMemory] 🔄 后台学习已启动（不阻塞响应）")


def _extract_facts_from_conversation(
    sm_manager: SuperMemoryManager,
    final_text: str,
) -> int:
    """
    第二层：从刚结束的对话中自动提取声明性事实。

    用一次轻量 LLM 调用，让模型判断"这段对话中有哪些信息以后可能有用"，
    提取为 FactMemory 存入 embedding 索引。

    对标 Claude Code 的会话后后台提取器（background extractor）。

    Returns:
        提取的事实数量
    """
    global _agent_ref
    if not _agent_ref or not sm_manager._router:
        return 0

    # 收集本轮对话摘要
    history = _agent_ref.get_history()
    if not history:
        return 0

    # 只取关键轮次（用户首条 + 最后 4 轮）
    user_msgs = [m for m in history if m.get("role") == "user"]
    summary_lines = []
    for m in user_msgs[-2:]:  # 最后 2 条用户消息
        content = m.get("content", "")
        if isinstance(content, str):
            summary_lines.append(f"用户: {content[:200]}")
    if final_text:
        summary_lines.append(f"agent 最终回复: {final_text[:300]}")

    if not summary_lines:
        return 0

    conversation_summary = "\n".join(summary_lines)
    if len(conversation_summary) < 20:
        return 0

    client = sm_manager._router.get_client()
    model_id = sm_manager._router.resolve_model_id()

    prompt = f"""你是一个信息提取助手。请从以下对话中提取**以后可能有用的声明性事实**。

规则：
- 只提取"以后能帮到"的信息：项目配置、用户偏好、环境约束、已知问题、命名约定
- 不提取琐碎的、一次性的信息（如"用户今天问了X"）
- 每条事实写成完整句子，包含足够的上下文
- 找不到有价值的信息就返回空数组

对话摘要：
{conversation_summary}

请以 JSON 格式输出（只输出 JSON，不超过 3 条）：
```json
[
  {{"content": "完整的事实句子", "tags": ["标签1", "标签2"]}},
  ...
]
```

找不出有价值的信息则返回: []"""

    try:
        response = client.messages.create(
            model=model_id,
            max_tokens=512,
            system="你是一个精确的信息提取助手。只输出 JSON 数组，不要任何解释。",
            messages=[{"role": "user", "content": prompt}],
        )

        raw = ""
        for block in response.content:
            if hasattr(block, 'type') and block.type == "text":
                raw += block.text

        # 解析 JSON
        items = _parse_fact_json(raw)
        stored = 0
        for item in items:
            # 防御性类型检查：item 必须是 dict，content 必须是字符串
            if not isinstance(item, dict):
                print(f"[SuperMemory] ⚠️ 自动提取: 跳过非 dict 项: {type(item).__name__}")
                continue
            content = item.get("content", "")
            if not isinstance(content, str):
                content = str(content)
            content = content.strip()
            if not content or len(content) <= 10:
                continue
            tags = item.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            elif not isinstance(tags, list):
                tags = []
            fid = sm_manager.store_fact(
                content=content,
                tags=tags,
                source="auto-extract",
            )
            if fid:
                stored += 1

        return stored
    except Exception as e:
        print(f"[SuperMemory] 自动提取事实失败: {e}")
        return 0


def _parse_fact_json(raw: str) -> list[dict]:
    """从 LLM 输出中提取事实 JSON 数组"""
    # 尝试多种解析方式
    json_str = raw.strip()
    if "```json" in json_str:
        start = json_str.index("```json") + 7
        end = json_str.index("```", start) if "```" in json_str[start:] else len(json_str)
        json_str = json_str[start:end].strip()
    elif "```" in json_str:
        start = json_str.index("```") + 3
        end = json_str.index("```", start) if "```" in json_str[start:] else len(json_str)
        json_str = json_str[start:end].strip()

    # 找 JSON 数组
    bracket_start = json_str.find("[")
    bracket_end = json_str.rfind("]")
    if bracket_start >= 0 and bracket_end > bracket_start:
        try:
            import json
            return json.loads(json_str[bracket_start:bracket_end + 1])
        except json.JSONDecodeError:
            pass
    return []


def _clear_memory_from_prompt():
    """
    从 agent 的 system prompt 中移除上轮注入的超级记忆段。
    #1 fix: 每次 on_agent_start 无条件调用，防止跨任务残留。
    """
    global _agent_ref, _system_prompt_base

    if not _agent_ref or not _system_prompt_base:
        return

    with _lock:
        try:
            current_prompt = getattr(_agent_ref, '_system_prompt', '')
            marker = '## 🧠 超级记忆'
            if marker in current_prompt:
                idx = current_prompt.find(marker)
                clean_prompt = current_prompt[:idx].rstrip()
                _agent_ref.set_system_prompt(clean_prompt)
        except Exception:
            pass  # 清除失败不影响主流程


def _inject_memory_to_prompt(memory_text: str):
    """将超级记忆文本追加到 agent 的 system prompt。调用前应已调用 _clear_memory_from_prompt。"""
    global _agent_ref, _system_prompt_base

    if not memory_text or not _agent_ref:
        return

    with _lock:
        try:
            current_prompt = getattr(_agent_ref, '_system_prompt', '')
            new_prompt = current_prompt + "\n" + memory_text
            _agent_ref.set_system_prompt(new_prompt)
            print(f"[SuperMemory] 📥 已将相关经验注入 system prompt")
        except Exception as e:
            print(f"[SuperMemory] 注入 system prompt 失败: {e}")
