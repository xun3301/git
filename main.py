#!/usr/bin/env python3
"""
Agent Framework — 全模块集成版

=== 10 个模块 + 13 个工具 ===
  1. core/config.py          → 配置加载
  2. core/model_router.py    → DeepSeek / Claude 模型切换
  3. core/agent_loop.py      → Agent 主循环
  4. prompts/system_prompt.py → 动态 prompt 构建
  5. tools/*                 → 12 个工具（文件/网络/命令/用户/agent）
  6. memory/file_memory.py   → 持久化记忆
  7. memory/super_memory.py  → 🆕 超级记忆（推理链+轨迹→经验）
  8. security/permissions.py → 权限管理
  9. agents/sub_agent.py     → 子 agent 委派
  10. hooks/*                → 事件钩子 + 超级记忆 hook

  P0 工具: read_file, write_file, edit_file, glob_search, grep_search,
          list_directory, web_search, web_fetch, web_fetch_batch, run_command
  P1 工具: ask_user, delegate_task
  P2 工具: todo_write

运行方式:
  cd agent_framework
  set DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxx
  python main.py

命令:
  /quit         退出
  /model NAME   切换模型
  /provider P   切换 provider (deepseek / anthropic)
  /models       列出所有可用模型
  /info         显示当前配置
  /status       查看 agent 状态
  /save         保存当前对话到 memory
  /load ID      加载之前的对话
  /sessions     列出已保存的会话
  /workspace    创建示例 workspace 供测试
  /supermem     管理超级记忆（list|forget|on|off）
"""

import os
import sys

# 确保能找到本地模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Windows GBK 终端适配：强制 stdout/stderr 使用 UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from core.config import load_config
from core.model_router import ModelRouter
from core.agent_loop import AgentLoop
from prompts.system_prompt import SystemPromptBuilder
from tools.registry import ToolRegistry
from tools.filesystem_tools import create_filesystem_tools
from tools.web_tools import create_web_tools
from tools.execution_tools import create_execution_tools
from tools.user_tools import create_user_tools
from tools.agent_tools import DelegateTaskTool
from tools.remember import RememberTool
from tools.recall_memory import RecallMemoryTool
from memory.file_memory import FileMemory
from memory.super_memory import SuperMemoryManager
from security.permissions import PermissionManager
from agents.sub_agent import SubAgentManager
from hooks.hook_system import HookSystem, create_logging_hooks
from hooks.super_memory_hooks import setup_super_memory_hooks
from skills.skill_registry import SkillRegistry
from skills.skill_tools import create_skill_tools


# ================================================================
#  Agent 工厂函数 — 组装所有模块
# ================================================================

def create_agent(config_path: str = "config.yaml"):
    """
    完整的 agent 组装流水线。

    依序创建每个模块，注入依赖，返回 ready-to-use 的 AgentLoop。
    """
    # ── 1. 配置 ─────────────────────────────────────
    config = load_config(config_path)
    print(f"[1/8] 配置加载完成: {config}")

    # ── 2. 模型路由器 ───────────────────────────────
    router = ModelRouter(config)
    print(f"[2/8] 路由器就绪: {router}")

    # ── 3. 技能注册 + System Prompt ──────────────────
    prompt_builder = SystemPromptBuilder(config)

    # 3a. 技能注册中心：扫描 SKILL.md，只把 name+description 注入 prompt（渐进式披露）
    skill_registry = SkillRegistry(config.get("skills.path", "skills/library"))
    skills_summary = skill_registry.summary_for_prompt()
    if skills_summary:
        prompt_builder.add_section("可用技能", skills_summary)

    system_prompt = prompt_builder.build(
        extra_context={
            "工作目录": os.getcwd(),
            "workspace": config.tool_config.get("allowed_directories", ["./workspace"])[0],
        },
    )
    print(f"[3/8] System prompt 已构建 ({len(system_prompt)} 字符) | "
          f"技能: {skill_registry.names()}")

    # ── 4. 工具注册中心 ─────────────────────────────
    tool_registry = ToolRegistry()
    allowed_dirs = list(config.tool_config.get("allowed_directories", ["./workspace"]))
    max_read_size = config.tool_config.get("max_read_size", 1_048_576)

    # 把技能目录纳入文件工具可访问范围，使 skill 第 3 层资源
    # （scripts/references/assets）可被 read_file 读取、被 run_command 执行。
    skills_root = os.path.abspath(config.get("skills.path", "skills/library"))
    if skills_root not in allowed_dirs:
        allowed_dirs.append(skills_root)
        print(f"  📂 技能资源目录已加入可访问范围: {skills_root}")

    # 把记忆目录也纳入文件工具可访问范围，让 Agent 能看到自己的记忆文件
    memory_path = os.path.abspath(config.memory_config.get("path", "./memory_data"))
    if memory_path not in allowed_dirs:
        allowed_dirs.append(memory_path)
        print(f"  📂 记忆数据目录已加入可访问范围: {memory_path}")

    # 文件系统工具 (6): read_file, write_file, edit_file,
    #   list_directory, glob_search, grep_search
    for tool in create_filesystem_tools(allowed_dirs, max_read_size):
        tool_registry.register(tool)

    # 网络工具 (3): web_search, web_fetch, web_fetch_batch
    for tool in create_web_tools():
        tool_registry.register(tool)

    # 命令执行工具 (1): run_command
    for tool in create_execution_tools(allowed_dirs):
        tool_registry.register(tool)

    # 用户交互工具 (2): ask_user, todo_write
    for tool in create_user_tools(
        storage_path=config.memory_config.get("path", "./memory_data")
    ):
        tool_registry.register(tool)

    # 技能工具 (1): use_skill —— 渐进式披露的执行点
    for tool in create_skill_tools(skill_registry):
        tool_registry.register(tool)

    print(f"[4/8] 工具注册完成: {tool_registry}")

    # ── 5. 权限管理器 ──────────────────────────────
    perm_config = config.permission_config
    perm_mgr = PermissionManager(
        default_policy=perm_config.get("default_policy", "ask"),
        auto_mode=perm_config.get("auto_mode", True),
    )
    for path in perm_config.get("allowed_paths", []):
        perm_mgr.allow(path)
    for path in perm_config.get("denied_paths", []):
        perm_mgr.deny(path)
    print(f"[5/8] 权限就绪: {perm_mgr}")

    # ── 6. 记忆系统 ────────────────────────────────
    mem_config = config.memory_config
    memory = FileMemory(
        storage_path=mem_config.get("path", "./memory_data"),
        max_conversations=mem_config.get("max_conversations", 50),
    )
    print(f"[6/8] 记忆系统就绪: {memory}")

    # ── 7. 子 Agent 管理器 ─────────────────────────
    sub_agent_mgr = SubAgentManager(router, tool_registry)
    # 注册子 agent 委派工具（需要 SubAgentManager 实例）
    tool_registry.register(DelegateTaskTool(sub_agent_mgr))
    print(f"[7/8] 子 Agent 管理器就绪（含 delegate_task 工具）")

    # ── 8. Hook 系统 ──────────────────────────────
    hooks = create_logging_hooks(verbose=True)
    print(f"[8/8] Hook 系统就绪: {hooks}")

    # ── 组装 Agent ─────────────────────────────────
    agent = AgentLoop(
        model_router=router,
        system_prompt=system_prompt,
        tools=tool_registry.get_tool_schemas(),
        max_iterations=config.agent_config.get("max_iterations", 25),
        max_tokens=config.agent_config.get("max_tokens", 16000),
        streaming=config.agent_config.get("streaming", False),
    )

    # 注入扩展模块
    agent.set_tool_registry(tool_registry)
    agent.set_permission_manager(perm_mgr)
    agent.set_hook_system(hooks)

    # ── 9. 超级记忆 ───────────────────────────────
    sm_manager = SuperMemoryManager(
        model_router=router,
        memory_storage=memory,
        config=config._raw,
    )
    # 播种种子经验（只在首次运行时生效）
    seeded = sm_manager.seed_insights(force=False)
    if seeded > 0:
        print(f"  🌱 已播种 {seeded} 条种子经验")
    # 将超级记忆 hook 注册到同一个 HookSystem
    setup_super_memory_hooks(
        hooks=hooks,
        sm_manager=sm_manager,
        agent=agent,
        system_prompt_base=system_prompt,
    )
    # 注册显性回忆工具（让模型主动调用 recall_memory 查看历史记忆）
    tool_registry.register(RecallMemoryTool(sm_manager))
    # 注册跨文件记忆工具（在 sm_manager 创建之后，依赖它）
    tool_registry.register(RememberTool(sm_manager))
    print(f"[9/9] 超级记忆就绪: {sm_manager}")

    print(f"\n{'=' * 60}")
    print("  ✅ Agent 全部就绪！")
    print(f"  Provider: {config.active_provider}")
    print(f"  Model:    {router.resolve_model_id()}")
    print(f"  Tools:    {tool_registry.list_tools()}")
    print(f"  Memory:   {memory}")
    print(f"  SuperMem: {sm_manager._embedding.size()} 条索引（含经验+事实）")
    print(f"  Skills:   {skill_registry.names()}")
    print("=" * 60)

    return {
        "agent": agent,
        "router": router,
        "config": config,
        "prompt_builder": prompt_builder,
        "tool_registry": tool_registry,
        "perm_mgr": perm_mgr,
        "memory": memory,
        "sub_agent_mgr": sub_agent_mgr,
        "hooks": hooks,
        "super_memory": sm_manager,
        "skill_registry": skill_registry,
    }


# ================================================================
#  交互式 CLI
# ================================================================

def print_help():
    print("""
  📋 可用命令:
    /quit           退出
    /help           显示帮助
    /model NAME     切换模型
    /models         列出所有可用模型
    /provider P     切换 provider (deepseek / anthropic)
    /info           显示当前配置
    /status         查看 agent 状态
    /tools          列出已注册的工具
    /skills         列出所有可用技能（Skills）
    /skill NAME     查看某个技能的完整指令
    /memory [list|add|recent|forget]  管理跨文件记忆（事实）
    /recent         查看最近对话记录
    /save ID        保存当前对话到 memory
    /load ID        加载之前的对话
    /sessions       列出已保存的会话
    /workspace      创建示例 workspace 供测试
    /agent TASK     委派任务给子 agent
    /plan TASK      先制定计划再执行（agent 会先输出分析）
    /automode       切换 auto mode（安全工具自动放行/询问）
    /supermem [list|forget ID|on|off]  管理超级记忆
    /trajectory [view ID]            查看历史执行轨迹
""")


def cmd_save(agent, memory, session_id: str):
    messages = agent.get_history()
    if not messages:
        print("  ⚠️ 当前对话为空，无内容可保存")
        return
    memory.save(session_id, messages)
    print(f"  ✅ 已保存会话: {session_id} ({len(messages)} 条消息)")


def cmd_load(agent, memory, session_id: str):
    if not memory.session_exists(session_id):
        print(f"  ❌ 会话 '{session_id}' 不存在")
        return
    messages = memory.load(session_id)
    # 真正把历史恢复到 agent 内存中
    agent.set_history(messages)
    # 显示摘要
    for m in messages[:4]:
        role = "🧑" if m["role"] == "user" else "🤖"
        content = m["content"]
        if isinstance(content, list):
            content = str(content)[:120]
        elif isinstance(content, str):
            content = content[:120]
        print(f"  {role} {content}")
    print(f"  ...（{len(messages)} 条消息）")
    print(f"  ✅ 完整历史已恢复到 agent 内存中（共 {len(messages)} 条）")


def cmd_agent_delegate(sub_agent_mgr, task: str):
    result = sub_agent_mgr.delegate(
        task,
        tools=["read_file", "glob_search", "grep_search", "list_directory"],
        model_id=None,  # 使用默认模型
    )
    print(f"\n  📋 子 Agent 结果:")
    print(f"  模型: {result.model_used}")
    print(f"  成功: {result.success}")
    if result.error:
        print(f"  错误: {result.error}")
    print(f"  工具调用: {result.tool_calls_made} 次")
    print(f"  输出:\n{result.output}")


def cmd_workspace(config):
    """创建示例 workspace 供测试"""
    ws = config.tool_config.get("allowed_directories", ["./workspace"])[0]
    os.makedirs(ws, exist_ok=True)

    # 创建示例文件
    files = {
        "hello.py": '#!/usr/bin/env python3\n"""Hello World 示例"""\n\ndef greet(name="世界"):\n    return f"你好, {name}!"\n\nif __name__ == "__main__":\n    print(greet())\n',
        "config.json": '{\n  "app_name": "示例应用",\n  "version": "1.0.0",\n  "debug": false\n}',
        "notes.txt": "这是一个测试笔记文件。\n\n今天学习了 agent 开发。\nAgent 的核心是 '感知 → 思考 → 行动 → 观察' 循环。\n",
        "data/sample.csv": "姓名,年龄,城市\n张三,25,北京\n李四,30,上海\n王五,28,深圳\n",
    }

    for fname, content in files.items():
        fpath = os.path.join(ws, fname)
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  ✅ 创建: {fpath}")

    print(f"\n  📁 workspace 已准备就绪: {os.path.abspath(ws)}")
    print(f"  试试: 帮我读取 hello.py 的内容")


def cmd_plan(agent, task: str):
    """先制定计划再执行"""
    plan_instruction = (
        "# 重要指令：计划模式\n\n"
        "用户希望你**先制定一个详细的步骤计划**，而不是立即执行。\n"
        "请分析任务，输出结构化的 plan（分步骤、说明每步要用什么工具、预期结果），"
        "但**不要调用任何工具**。\n"
        "在计划末尾询问用户：'是否按此计划执行？'\n\n"
        f"用户任务：{task}"
    )

    # 临时禁用工具，强制模型只输出思考
    original_tools = agent._tools
    agent.set_tools([])

    print("\n  📋 [计划模式] 正在分析任务...\n")
    response = agent.run(plan_instruction)

    # 恢复工具
    agent.set_tools(original_tools)

    # 如果流式没打出来，补打
    if response.text and not response.streamed:
        print(f"\n{response.text}")

    print(f"\n  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  📋 如同意计划，回复 '执行' 即可")
    print(f"  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


# ================================================================
#  主函数
# ================================================================

def main():
    print("\n  ╔══════════════════════════════════════════════════╗")
    print("  ║       🤖 Agent Framework v1.0 — 全模块集成版     ║")
    print("  ╚══════════════════════════════════════════════════╝\n")

    # 组装 agent
    ctx = create_agent("config.yaml")

    agent = ctx["agent"]
    router = ctx["router"]
    memory = ctx["memory"]
    sub_agent_mgr = ctx["sub_agent_mgr"]
    hooks = ctx["hooks"]
    super_memory = ctx["super_memory"]

    current_model = router.resolve_model_id()

    # 交互循环
    while True:
        try:
            user_input = input("\n🧑 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见！")
            break

        if not user_input:
            continue

        # ── 内置命令 ────────────────────────────────
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "/quit":
                print("👋 再见！")
                break

            elif cmd == "/help":
                print_help()

            elif cmd == "/model" and arg:
                try:
                    router.resolve_model_id(arg)
                    current_model = arg
                    print(f"  ✅ 已切换到模型: {arg}")
                except ValueError as e:
                    print(f"  ❌ {e}")

            elif cmd == "/models":
                print("  📋 可用模型:")
                for m in router.list_available_models():
                    marker = " ← 当前" if m.id == router.resolve_model_id() else ""
                    print(f"      {m.display_name} ({m.id}) [{m.provider}]{marker}")

            elif cmd == "/provider" and arg:
                try:
                    router.switch_provider(arg)
                    current_model = router.resolve_model_id()
                    # 重建 agent（因为模型变了）
                    new_prompt = ctx["prompt_builder"].build()
                    agent.set_system_prompt(new_prompt)
                except ValueError as e:
                    print(f"  ❌ {e}")

            elif cmd == "/info":
                print(f"  🧠 当前模型: {current_model}")
                print(f"  🏢 Provider: {router._config.active_provider}")
                print(f"  🔧 Tools:    {ctx['tool_registry'].list_tools()}")
                print(f"  🎯 Skills:   {ctx['skill_registry'].names()}")
                print(f"  🛡️  Perms:    {ctx['perm_mgr']}")
                print(f"  💾 Memory:   {ctx['memory']}")
                print(f"  🧠 SuperMem: {ctx['super_memory']}")
                print(f"  🪝  Hooks:    {hooks}")

            elif cmd == "/tools":
                print("  🔧 已注册工具:")
                for name in ctx["tool_registry"].list_tools():
                    print(f"      - {name}")

            elif cmd == "/skills":
                skills = ctx["skill_registry"].list_skills()
                if not skills:
                    print("  📭 暂无技能（在 skills/library/ 下创建 <name>/SKILL.md 即可添加）")
                else:
                    print(f"  🎯 可用技能（{len(skills)} 个）:")
                    for sk in skills:
                        print(f"      - {sk.name}: {sk.description[:70]}")
                        if sk.allowed_tools:
                            print(f"          工具: {', '.join(sk.allowed_tools)}")
                    print(f"  💡 用 /skill NAME 查看完整指令；对话中 agent 会自动调用 use_skill 加载")

            elif cmd == "/skill" and arg:
                sk = ctx["skill_registry"].get(arg)
                if sk is None:
                    print(f"  ❌ 未找到技能 '{arg}'。可用: {ctx['skill_registry'].names()}")
                else:
                    print(f"\n  🎯 技能: {sk.name}")
                    print(f"  📝 描述: {sk.description}")
                    if sk.allowed_tools:
                        print(f"  🔧 建议工具: {', '.join(sk.allowed_tools)}")
                    if sk.license:
                        print(f"  📜 许可证: {sk.license}")
                    if sk.compatibility:
                        print(f"  🧩 环境要求: {sk.compatibility}")
                    if sk.metadata:
                        print(f"  🏷️  元数据: {sk.metadata}")
                    print(f"  📂 目录: {sk.source_dir}")
                    if sk.has_resources():
                        print(f"  📦 附带资源:")
                        for s in sk.scripts:
                            print(f"      📜 {s}")
                        for r in sk.references:
                            print(f"      📚 {r}")
                        for a in sk.assets:
                            print(f"      🎨 {a}")
                    print(f"\n{'─' * 50}")
                    print(sk.body)
                    print(f"{'─' * 50}")

            elif cmd == "/save" and arg:
                cmd_save(agent, memory, arg)

            elif cmd == "/load" and arg:
                cmd_load(agent, memory, arg)

            elif cmd == "/sessions":
                sessions = memory.list_sessions(limit=10)
                if not sessions:
                    print("  📭 没有已保存的会话")
                else:
                    print("  💾 已保存的会话:")
                    for s in sessions:
                        print(f"      [{s.session_id}] {s.turn_count}轮 "
                              f"| {s.updated_at[:16]} "
                              f"| {s.preview[:40]}")

            elif cmd == "/workspace":
                cmd_workspace(ctx["config"])

            elif cmd == "/agent" and arg:
                cmd_agent_delegate(sub_agent_mgr, arg)

            elif cmd == "/automode":
                new_state = not ctx["perm_mgr"].auto_mode
                ctx["perm_mgr"].set_auto_mode(new_state)
                state_str = "ON (安全工具自动放行)" if new_state else "OFF (所有工具均询问)"
                print(f"  🤖 Auto mode: {state_str}")

            elif cmd == "/plan" and arg:
                cmd_plan(agent, arg)

            elif cmd == "/status":
                history = agent.get_history()
                sm = ctx["super_memory"]
                print(f"  📊 当前对话: {len(history)} 条消息")
                print(f"  🧠 模型: {current_model}")
                print(f"  🔧 注册工具数: {len(ctx['tool_registry'].list_tools())}")
                fact_count = len(list(sm._facts_path.glob("fact_*.json")))
                print(f"  💡 超级记忆: {sm._embedding.size()} 条索引"
                      f"（{fact_count} 事实 + {sm._embedding.size() - fact_count} 经验）")
                if sm.current_plan:
                    print(f"     📋 当前计划: {len(sm.current_plan.subgoals)} 个子目标")
                if sm.trajectory:
                    traj_count = len(list(sm._trajectories_path.glob("*.json")))
                print(f"     📍 已记录: {len(sm.trajectory)} 个步骤（当前会话）")
                print(f"     📍 历史轨迹: {traj_count} 条（持久化）")

            elif cmd == "/supermem":
                sm = ctx["super_memory"]
                if not arg:
                    print(f"  🧠 超级记忆状态:")
                    print(f"     状态: {'🟢 启用' if sm.enabled else '🔴 关闭'}")
                    print(f"     历史经验: {sm._embedding.size()} 条")
                    print(f"     存储路径: {sm._insights_path}")
                    print(f"  💡 子命令:")
                    print(f"     /supermem list      — 列出最近经验")
                    print(f"     /supermem forget ID — 删除某条经验")
                    print(f"     /supermem on        — 启用自动学习")
                    print(f"     /supermem off       — 关闭自动学习")
                elif arg == "on":
                    sm.set_enabled(True)
                    print("  🟢 超级记忆已启用")
                elif arg == "off":
                    sm.set_enabled(False)
                    print("  🔴 超级记忆已关闭")
                elif arg == "list":
                    files = sorted(
                        sm._insights_path.glob("insight_*.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if not files:
                        print("  📭 暂无超级记忆")
                    else:
                        print(f"  🧠 最近经验（共 {len(files)} 条）:")
                        for fp in files[:10]:
                            data = sm._read_json(fp)
                            print(f"      [{fp.stem}] {data.get('task_pattern', '?')[:50]}")
                            print(f"         tags: {data.get('tags', [])}")
                            print(f"         created: {data.get('created_at', '?')[:16]}")
                elif arg.startswith("forget "):
                    insight_id = arg.split(maxsplit=1)[1].strip()
                    fp = sm._insights_path / f"{insight_id}.json"
                    sm._embedding.remove_insight(insight_id)
                    if fp.exists():
                        fp.unlink()
                    sm._save_index()
                    print(f"  🗑️ 已删除经验: {insight_id}")
                else:
                    print(f"  ❓ 未知子命令: {arg}。可用: list, forget ID, on, off")

            # ── /trajectory — 查看历史执行轨迹 ──────────────
            elif cmd == "/trajectory":
                sm = ctx["super_memory"]
                if not arg:
                    trajs = sm.list_trajectories(limit=10)
                    if not trajs:
                        print("  📭 暂无历史轨迹")
                    else:
                        print(f"  📍 最近执行轨迹（共 {len(trajs)} 条）:")
                        for t in trajs:
                            failed = f" ❌{t['failed_steps']}失败" if t['failed_steps'] else ""
                            subgoals = t.get('subgoals', [])
                            preview = subgoals[0][:40] if subgoals else "(无计划)"
                            print(f"      [{t['trajectory_id']}] {t['total_steps']}步{failed}"
                                  f" | {t['created_at'][:16]} | {preview}")
                    print(f"  💡 /trajectory view ID — 查看某条轨迹的完整内容")
                elif arg.startswith("view "):
                    tid = arg.split(maxsplit=1)[1].strip()
                    data = sm.load_trajectory(tid)
                    if data is None:
                        print(f"  ❌ 未找到轨迹: {tid}")
                    else:
                        plan = data.get("plan", {})
                        print(f"\n  📍 轨迹: {data['trajectory_id']}")
                        print(f"  🕐 时间: {data['created_at']}")
                        if plan.get("subgoals"):
                            print(f"  📋 计划:")
                            for sg in plan["subgoals"]:
                                print(f"      - {sg}")
                        print(f"\n  📜 执行步骤 ({data['total_steps']} 步, "
                              f"{data['failed_steps']} 失败):")
                        for i, s in enumerate(data.get("steps", []), 1):
                            status_icon = "✅" if s["success"] else "❌"
                            inp = str(s.get("tool_input", {}))[:80]
                            res = str(s.get("result_preview", ""))[:100]
                            print(f"  {status_icon} [{i}] {s['tool_name']}")
                            print(f"      输入: {inp}")
                            print(f"      结果: {res}")
                            if s.get("duration_ms"):
                                print(f"      耗时: {s['duration_ms']}ms")
                else:
                    print(f"  ❓ 未知子命令: {arg}。可用: (无参数), view ID")

            # ── /memory — 跨文件事实记忆管理 ──────────────
            elif cmd == "/memory":
                sm = ctx["super_memory"]
                if not arg:
                    fact_files = sorted(
                        sm._facts_path.glob("fact_*.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    total = len(fact_files)
                    print(f"  📌 跨文件记忆（FactMemory）")
                    print(f"     总数: {total} 条")
                    print(f"     存储路径: {sm._facts_path}")
                    print(f"  💡 子命令:")
                    print(f"     /memory list       — 列出最近事实（最近 10 条）")
                    print(f"     /memory recent     — 最近对话相关的记忆")
                    print(f"     /memory add <事实> — 手动添加一条事实")
                    print(f"     /memory forget ID  — 删除某条事实")
                elif arg == "list":
                    fact_files = sorted(
                        sm._facts_path.glob("fact_*.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if not fact_files:
                        print("  📭 暂无跨文件记忆")
                    else:
                        print(f"  📌 跨文件记忆（共 {len(fact_files)} 条，最近 10 条）:")
                        for fp in fact_files[:10]:
                            data = sm._read_json(fp)
                            tags = data.get("tags", [])
                            tags_str = f" [{', '.join(tags)}]" if tags else ""
                            print(f"  [{fp.stem}] {data.get('content', '?')[:80]}")
                            print(f"     source: {data.get('source', '?')} | "
                                  f"recalled: {data.get('times_recalled', 0)}x | "
                                  f"{data.get('created_at','?')[:16]}{tags_str}")
                elif arg == "recent":
                    # 最近会话中存储的事实
                    recent_ids = sm._session_fact_ids[-10:]
                    if not recent_ids:
                        # fallback: 按时间取最近 5 条
                        fact_files = sorted(
                            sm._facts_path.glob("fact_*.json"),
                            key=lambda p: p.stat().st_mtime,
                            reverse=True,
                        )
                        if not fact_files:
                            print("  📭 暂无跨文件记忆")
                        else:
                            print(f"  📌 最近存储的事实（最近 5 条）:")
                            for fp in fact_files[:5]:
                                data = sm._read_json(fp)
                                print(f"  [{fp.stem}] {data.get('content', '')[:80]}")
                                print(f"     {data.get('created_at','')[:16]}")
                    else:
                        print(f"  📌 本轮会话存储的事实（{len(recent_ids)} 条）:")
                        for fid in recent_ids:
                            fp = sm._facts_path / f"{fid}.json"
                            if fp.exists():
                                data = sm._read_json(fp)
                                print(f"  [{fid}] {data.get('content', '')[:80]}")
                elif arg.startswith("add "):
                    fact_text = arg[4:].strip()
                    if not fact_text:
                        print("  ❌ 请提供要记住的内容，如 /memory add 项目用 pytest 运行测试")
                    else:
                        fid = sm.store_fact(
                            content=fact_text,
                            tags=[],
                            source="user",
                        )
                        if fid:
                            print(f"  ✅ 已记住: {fact_text[:80]}")
                            print(f"     ID: {fid}")
                        else:
                            print("  ⚠️ 超级记忆已禁用，未存储")
                elif arg.startswith("forget "):
                    fact_id = arg[8:].strip()
                    fp = sm._facts_path / f"{fact_id}.json"
                    sm._embedding.remove_insight(fact_id)
                    if fp.exists():
                        fp.unlink()
                    sm._save_index()
                    print(f"  🗑️ 已删除: {fact_id}")
                else:
                    print(f"  ❓ 未知子命令: {arg}")
                    print(f"     可用: list, recent, add <事实>, forget <ID>")

            # ── /recent — 查看最近对话记录 ─────────────────
            elif cmd == "/recent":
                history = agent.get_history()
                if not history:
                    print("  📭 当前无对话记录")
                else:
                    # 显示最近 5 轮
                    recent = history[-10:]  # 5 轮 = 10 条消息（user+assistant）
                    print(f"  📋 最近对话记录（共 {len(history)} 条消息）:")
                    for m in recent:
                        role_icon = "🧑" if m["role"] == "user" else "🤖"
                        content = m.get("content", "")
                        if isinstance(content, list):
                            # 工具调用/结果 — 提取摘要
                            parts = []
                            for item in content[-3:]:  # 最多 3 条
                                if isinstance(item, dict):
                                    if item.get("type") == "tool_use":
                                        parts.append(f"[tool:{item.get('name','?')}]")
                                    elif item.get("type") == "tool_result":
                                        parts.append(f"[result:{str(item.get('content',''))[:40]}]")
                                    elif item.get("type") == "text":
                                        parts.append(str(item.get("text", ""))[:60])
                            content = " ".join(parts) if parts else "[复合内容]"
                        elif isinstance(content, str):
                            content = content[:120]
                        print(f"  {role_icon} {content}")
                    print(f"\n  💡 提示:")
                    print(f"     用 /save <ID> 保存对话 | /sessions 查看已保存的会话")

            else:
                print(f"  ❓ 未知命令: {cmd}。输入 /help 查看帮助。")
            continue

        # ── 普通对话 ────────────────────────────────
        response = agent.run(user_input, model_id=current_model)
        # 流式模式下文本已经实时打印过，避免重复输出
        if response.streamed:
            print()
        else:
            print(f"\n🤖 {response.text}")


if __name__ == "__main__":
    main()
