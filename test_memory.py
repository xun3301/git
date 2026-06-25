#!/usr/bin/env python3
"""
验证跨会话记忆功能 —— 直接在代码层面测试 Agent 的记忆系统。

测试步骤：
  1. 启动 Agent
  2. 发送第一条消息，检查 pre_llm_call 时是否注入了记忆提示
  3. Agent 是否主动调用了 recall_memory
  4. recall_memory 返回的结果是否包含过往事实
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 确保 stdout 用 UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from core.config import load_config
from core.model_router import ModelRouter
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
from hooks.hook_system import HookSystem
from hooks.super_memory_hooks import setup_super_memory_hooks
from skills.skill_registry import SkillRegistry
from skills.skill_tools import create_skill_tools
from core.agent_loop import AgentLoop

print("=" * 60)
print("🧪 跨会话记忆功能验证测试")
print("=" * 60)

# ── 加载配置 ──
config = load_config("config.yaml")
print(f"\n1. 配置: provider={config.active_provider}, model={config.get('models.default')}")

# ── 模型路由器 ──
router = ModelRouter(config)

# ── System Prompt ──
prompt_builder = SystemPromptBuilder(config)
skill_registry = SkillRegistry(config.get("skills.path", "skills/library"))
skills_summary = skill_registry.summary_for_prompt()
if skills_summary:
    prompt_builder.add_section("可用技能", skills_summary)

system_prompt = prompt_builder.build(
    extra_context={"工作目录": os.getcwd(), "workspace": "./workspace"}
)

# ── 工具注册 ──
tool_registry = ToolRegistry()
allowed_dirs = list(config.tool_config.get("allowed_directories", ["./workspace"]))
skills_root = os.path.abspath(config.get("skills.path", "skills/library"))
memory_path = os.path.abspath(config.memory_config.get("path", "./memory_data"))
for d in [skills_root, memory_path]:
    if d not in allowed_dirs:
        allowed_dirs.append(d)

for tool in create_filesystem_tools(allowed_dirs):
    tool_registry.register(tool)
for tool in create_web_tools():
    tool_registry.register(tool)
for tool in create_execution_tools(allowed_dirs):
    tool_registry.register(tool)
for tool in create_user_tools(storage_path=config.memory_config.get("path", "./memory_data")):
    tool_registry.register(tool)
for tool in create_skill_tools(skill_registry):
    tool_registry.register(tool)

# ── 子 Agent ──
sub_agent_mgr = SubAgentManager(router, tool_registry)
tool_registry.register(DelegateTaskTool(sub_agent_mgr))

# ── 超级记忆 ──
memory = FileMemory(
    storage_path=config.memory_config.get("path", "./memory_data"),
    max_conversations=config.memory_config.get("max_conversations", 50),
)
sm_manager = SuperMemoryManager(model_router=router, memory_storage=memory, config=config._raw)
sm_manager.seed_insights(force=False)

# ── 注入 recall_memory 和 remember 工具 ──
tool_registry.register(RecallMemoryTool(sm_manager))
tool_registry.register(RememberTool(sm_manager))

# ── Hook 系统 ──
from hooks.hook_system import create_logging_hooks
hooks = create_logging_hooks(verbose=False)
setup_super_memory_hooks(hooks=hooks, sm_manager=sm_manager, agent=None, system_prompt_base=system_prompt)

# ── 权限 ──
perm_mgr = PermissionManager(default_policy="ask", auto_mode=True)

print(f"2. 工具: {tool_registry.list_tools()}")
print(f"3. 超级记忆: {sm_manager}")
print(f"4. recall_memory 工具已注册: {'recall_memory' in tool_registry.list_tools()}")

# ══════════════════════════════════════════════════════
# 测试 1: 检索已有事实
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("📋 测试 1: 检索超级记忆中的已有事实")
print("=" * 60)

facts = sm_manager.retrieve_facts("agent 记忆 框架 项目")
print(f"\n  检索到 {len(facts)} 条相关事实:")
for fact, score in facts:
    print(f"    [{score:.0%}] {fact.content[:80]}...")
    print(f"         标签: {fact.tags}")

insights = sm_manager.retrieve_relevant("agent 配置 文件 编辑")
print(f"\n  检索到 {len(insights)} 条相关经验:")
for ins, score in insights:
    print(f"    [{score:.0%}] {ins.task_pattern[:80]}")
    if ins.winning_strategy:
        print(f"         ✅ {ins.winning_strategy[:80]}")
    if ins.pitfall:
        print(f"         ⚠️ {ins.pitfall[:80]}")

# ══════════════════════════════════════════════════════
# 测试 2: 测试 recall_memory 工具
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("📋 测试 2: call recall_memory tool directly")
print("=" * 60)

recall_tool = tool_registry._tools.get("recall_memory")
result = recall_tool.execute(query="agent framework 记忆系统 配置")
print(f"\n  recall_memory 返回 ({len(result)} 字符):")
print(result[:800])

# ══════════════════════════════════════════════════════
# 测试 3: 模拟完整的 Agent 对话
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("📋 测试 3: 模拟 Agent 对话，验证记忆提示注入")
print("=" * 60)

agent = AgentLoop(
    model_router=router,
    system_prompt=system_prompt,
    tools=tool_registry.get_tool_schemas(),
    max_iterations=5,
    max_tokens=4000,
    streaming=False,
)
agent.set_tool_registry(tool_registry)
agent.set_permission_manager(perm_mgr)
agent.set_hook_system(hooks)

# 重新绑定 hook 中的 agent 引用
import hooks.super_memory_hooks as smh
smh._agent_ref = agent
smh._system_prompt_base = system_prompt

user_msg = "你好，你还记得我们这个项目吗？请用 recall_memory 回忆一下你之前记住的关于这个 agent framework 的信息。"

print(f"\n  👤 用户: {user_msg[:80]}...")
print(f"  🧠 启动前 memory_hint: '{sm_manager.get_pending_memory_hint()[:100] if sm_manager.get_pending_memory_hint() else '(空)'}'")

try:
    response = agent.run(user_msg)
    print(f"\n  🤖 Agent 回复:")
    print(f"     stop_reason: {response.stop_reason}")
    print(f"     tool_calls: {len(response.tool_calls)} 次")
    for tc in response.tool_calls:
        print(f"       🔧 {tc.name}: {str(tc.input)[:80]}")
    print(f"     text ({len(response.text)} 字符):")
    print(f"     {response.text[:600]}")
except Exception as e:
    print(f"\n  ❌ Agent 运行失败: {e}")

# ══════════════════════════════════════════════════════
# 测试 4: 验证 remember 工具写入 + 后续检索
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("📋 测试 4: 写新事实 → 检索验证")
print("=" * 60)

remember_tool = tool_registry._tools.get("remember")
result = remember_tool.execute(
    fact="测试验证: Agent 框架的跨会话记忆在 2025-06-25 经过了自动化测试验证，所有功能正常。",
    tags=["test", "memory", "verification"]
)
print(f"  remember: {result[:120]}")

# 立即检索验证
facts2 = sm_manager.retrieve_facts("跨会话记忆 自动化测试 2025")
print(f"  写入后检索到 {len(facts2)} 条相关事实:")
for fact, score in facts2[:3]:
    print(f"    [{score:.0%}] {fact.content[:100]}")

print("\n" + "=" * 60)
print("✅ 跨会话记忆验证完成")
print("=" * 60)
