"""
技能工具 — 渐进式披露的执行点。

提供 use_skill 工具：当模型判断当前任务匹配某个技能时调用它，
该技能 SKILL.md 的完整正文会作为 tool_result 返回，进入对话上下文。

这正是 Claude Code Skills「渐进式披露」的落地：
  - system prompt 里常驻的只是 name + description（轻）
  - 完整工作流（重）只在 use_skill 被调用的这一刻才载入

用法:
    from skills.skill_registry import SkillRegistry
    from skills.skill_tools import UseSkillTool

    registry = SkillRegistry("skills/library")
    tool = UseSkillTool(registry)
    tool_registry.register(tool)
"""

from tools.registry import BaseTool


class UseSkillTool(BaseTool):
    """
    加载一个技能的完整操作指令。

    模型在 system prompt 的技能列表里看到 description，判断相关后调用此工具，
    拿到完整 SKILL.md 正文，再据此执行。
    """

    name = "use_skill"
    description = (
        "加载一个专业技能的完整操作指令。当用户的任务匹配 system prompt 中列出的"
        "某个技能描述时，先调用此工具获取该技能的详细工作流，然后严格遵循它执行。"
        "不要凭记忆猜测技能内容——务必先加载。"
    )

    parameters = {
        "skill_name": {
            "type": "string",
            "description": "要加载的技能名（必须是 system prompt 技能列表中列出的名字）",
            "required": True,
        },
    }

    def __init__(self, skill_registry=None):
        """
        Args:
            skill_registry: SkillRegistry 实例（由 main.py 注入）
        """
        self._registry = skill_registry
        # 记录最近一次加载的技能，便于外部（如 allowed-tools 软约束）参考
        self.active_skill = None

    def execute(self, skill_name: str) -> str:
        if self._registry is None:
            return "[错误] 技能注册中心未初始化。"

        skill = self._registry.get(skill_name)
        if skill is None:
            available = ", ".join(self._registry.names()) or "（无）"
            return (
                f"[错误] 未找到技能 '{skill_name}'。\n"
                f"可用技能: {available}\n"
                f"请使用列表中确切的技能名。"
            )

        self.active_skill = skill

        #     组装披露内容：标题 + 元信息 + 工具引导 + 资源清单 + 完整正文
        parts = [f"=== 已加载技能: {skill.name} ==="]
        if skill.description:
            parts.append(f"用途: {skill.description}")
        if skill.allowed_tools:
            parts.append(
                f"本技能应主要使用以下工具: {', '.join(skill.allowed_tools)}"
            )
        if skill.compatibility:
            parts.append(f"环境要求: {skill.compatibility}")
        if skill.license:
            parts.append(f"许可证: {skill.license}")

        # 第 3 层：bundled 资源清单（按需使用，不自动进上下文 —— 渐进式披露的关键）
        if skill.has_resources():
            parts.append("")
            parts.append("📦 本技能附带以下资源（按需使用，不会自动加载进上下文）:")
            if skill.scripts:
                parts.append("  📜 脚本（用 run_command 执行，传下面的绝对路径）:")
                for s in skill.scripts:
                    parts.append(f"     - {skill.abs_path(s)}")
            if skill.references:
                parts.append("  📚 参考文档（需要时才用 read_file 读取，避免浪费上下文）:")
                for r in skill.references:
                    parts.append(f"     - {skill.abs_path(r)}")
            if skill.assets:
                parts.append("  🎨 静态资源:")
                for a in skill.assets:
                    parts.append(f"     - {skill.abs_path(a)}")
        elif skill.source_dir:
            parts.append(f"（技能目录: {skill.source_dir}）")

        parts.append("")
        parts.append("─" * 50)
        parts.append(skill.body)
        parts.append("─" * 50)
        parts.append("")
        parts.append("现在请严格按照以上工作流执行当前任务。")

        return "\n".join(parts)


def create_skill_tools(skill_registry) -> list[BaseTool]:
    """创建技能相关工具（目前仅 use_skill）"""
    return [UseSkillTool(skill_registry)]
