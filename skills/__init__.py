"""
Skills 模块 — 对标 Claude Code 的技能系统。

核心：渐进式披露（progressive disclosure）
  - SkillRegistry 扫描 skills/library/ 下的 SKILL.md，只把 name+description 注入 prompt
  - use_skill 工具按需载入完整工作流正文

导出:
    SkillRegistry  — 扫描/解析/查询技能
    Skill          — 单个技能的数据结构
    UseSkillTool   — 渐进式披露的执行工具
    create_skill_tools — 工厂函数
"""

from .skill_registry import SkillRegistry, Skill, parse_skill_md
from .skill_tools import UseSkillTool, create_skill_tools

__all__ = [
    "SkillRegistry",
    "Skill",
    "parse_skill_md",
    "UseSkillTool",
    "create_skill_tools",
]
