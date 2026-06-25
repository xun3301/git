"""
技能注册中心 — 扫描、解析、管理 Skills。

设计对标 Claude Code 的 Skills 系统，核心是**渐进式披露**：
  - 启动时只加载每个 skill 的 name + description（轻量，常驻 system prompt）
  - 完整的操作指令（SKILL.md 正文）只在模型调用 use_skill 工具时才载入上下文

一个 skill = 一个目录 + 一个 SKILL.md：

    skills/library/code-review/
      SKILL.md          ← 必需：frontmatter + 正文工作流
      （可选的脚本/模板/参考文档）

SKILL.md 格式（YAML frontmatter + Markdown 正文）:

    ---
    name: code-review
    description: 审查代码改动，查找 bug 与质量问题。当用户要求 review 代码、检查 diff 时使用。
    allowed-tools: read_file, grep_search, glob_search
    ---

    # 代码审查工作流
    1. ...
    2. ...

用法:
    from skills.skill_registry import SkillRegistry
    registry = SkillRegistry("skills/library")
    print(registry.summary_for_prompt())   # 注入 system prompt 的摘要
    skill = registry.get("code-review")     # 取完整正文
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


# ================================================================
#  数据结构
# ================================================================


@dataclass
class Skill:
    """单个技能的完整定义（对齐 Anthropic Agent Skills 官方规范）"""

    name: str
    """技能名（kebab-case，≤64 字符），也是 use_skill 的调用键"""

    description: str
    """简短描述（≤1024 字符）——必须写清「做什么」+「何时使用」，模型据此决定是否调用"""

    body: str = ""
    """SKILL.md 正文：完整的操作指令/工作流（渐进式披露的第 2 层）"""

    allowed_tools: list[str] = field(default_factory=list)
    """建议主要使用的工具白名单（frontmatter allowed-tools，官方实验性字段，软引导）"""

    source_dir: str = ""
    """技能所在目录的绝对路径（用于引用同目录下的脚本/资源）"""

    # ── 官方可选 frontmatter 字段 ─────────────────────
    license: str = ""
    """许可证名称，或对 bundled license 文件的引用"""

    compatibility: str = ""
    """环境要求声明（≤500 字符）：目标产品、系统依赖、网络访问等"""

    metadata: dict = field(default_factory=dict)
    """任意自定义元数据键值对"""

    # ── 第 3 层：bundled 资源（相对 source_dir 的路径）──
    scripts: list[str] = field(default_factory=list)
    """scripts/ 下的可执行脚本（用 run_command 调用，不进 context）"""

    references: list[str] = field(default_factory=list)
    """references/ 下的参考文档（用 read_file 按需读取）"""

    assets: list[str] = field(default_factory=list)
    """assets/ 下的静态资源（模板/图片等）"""

    def summary_line(self) -> str:
        """用于 system prompt 列表的一行摘要"""
        return f"- **{self.name}**: {self.description}"

    def has_resources(self) -> bool:
        return bool(self.scripts or self.references or self.assets)

    def abs_path(self, rel: str) -> str:
        """把相对 source_dir 的资源路径拼成绝对路径（统一正斜杠）"""
        from pathlib import Path as _P
        return str(_P(self.source_dir) / rel).replace("\\", "/")


# ================================================================
#  SKILL.md 解析
# ================================================================


def parse_skill_md(text: str) -> tuple[dict, str]:
    """
    将 SKILL.md 拆分为 (frontmatter dict, body str)。

    期望格式:
        ---
        <yaml frontmatter>
        ---
        <markdown body>

    若没有合法 frontmatter，则整体作为 body 返回，meta 为空。
    """
    stripped = text.lstrip()
    if stripped.startswith("---"):
        # 用 maxsplit=2 切出 ['', yaml, body]，正文里的 '---' 不受影响
        parts = stripped.split("---", 2)
        if len(parts) >= 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                meta = {}
            if not isinstance(meta, dict):
                meta = {}
            return meta, parts[2].strip()
    return {}, text.strip()


def _normalize_tools(value) -> list[str]:
    """allowed-tools 可能是 'a, b' 字符串或 [a, b] 列表，统一成 list[str]"""
    if not value:
        return []
    if isinstance(value, str):
        return [t.strip() for t in value.replace(",", " ").split() if t.strip()]
    if isinstance(value, list):
        return [str(t).strip() for t in value if str(t).strip()]
    return []


# ================================================================
#  注册中心
# ================================================================


class SkillRegistry:
    """
    技能注册中心：扫描 skills 目录，解析每个 SKILL.md，提供查询接口。

    类比 ToolRegistry，但管理的是「指令包」而非可执行工具。
    """

    def __init__(self, skills_dir: str = "skills/library"):
        self._dir = Path(skills_dir)
        self._skills: dict[str, Skill] = {}
        self._load_all()

    # ── 加载 ────────────────────────────────────────────

    def _load_all(self):
        """扫描 skills 目录下每个含 SKILL.md 的子目录"""
        if not self._dir.exists():
            print(f"[Skills] 目录不存在: {self._dir.resolve()}（暂无技能）")
            return

        for sub in sorted(self._dir.iterdir()):
            if not sub.is_dir():
                continue
            md_path = sub / "SKILL.md"
            if md_path.exists():
                try:
                    self._load_one(md_path, sub)
                except Exception as e:
                    print(f"[Skills] ⚠️ 加载技能失败 {sub.name}: {e}")

    def _load_one(self, md_path: Path, source_dir: Path):
        """解析单个 SKILL.md 并注册"""
        text = md_path.read_text(encoding="utf-8")
        meta, body = parse_skill_md(text)
        source_dir = source_dir.resolve()  # 绝对路径，供资源引用

        # name 优先用 frontmatter，缺省回退到目录名
        name = (meta.get("name") or source_dir.name).strip()
        description = (meta.get("description") or "").strip()
        allowed_tools = _normalize_tools(meta.get("allowed-tools"))

        # 官方可选字段
        license_ = str(meta.get("license", "") or "").strip()
        compatibility = str(meta.get("compatibility", "") or "").strip()
        metadata = meta.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}

        # 轻量校验（仅警告，不阻断）
        if not description:
            print(f"[Skills] ⚠️ 技能 '{name}' 缺少 description，模型将无法判断何时使用它")
        elif len(description) > 1024:
            print(f"[Skills] ⚠️ 技能 '{name}' 的 description 超过 1024 字符（官方上限）")
        if len(name) > 64:
            print(f"[Skills] ⚠️ 技能 '{name}' 的 name 超过 64 字符（官方上限）")

        # 第 3 层：扫描 bundled 资源目录
        scripts = self._scan_resource_dir(source_dir, "scripts")
        references = self._scan_resource_dir(source_dir, "references")
        assets = self._scan_resource_dir(source_dir, "assets")

        self._skills[name] = Skill(
            name=name,
            description=description,
            body=body,
            allowed_tools=allowed_tools,
            source_dir=str(source_dir),
            license=license_,
            compatibility=compatibility,
            metadata=metadata,
            scripts=scripts,
            references=references,
            assets=assets,
        )

    @staticmethod
    def _scan_resource_dir(source_dir: Path, sub: str) -> list[str]:
        """
        递归扫描 source_dir/<sub> 下的文件，返回相对 source_dir 的路径列表。

        用于发现 scripts/ references/ assets/ 三类 bundled 资源。
        """
        d = source_dir / sub
        if not d.is_dir():
            return []
        out = []
        for f in sorted(d.rglob("*")):
            if f.is_file():
                rel = f.relative_to(source_dir)
                out.append(str(rel).replace("\\", "/"))  # 统一正斜杠
        return out

    def reload(self):
        """重新扫描目录（运行时热更新）"""
        self._skills.clear()
        self._load_all()

    # ── 查询 ────────────────────────────────────────────

    def get(self, name: str) -> Skill | None:
        """按名取完整技能（含正文）"""
        return self._skills.get(name)

    def list_skills(self) -> list[Skill]:
        """列出全部技能"""
        return list(self._skills.values())

    def names(self) -> list[str]:
        return list(self._skills.keys())

    def summary_for_prompt(self) -> str:
        """
        生成注入 system prompt 的技能摘要（渐进式披露的「轻」部分）。

        只含 name + description + 调用说明，不含正文，控制 token 占用。
        """
        if not self._skills:
            return ""

        lines = [
            "你拥有以下**专业技能（Skills）**。每个技能是一套经过验证的操作流程。",
            "当用户的任务匹配某个技能的描述时，**先调用 `use_skill` 工具加载它的完整指令**，",
            "再严格按照加载出的工作流执行。不要凭记忆猜测技能内容。",
            "",
        ]
        for skill in self._skills.values():
            lines.append(skill.summary_line())
        lines.append("")
        lines.append('调用方式示例：use_skill(skill_name="' + next(iter(self._skills)) + '")')
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"SkillRegistry({len(self._skills)} skills: {self.names()})"
