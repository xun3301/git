"""
动态 System Prompt 构建器

将 config.yaml 中的 persona + sections 组装成最终的 system prompt。
支持运行时动态添加/移除 section。

用法:
    from prompts.system_prompt import SystemPromptBuilder
    builder = SystemPromptBuilder(config)
    prompt = builder.build(include_sections=["tools_guidance", "style"])
"""

from core.config import Config


class SystemPromptBuilder:
    """
    组装 system prompt。

    system_prompt = base_persona + 你选择的 sections + 动态上下文

    设计原则: system prompt 是 agent 的"宪法"——
    - persona: 定义 agent 的身份（"你是谁"）
    - sections: 定义行为规则（"你怎么做"）
    - extra_context: 动态环境信息（"你在哪里"）
    """

    def __init__(self, config: Config):
        self._config = config
        self._sp_config = config.system_prompt_config
        self._persona = self._sp_config.get("persona", "")
        self._sections = dict(self._sp_config.get("sections", {}))
        # 用户自定义的额外 sections
        self._custom_sections: dict[str, str] = {}

    def build(
        self,
        include_sections: list[str] | None = None,
        extra_context: dict[str, str] | None = None,
    ) -> str:
        """
        构建最终的 system prompt。

        Args:
            include_sections: 要包含哪些 section（None = 全部）
            extra_context: 动态注入的上下文，如 {"cwd": "/home/user"}

        Returns:
            组装好的 system prompt 字符串
        """
        parts = [self._persona]

        # 添加指定 sections（如果未指定，则包含全部）
        if include_sections is None:
            include_sections = list(self._all_sections().keys())

        for name in include_sections:
            section = self._all_sections().get(name)
            if section:
                parts.append(f"\n## {name}\n{section}")

        # 动态上下文
        if extra_context:
            context_lines = []
            for key, value in extra_context.items():
                context_lines.append(f"- {key}: {value}")
            parts.append(
                "\n## 当前环境\n" + "\n".join(context_lines)
            )

        return "\n".join(parts)

    def add_section(self, name: str, content: str):
        """运行时添加自定义 section"""
        self._custom_sections[name] = content
        print(f"[PromptBuilder] 添加自定义 section: {name}")

    def remove_section(self, name: str):
        """运行时移除 section"""
        self._custom_sections.pop(name, None)
        self._sections.pop(name, None)

    def set_persona(self, persona: str):
        """运行时替换 persona"""
        self._persona = persona

    def _all_sections(self) -> dict[str, str]:
        """合并 config 中的 sections 和自定义 sections"""
        merged = {}
        merged.update(self._sections)
        merged.update(self._custom_sections)  # 用户自定义覆盖默认
        return merged
