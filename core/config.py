"""
配置加载器 — 读取 config.yaml，解析环境变量占位符。

用法:
    from core.config import load_config
    config = load_config("config.yaml")
    print(config.active_provider)    # "deepseek"
    print(config.api_config)         # 完整的 api 配置 dict
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """
    加载并解析 config.yaml，提供属性式访问。

    环境变量替换: "${DEEPSEEK_API_KEY}" → os.environ["DEEPSEEK_API_KEY"]
    如果环境变量不存在，保留原占位符并打印警告。
    """

    def __init__(self, config_path: str = "config.yaml"):
        self._config_path = Path(config_path)
        self._raw = self._load_yaml()
        self._resolve_env_vars(self._raw)

    # ── 文件加载 ───────────────────────────────────────

    def _load_yaml(self) -> dict:
        if not self._config_path.exists():
            raise FileNotFoundError(
                f"配置文件不存在: {self._config_path.resolve()}\n"
                f"请确保在 agent_framework/ 目录下运行，或创建 config.yaml"
            )
        with open(self._config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    # ── 环境变量解析 ───────────────────────────────────

    _ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")

    def _resolve_env_vars(self, obj: Any) -> Any:
        """递归遍历配置，替换所有 ${VAR} 占位符"""
        if isinstance(obj, dict):
            for key, value in obj.items():
                obj[key] = self._resolve_env_vars(value)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                obj[i] = self._resolve_env_vars(item)
        elif isinstance(obj, str):
            match = self._ENV_VAR_RE.fullmatch(obj)
            if match:
                var_name = match.group(1)
                resolved = os.environ.get(var_name)
                if resolved is None:
                    print(f"[WARN] 环境变量 {var_name} 未设置，使用空字符串")
                    return ""
                return resolved
            # 部分替换（字符串中包含 ${VAR} 但不完全是）
            def replacer(m):
                vn = m.group(1)
                return os.environ.get(vn, f"${{{vn}}}")
            return self._ENV_VAR_RE.sub(replacer, obj)
        return obj

    # ── 便捷访问属性 ───────────────────────────────────

    @property
    def api_config(self) -> dict:
        """完整的 api 配置"""
        return self._raw.get("api", {})

    @property
    def active_provider(self) -> str:
        """当前启用的 provider 名称，如 'deepseek'"""
        return self.api_config.get("active_provider", "anthropic")

    @property
    def agent_config(self) -> dict:
        """agent 行为配置"""
        return self._raw.get("agent", {})

    @property
    def system_prompt_config(self) -> dict:
        """system prompt 配置"""
        return self._raw.get("system_prompt", {})

    @property
    def memory_config(self) -> dict:
        """memory 配置"""
        return self._raw.get("memory", {})

    @property
    def tool_config(self) -> dict:
        """工具配置"""
        return self._raw.get("tools", {})

    @property
    def permission_config(self) -> dict:
        """权限配置"""
        return self._raw.get("permissions", {})

    @property
    def hook_config(self) -> dict:
        """hook 配置"""
        return self._raw.get("hooks", {})

    # ── 原始访问 ───────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """按点号路径获取值，如 config.get('agent.max_iterations')"""
        keys = key.split(".")
        current = self._raw
        for k in keys:
            if isinstance(current, dict):
                current = current.get(k)
            else:
                return default
            if current is None:
                return default
        return current

    def __repr__(self) -> str:
        return f"Config({self._config_path.name}, provider={self.active_provider})"


def load_config(path: str = "config.yaml") -> Config:
    """便捷函数：加载配置"""
    return Config(path)
