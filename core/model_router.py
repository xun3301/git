"""
模型路由器 — 整个框架最关键的一个模块。

负责:
  1. 根据模型 ID 找到对应的 provider
  2. 提取正确的 api_key 和 base_url
  3. 创建（并缓存）anthropic.Anthropic client

核心原理:
  DeepSeek 提供了 Anthropic 兼容的 Messages API 端点:
    https://api.deepseek.com/anthropic

  所以只需要在创建 client 时改 base_url，不需要任何其他改动。
  所有使用 client 的代码都不知道（也不需要知道）背后是哪个 provider。

用法:
    from core.model_router import ModelRouter
    router = ModelRouter(config)
    client = router.get_client()                # 默认模型
    client = router.get_client("claude-opus-4-8")  # 指定模型
"""

from dataclasses import dataclass
from typing import Optional

from anthropic import Anthropic

from .config import Config


@dataclass
class ModelInfo:
    """模型信息"""
    id: str
    provider: str
    display_name: str
    max_output_tokens: int


class ModelRouter:
    """
    模型路由器：模型 ID → provider → api_key + base_url → Anthropic client

    内部缓存: 按 (provider, base_url) 缓存 client。
    同一 provider 的多个模型共用同一个 client。
    """

    def __init__(self, config: Config):
        self._config = config
        # 缓存: (provider_name, base_url) → Anthropic client
        self._client_cache: dict[tuple, Anthropic] = {}
        # provider 配置缓存
        self._providers = config.api_config.get("providers", {})
        # 模型注册表
        self._models = self._build_model_index()

    def _build_model_index(self) -> dict[str, dict]:
        """将模型列表转为 {model_id: model_entry} 索引"""
        models_list = self._config.api_config.get("models", {}).get("available", [])
        index = {}
        for m in models_list:
            index[m["id"]] = m
        return index

    # ── 公共方法 ────────────────────────────────────────

    def get_client(self, model_id: Optional[str] = None) -> Anthropic:
        """
        获取配置好的 Anthropic client。

        Args:
            model_id: 模型 ID，为 None 时使用 config.yaml 中的 default

        Returns:
            anthropic.Anthropic 实例，base_url 已指向正确的 provider
        """
        model_id = self.resolve_model_id(model_id)
        model_entry = self._models[model_id]
        provider_name = model_entry["provider"]
        provider_cfg = self._providers[provider_name]

        api_key = provider_cfg["api_key"]
        base_url = provider_cfg["base_url"]

        # 检查缓存
        cache_key = (provider_name, base_url)
        if cache_key not in self._client_cache:
            if not api_key:
                raise ValueError(
                    f"Provider '{provider_name}' 的 API Key 未设置。\n"
                    f"请设置环境变量或在 config.yaml 中配置。\n"
                    f"或者用 CC Switch 切换 model。"
                )
            self._client_cache[cache_key] = Anthropic(
                api_key=api_key,
                base_url=base_url,
            )
            print(f"[ModelRouter] 创建新 client: {provider_name} @ {base_url}")

        return self._client_cache[cache_key]

    def resolve_model_id(self, model_id: Optional[str] = None) -> str:
        """
        解析模型 ID（如果传入 None，使用默认模型）

        Returns:
            标准化的模型 ID 字符串
        """
        if model_id is None:
            model_id = self._config.api_config.get("models", {}).get("default", "")
        if model_id not in self._models:
            available = list(self._models.keys())
            raise ValueError(
                f"未知模型 '{model_id}'。可选: {available}"
            )
        return model_id

    def get_model_info(self, model_id: Optional[str] = None) -> ModelInfo:
        """
        获取模型详细信息

        Returns:
            ModelInfo 数据类
        """
        model_id = self.resolve_model_id(model_id)
        entry = self._models[model_id]
        return ModelInfo(
            id=model_id,
            provider=entry["provider"],
            display_name=entry["display_name"],
            max_output_tokens=entry.get("max_output_tokens", 4096),
        )

    def list_available_models(self) -> list[ModelInfo]:
        """
        列出所有可用模型

        Returns:
            ModelInfo 列表
        """
        return [
            ModelInfo(
                id=m["id"],
                provider=m["provider"],
                display_name=m["display_name"],
                max_output_tokens=m.get("max_output_tokens", 4096),
            )
            for m in self._models.values()
        ]

    def switch_provider(self, provider_name: str):
        """
        动态切换 provider。需要 provider 在 config.yaml 中已配置。

        Args:
            provider_name: "deepseek" 或 "anthropic"
        """
        if provider_name not in self._providers:
            raise ValueError(
                f"未知 provider '{provider_name}'。"
                f"可用: {list(self._providers.keys())}"
            )

        # 找到该 provider 的默认模型
        default_model = None
        for mid, entry in self._models.items():
            if entry["provider"] == provider_name:
                default_model = mid
                break

        if default_model is None:
            raise ValueError(
                f"Provider '{provider_name}' 没有注册任何模型。"
                f"请在 config.yaml → api.models.available 中添加。"
            )

        # 更新默认模型
        self._config.api_config["models"]["default"] = default_model
        self._config.api_config["active_provider"] = provider_name
        print(f"[ModelRouter] 已切换到 {provider_name}，默认模型: {default_model}")

    def __repr__(self) -> str:
        return f"ModelRouter(active={self._config.active_provider}, models={len(self._models)})"
