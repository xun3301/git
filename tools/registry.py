"""
工具注册中心 — 管理工具的 Schema 定义和执行逻辑。

设计:
  - BaseTool: 抽象基类，定义 name + description + input_schema + execute()
  - ToolRegistry: 注册/查找/执行工具的中央登记处

用法:
    from tools.registry import ToolRegistry, BaseTool

    class MyTool(BaseTool):
        name = "my_tool"
        description = "我的自定义工具"
        parameters = {
            "query": {"type": "string", "description": "搜索关键词"}
        }

        def execute(self, query: str) -> str:
            return f"搜索结果: ..."

    registry = ToolRegistry()
    registry.register(MyTool())
    schemas = registry.get_tool_schemas()  # 传给 API
    result = registry.execute("my_tool", {"query": "hello"})
"""

from abc import ABC, abstractmethod


class BaseTool(ABC):
    """工具抽象基类"""

    name: str = ""
    description: str = ""
    # 参数定义: {param_name: {type, description, required?}}
    parameters: dict = {}

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """执行工具，返回字符串结果"""
        ...

    def to_schema(self) -> dict:
        """转换为 Anthropic 兼容的 tool schema"""
        properties = {}
        required = []
        for pname, pdef in self.parameters.items():
            prop = {
                "type": pdef.get("type", "string"),
                "description": pdef.get("description", ""),
            }
            # 数组类型需要 items 定义
            if pdef.get("type") == "array" and "items" in pdef:
                prop["items"] = pdef["items"]
            properties[pname] = prop
            if pdef.get("required", False):
                required.append(pname)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }


class ToolRegistry:
    """工具注册中心"""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        """注册一个工具实例"""
        if not tool.name:
            raise ValueError(f"工具 {tool.__class__.__name__} 缺少 name 属性")
        self._tools[tool.name] = tool

    def unregister(self, name: str):
        """取消注册"""
        self._tools.pop(name, None)

    def get_tool_schemas(self) -> list[dict]:
        """获取所有工具的 Anthropic schema 列表（传给 API）"""
        return [t.to_schema() for t in self._tools.values()]

    def execute(self, name: str, inp: dict) -> str:
        """执行工具"""
        tool = self._tools.get(name)
        if not tool:
            return f"[错误] 未注册的工具: '{name}'。可用: {list(self._tools.keys())}"
        try:
            return tool.execute(**inp)
        except Exception as e:
            return f"[工具执行失败] {name}: {e}"

    def list_tools(self) -> list[str]:
        """列出所有已注册工具名"""
        return list(self._tools.keys())

    def __repr__(self) -> str:
        return f"ToolRegistry({len(self._tools)} tools: {self.list_tools()})"
