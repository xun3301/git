"""
权限管理系统

在 agent 执行文件操作前进行安全检查。三级权限：
  ALLOW — 直接放行
  ASK   — 需要用户确认
  DENY  — 直接拒绝

规则匹配顺序:
  1. 匹配 deny 规则 → 拒绝
  2. 匹配 allow 规则 → 允许
  3. 未匹配 → 按 default_policy 处理

用法:
    from security.permissions import PermissionManager
    pm = PermissionManager(default_policy="ask")
    pm.allow("/workspace/**")
    pm.deny("/workspace/secrets/**")

    decision = pm.check("/workspace/data.csv", "read_file")
    if decision.allowed:
        ...  # 执行操作
    elif decision.requires_confirmation:
        if pm.request_confirmation("/workspace/data.csv", "read_file"):
            ...  # 用户同意
"""

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PermissionDecision:
    """权限检查结果"""
    allowed: bool                      # 是否允许
    requires_confirmation: bool        # 是否需要用户确认
    matched_rule: Optional[str] = None  # 匹配到的规则
    reason: str = ""                    # 原因说明


class PermissionManager:
    """
    路径 + 工具 权限管理器。

    path_pattern 支持:
      - 精确路径: "/workspace/config.json"
      - 通配符:   "/workspace/**"
      - 文件名:   "*.log"

    auto_mode: 开启后，读操作（read/search/list/web_*）自动放行，
              写操作（write/delete）仍需要确认。
    """

    # 视作"安全"的工具 —— auto_mode 下自动放行
    SAFE_TOOLS = {
        "read_file", "glob_search", "grep_search", "list_directory",
        "web_search", "web_fetch",
    }

    def __init__(self, default_policy: str = "ask", auto_mode: bool = True):
        """
        Args:
            default_policy: "allow" / "deny" / "ask"
            auto_mode: 是否为安全工具自动放行
        """
        if default_policy not in ("allow", "deny", "ask"):
            raise ValueError(f"无效的 default_policy: {default_policy}")
        self._default_policy = default_policy
        self._auto_mode = auto_mode
        self._allow_rules: list[str] = []
        self._deny_rules: list[str] = []

    # ── 规则管理 ───────────────────────────────────────

    def set_auto_mode(self, enabled: bool):
        """切换 auto mode"""
        self._auto_mode = enabled
        state = "开启" if enabled else "关闭"
        print(f"[PermMgr] Auto mode {state}")

    @property
    def auto_mode(self) -> bool:
        return self._auto_mode

    def allow(self, path_pattern: str):
        """添加允许规则"""
        self._allow_rules.append(path_pattern)

    def deny(self, path_pattern: str):
        """添加拒绝规则"""
        self._deny_rules.append(path_pattern)

    def clear_rules(self):
        """清空所有规则"""
        self._allow_rules.clear()
        self._deny_rules.clear()

    # ── 权限检查 ───────────────────────────────────────

    def check(self, path: str, operation: str = "read") -> PermissionDecision:
        """
        检查是否允许操作。

        Args:
            path: 要访问的路径
            operation: 操作名（如 "read_file", "write_file"）

        Returns:
            PermissionDecision
        """
        resolved = str(Path(path).resolve())

        # 1. 检查 deny 规则（优先级最高）
        for rule in self._deny_rules:
            if self._match(resolved, rule):
                return PermissionDecision(
                    allowed=False,
                    requires_confirmation=False,
                    matched_rule=rule,
                    reason=f"匹配拒绝规则: {rule}",
                )

        # 2. 检查 allow 规则
        for rule in self._allow_rules:
            if self._match(resolved, rule):
                return PermissionDecision(
                    allowed=True,
                    requires_confirmation=False,
                    matched_rule=rule,
                    reason=f"匹配允许规则: {rule}",
                )

        # 2.5 auto_mode：安全工具自动放行（不用每次都问）
        if self._auto_mode and operation in self.SAFE_TOOLS:
            return PermissionDecision(
                allowed=True,
                requires_confirmation=False,
                reason=f"Auto mode: '{operation}' 是安全工具，自动放行",
            )

        # 3. 默认策略
        if self._default_policy == "allow":
            return PermissionDecision(
                allowed=True,
                requires_confirmation=False,
                reason="默认策略: 允许",
            )
        elif self._default_policy == "deny":
            return PermissionDecision(
                allowed=False,
                requires_confirmation=False,
                reason="默认策略: 拒绝",
            )
        else:  # "ask"
            return PermissionDecision(
                allowed=False,
                requires_confirmation=True,
                reason="默认策略: 需要确认",
            )

    def request_confirmation(self, path: str, operation: str = "") -> bool:
        """向用户请求确认"""
        prompt = f"⚠️  Agent 想执行 {operation} 操作"
        if operation:
            prompt = f"⚠️  Agent 想执行 '{operation}' 操作"
        print(f"\n{prompt}")
        print(f"   路径: {path}")
        answer = input("   允许? [y/N]: ").strip().lower()
        return answer in ("y", "yes")

    # ── 内部 ───────────────────────────────────────────

    @staticmethod
    def _match(resolved_path: str, pattern: str) -> bool:
        """检查路径是否匹配规则"""
        # 尝试 fnmatch 匹配
        if fnmatch.fnmatch(resolved_path, pattern):
            return True
        # 也尝试匹配绝对路径
        resolved_rule = str(Path(pattern).resolve())
        if fnmatch.fnmatch(resolved_path, resolved_rule):
            return True
        # 检查是否是子路径（对目录规则）
        try:
            Path(resolved_path).relative_to(Path(pattern).resolve())
            return True
        except (ValueError, OSError):
            pass
        return False

    def __repr__(self) -> str:
        return (
            f"PermissionManager(policy={self._default_policy}, auto_mode={self._auto_mode}, "
            f"allow={len(self._allow_rules)}, deny={len(self._deny_rules)})"
        )
