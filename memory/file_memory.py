"""
文件持久化记忆系统

跨会话保留 agent 的记忆。每个会话一个 JSON 文件，存储在 memory_data/ 目录下。

设计:
- 一个会话 (session_id) → 一个 JSON 文件
- 存储完整的 messages 列表（可在后续会话中恢复对话）
- 自动管理文件数量上限

用法:
    from memory.file_memory import FileMemory
    memory = FileMemory("./memory_data")
    memory.save("session_001", messages)
    history = memory.load("session_001")
"""

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class ConversationSummary:
    """会话摘要（不包含完整内容，只含元信息）"""
    session_id: str
    created_at: str
    updated_at: str
    turn_count: int
    preview: str  # 首条用户消息的前 100 字符


class FileMemory:
    """
    基于 JSON 文件的持久化记忆。

    存储格式 (memory_data/<session_id>.json):
    {
      "session_id": "abc123",
      "created_at": "2026-06-23T10:00:00",
      "updated_at": "2026-06-23T10:05:00",
      "messages": [...]
    }
    """

    def __init__(
        self,
        storage_path: str = "./memory_data",
        max_conversations: int = 50,
    ):
        self._path = Path(storage_path)
        self._max_conversations = max_conversations
        self._path.mkdir(parents=True, exist_ok=True)

    # ── CRUD ───────────────────────────────────────────

    def save(self, session_id: str, messages: list[dict]):
        """保存（或更新）一个会话"""
        filepath = self._filepath(session_id)
        existing = {}
        if filepath.exists():
            existing = self._read_json(filepath)

        data = {
            "session_id": session_id,
            "created_at": existing.get(
                "created_at", datetime.now().isoformat()
            ),
            "updated_at": datetime.now().isoformat(),
            "messages": messages,
        }
        self._write_json(filepath, data)

    def load(self, session_id: str) -> list[dict]:
        """加载会话的 messages 列表"""
        filepath = self._filepath(session_id)
        if not filepath.exists():
            return []
        data = self._read_json(filepath)
        return data.get("messages", [])

    def append_turn(self, session_id: str, role: str, content):
        """追加一轮对话"""
        messages = self.load(session_id)
        messages.append({"role": role, "content": content})
        self.save(session_id, messages)

    def delete(self, session_id: str):
        """删除一个会话"""
        filepath = self._filepath(session_id)
        if filepath.exists():
            filepath.unlink()
            print(f"[Memory] 已删除会话: {session_id}")

    # ── 查询 ───────────────────────────────────────────

    def list_sessions(self, limit: int = 20) -> list[ConversationSummary]:
        """列出最近的会话摘要"""
        files = sorted(
            self._path.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        summaries = []
        for fp in files[:limit]:
            data = self._read_json(fp)
            first_msg = ""
            for m in data.get("messages", []):
                if m.get("role") == "user":
                    first_msg = (
                        m.get("content", "")
                        if isinstance(m.get("content"), str)
                        else str(m.get("content", ""))
                    )
                    break
            summaries.append(ConversationSummary(
                session_id=data.get("session_id", fp.stem),
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
                turn_count=len(data.get("messages", [])),
                preview=first_msg[:100],
            ))
        return summaries

    def session_exists(self, session_id: str) -> bool:
        """检查会话是否存在"""
        return self._filepath(session_id).exists()

    def turn_count(self, session_id: str) -> int:
        """获取会话的对话轮数"""
        return len(self.load(session_id))

    # ── 维护 ───────────────────────────────────────────

    def cleanup_oldest(self):
        """清理超出上限的旧会话文件"""
        files = sorted(
            self._path.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
        )
        excess = len(files) - self._max_conversations
        if excess > 0:
            for fp in files[:excess]:
                fp.unlink()
            print(f"[Memory] 清理了 {excess} 个旧会话")

    # ── 内部辅助 ───────────────────────────────────────

    def _filepath(self, session_id: str) -> Path:
        # 防止路径穿越
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self._path / f"{safe_id}.json"

    @staticmethod
    def _read_json(filepath: Path) -> dict:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(filepath: Path, data: dict):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def __repr__(self) -> str:
        session_count = len(list(self._path.glob("*.json")))
        return f"FileMemory({self._path}, {session_count} sessions)"
