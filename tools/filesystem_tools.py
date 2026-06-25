"""
文件系统工具 — 让 agent 能读写文件。

5 个工具:
  read_file      — 读取文件内容（支持 offset/limit）
  write_file     — 写入文件
  list_directory — 列出目录内容
  glob_search    — 文件名模式搜索
  grep_search    — 文件内容正则搜索

所有操作限制在 allowed_directories 内，防止 agent 越权访问。
"""

import os
import re
import glob as glob_module
from pathlib import Path
from typing import Optional

from .registry import BaseTool


# ── 路径安全辅助 ──────────────────────────────────────

def safe_resolve(
    path_str: str,
    allowed_dirs: list[str],
    must_exist: bool = False,
    for_writing: bool = False,
) -> Path:
    """
    安全地解析路径，确保在允许的目录内。

    Args:
        path_str: 用户提供的路径（可能是相对路径）
        allowed_dirs: 允许访问的目录列表
        must_exist: 是否要求文件/目录已存在
        for_writing: 是否用于写操作

    Returns:
        解析后的绝对路径

    Raises:
        PermissionError: 路径不在允许范围内
        FileNotFoundError: must_exist=True 但路径不存在
    """
    raw = Path(path_str)
    if not raw.is_absolute():
        # 相对路径：在 allowed_dirs 中寻找
        for ad in allowed_dirs:
            candidate = Path(ad).resolve() / raw
            if for_writing or candidate.exists():
                raw = candidate
                break
        else:
            raw = Path(allowed_dirs[0]).resolve() / raw

    resolved = raw.resolve()

    # 检查是否在允许目录内
    allowed = False
    for ad in allowed_dirs:
        ad_resolved = Path(ad).resolve()
        try:
            resolved.relative_to(ad_resolved)
            allowed = True
            break
        except ValueError:
            continue

    if not allowed:
        raise PermissionError(
            f"拒绝访问: '{resolved}' 不在允许目录 {allowed_dirs} 内"
        )

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"路径不存在: {resolved}")

    return resolved


# ── 工具实现 ──────────────────────────────────────────

class ReadFileTool(BaseTool):
    name = "read_file"
    description = "读取文件内容。支持 offset 和 limit 参数分页读取大文件。"

    parameters = {
        "path": {
            "type": "string",
            "description": "文件路径（相对于工作目录或绝对路径）",
            "required": True,
        },
        "offset": {
            "type": "integer",
            "description": "从第几行开始读（从 0 开始），默认 0",
        },
        "limit": {
            "type": "integer",
            "description": "最多读多少行，默认 500",
        },
    }

    def __init__(self, allowed_dirs: list[str], max_read_size: int = 1_048_576):
        self._allowed = allowed_dirs
        self._max_size = max_read_size

    def execute(self, path: str, offset: int = 0, limit: int = 500) -> str:
        try:
            target = safe_resolve(path, self._allowed, must_exist=True)
        except (PermissionError, FileNotFoundError) as e:
            return f"[错误] {e}"

        if not target.is_file():
            return f"[错误] 不是文件: {target}"

        file_size = target.stat().st_size
        truncated = file_size > self._max_size

        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                # 文件过大时只读取前 max_size 字节，避免内存爆掉
                data = f.read(self._max_size) if truncated else f.read()
        except Exception as e:
            return f"[错误] 读取失败: {e}"

        lines = data.splitlines(keepends=True)
        total_lines = len(lines)
        selected = lines[offset : offset + limit]

        header = (
            f"=== {target} (行 {offset+1}-{min(offset+limit, total_lines)} "
            f"/ 共 {total_lines} 行) ===\n"
        )
        body = "".join(selected)
        if truncated:
            body += (
                f"\n\n[警告] 文件过大 ({file_size} bytes > {self._max_size} bytes "
                f"limit)，已截断为前 {self._max_size} bytes。"
            )
        return header + body


class WriteFileTool(BaseTool):
    name = "write_file"
    description = "写入（创建或覆盖）文件。此操作会请求用户确认。"

    parameters = {
        "path": {
            "type": "string",
            "description": "文件路径",
            "required": True,
        },
        "content": {
            "type": "string",
            "description": "要写入的内容",
            "required": True,
        },
    }

    def __init__(self, allowed_dirs: list[str]):
        self._allowed = allowed_dirs

    def execute(self, path: str, content: str) -> str:
        try:
            target = safe_resolve(path, self._allowed, for_writing=True)
        except PermissionError as e:
            return f"[错误] {e}"

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            return f"✅ 写入成功: {target} ({len(content)} 字符)"
        except Exception as e:
            return f"[错误] 写入失败: {e}"


class ListDirectoryTool(BaseTool):
    name = "list_directory"
    description = "列出目录中的文件和子目录"

    parameters = {
        "path": {
            "type": "string",
            "description": "目录路径，默认 '.'",
        },
    }

    def __init__(self, allowed_dirs: list[str]):
        self._allowed = allowed_dirs

    def execute(self, path: str = ".") -> str:
        try:
            target = safe_resolve(path, self._allowed, must_exist=True)
        except (PermissionError, FileNotFoundError) as e:
            return f"[错误] {e}"

        if not target.is_dir():
            return f"[错误] 不是目录: {target}"

        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        lines = [f"=== {target} ==="]
        for entry in entries:
            suffix = "/" if entry.is_dir() else ""
            size_info = ""
            if entry.is_file():
                try:
                    size = entry.stat().st_size
                    if size < 1024:
                        size_info = f" ({size} B)"
                    elif size < 1024 * 1024:
                        size_info = f" ({size/1024:.1f} KB)"
                    else:
                        size_info = f" ({size/1024/1024:.1f} MB)"
                except OSError:
                    pass
            lines.append(f"  {entry.name}{suffix}{size_info}")

        return "\n".join(lines)


class GlobSearchTool(BaseTool):
    name = "glob_search"
    description = "用 glob 模式搜索文件，如 '**/*.py' 匹配所有 Python 文件"

    parameters = {
        "pattern": {
            "type": "string",
            "description": "glob 模式，如 '*.py' 或 'src/**/*.ts'",
            "required": True,
        },
        "path": {
            "type": "string",
            "description": "搜索根目录，默认 '.'",
        },
    }

    def __init__(self, allowed_dirs: list[str]):
        self._allowed = allowed_dirs

    def execute(self, pattern: str, path: str = ".") -> str:
        try:
            base = safe_resolve(path, self._allowed, must_exist=True)
        except (PermissionError, FileNotFoundError) as e:
            return f"[错误] {e}"

        if not base.is_dir():
            base = base.parent

        search_pattern = str(base / pattern)
        results = glob_module.glob(search_pattern, recursive=True)

        if not results:
            return f"未找到匹配 '{pattern}' 的文件"

        # 过滤：只返回在 allowed_dirs 内的结果
        filtered = []
        for r in sorted(results):
            rp = Path(r)
            try:
                for ad in self._allowed:
                    try:
                        rp.resolve().relative_to(Path(ad).resolve())
                        filtered.append(r)
                        break
                    except ValueError:
                        continue
            except Exception:
                continue

        if not filtered:
            return f"未找到匹配 '{pattern}' 的文件（结果超出允许范围）"

        lines = [f"=== 找到 {len(filtered)} 个文件匹配 '{pattern}' ==="]
        for f in filtered[:100]:  # 最多显示 100 个
            try:
                rel = Path(f).relative_to(base)
            except ValueError:
                rel = f
            lines.append(f"  {rel}")
        if len(filtered) > 100:
            lines.append(f"  ...(还有 {len(filtered) - 100} 个结果)")
        return "\n".join(lines)


class GrepSearchTool(BaseTool):
    name = "grep_search"
    description = "在文件中搜索匹配正则表达式的内容。返回匹配行的文件路径和行号。"

    parameters = {
        "pattern": {
            "type": "string",
            "description": "正则表达式搜索模式",
            "required": True,
        },
        "path": {
            "type": "string",
            "description": "搜索目录（文件或目录路径），默认 '.'",
        },
        "glob": {
            "type": "string",
            "description": "文件名过滤，如 '*.py' 只搜索 Python 文件",
        },
    }

    def __init__(self, allowed_dirs: list[str]):
        self._allowed = allowed_dirs

    def execute(self, pattern: str, path: str = ".", glob: str = "*") -> str:
        try:
            base = safe_resolve(path, self._allowed, must_exist=True)
        except (PermissionError, FileNotFoundError) as e:
            return f"[错误] {e}"

        try:
            regex = re.compile(pattern)
        except re.error as e:
            return f"[错误] 无效的正则表达式: {e}"

        # 收集要搜索的文件
        if base.is_file():
            files = [base]
        else:
            glob_pattern = str(base / "**" / glob)
            files = [
                Path(f)
                for f in glob_module.glob(glob_pattern, recursive=True)
                if Path(f).is_file()
            ]

        results = []
        files_scanned = 0

        for filepath in files[:500]:  # 最多搜索 500 个文件
            # 安全检查
            try:
                safe_resolve(str(filepath), self._allowed)
            except PermissionError:
                continue

            try:
                with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                    for line_no, line in enumerate(f, 1):
                        if regex.search(line):
                            results.append({
                                "file": str(filepath),
                                "line": line_no,
                                "content": line.strip()[:200],
                            })
                files_scanned += 1
            except Exception:
                continue

            if len(results) >= 50:
                break

        if not results:
            return f"未找到匹配 '{pattern}' 的内容（扫描了 {files_scanned} 个文件）"

        lines = [
            f"=== 找到 {len(results)} 个匹配 '{pattern}'"
            f"（扫描 {files_scanned} 个文件）==="
        ]
        for r in results:
            try:
                rel = Path(r["file"]).relative_to(Path.cwd())
            except ValueError:
                rel = r["file"]
            lines.append(f"  {rel}:{r['line']}: {r['content']}")

        return "\n".join(lines)


class EditFileTool(BaseTool):
    """
    精确字符串替换 — agent 最高频的工具。

    只替换 old_string 匹配到的部分，文件其余内容不变。
    这是区分 "能改代码" 和 "会改代码" 的关键工具。
    """

    name = "edit_file"
    description = (
        "精确替换文件中的一段文本。只修改 old_string 匹配到的部分，"
        "其余内容完全不变。这是修改文件的首选工具——比 write_file 安全得多。"
        "注意：old_string 必须与文件中的文本**完全一致**（含缩进、空格、换行）。"
    )

    parameters = {
        "path": {
            "type": "string",
            "description": "要编辑的文件路径",
            "required": True,
        },
        "old_string": {
            "type": "string",
            "description": "要被替换的原文本（必须与文件中完全一致，包括所有空格和缩进）",
            "required": True,
        },
        "new_string": {
            "type": "string",
            "description": "替换后的新文本",
            "required": True,
        },
        "replace_all": {
            "type": "boolean",
            "description": "是否替换所有匹配项，默认 false（只替换第一个）",
        },
    }

    def __init__(self, allowed_dirs: list[str]):
        self._allowed = allowed_dirs

    def execute(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        if not old_string:
            return "[错误] old_string 不能为空"

        # 1. 读取文件
        try:
            target = safe_resolve(path, self._allowed, must_exist=True)
        except (PermissionError, FileNotFoundError) as e:
            return f"[错误] {e}"

        if not target.is_file():
            return f"[错误] 不是文件: {target}"

        try:
            with open(target, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            return f"[错误] 读取失败: {e}"

        # 2. 查找 old_string
        count = content.count(old_string)
        if count == 0:
            # 尝试诊断：缩进问题？换行问题？
            hints = []
            if "  " in old_string and "    " not in old_string:
                hints.append("old_string 使用空格缩进，确认文件缩进风格一致")
            if old_string.strip() in content:
                hints.append("文件中有相似内容但缩进/空格不匹配，请用 read_file 确认精确文本")
            if "\r\n" in content and "\n" in old_string and "\r\n" not in old_string:
                hints.append("文件使用 CRLF 换行 (\\r\\n)，old_string 只用了 LF (\\n)")
            if hint_text := "\n".join(hints):
                hint_text = "\n提示:\n- " + "\n- ".join(hints)
            else:
                hint_text = "\n提示: 请用 read_file 查看文件当前内容，确认 old_string 完全匹配"
            return (
                f"[错误] 未找到 old_string（已扫描整个文件，共 {len(content)} 字符）。"
                f"{hint_text}"
            )

        # 3. 替换
        if replace_all:
            new_content = content.replace(old_string, new_string)
            replaced_count = count
        else:
            new_content = content.replace(old_string, new_string, 1)
            replaced_count = 1

        # 4. 写回
        try:
            with open(target, "w", encoding="utf-8") as f:
                f.write(new_content)
        except Exception as e:
            return f"[错误] 写入失败: {e}"

        # 5. 返回清晰的成功信息
        plural = "处" if replaced_count > 1 else ""
        return (
            f"✅ 编辑成功: {target}\n"
            f"   替换了 {replaced_count} 处{plural}\n"
            f"   文件大小: {len(content)} → {len(new_content)} 字符"
        )


# ── 工厂函数 ──────────────────────────────────────────

def create_filesystem_tools(
    allowed_dirs: list[str],
    max_read_size: int = 1_048_576,
) -> list[BaseTool]:
    """
    创建全套文件系统工具（含编辑工具）

    Args:
        allowed_dirs: 允许访问的目录列表
        max_read_size: 单文件最大读取字节数

    Returns:
        6 个文件系统工具实例的列表
    """
    return [
        ReadFileTool(allowed_dirs, max_read_size),
        WriteFileTool(allowed_dirs),
        EditFileTool(allowed_dirs),
        ListDirectoryTool(allowed_dirs),
        GlobSearchTool(allowed_dirs),
        GrepSearchTool(allowed_dirs),
    ]
