#!/usr/bin/env python3
"""
code-review 技能的附带脚本：机械扫描 Python 代码坏味道。

这是 Agent Skills 第 3 层「bundled script」的演示——确定性的扫描逻辑放进脚本，
由 agent 通过 run_command 调用，无需把脚本源码加载进上下文。

用法:
    python scan_smells.py <文件或目录> [更多路径...]

输出:
    每条发现一行：  <严重度> <文件>:<行号>  <说明>
    末尾给出汇总计数。

无第三方依赖，纯标准库，Python 3.8+。
"""

import re
import sys
from pathlib import Path

# 强制 utf-8 输出：Windows 默认 GBK 无法编码部分字符，且便于上层以 utf-8 捕获
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ── 可机械检测的坏味道规则 ──────────────────────────────

# 调试残留
_DEBUG_PAT = re.compile(r"^\s*(print\(|breakpoint\(|pdb\.set_trace\()")
# TODO / FIXME / XXX / HACK
_TODO_PAT = re.compile(r"#\s*(TODO|FIXME|XXX|HACK)\b", re.IGNORECASE)
# 裸 except（吞掉所有异常）
_BARE_EXCEPT_PAT = re.compile(r"^\s*except\s*:")
# 过宽的 except Exception（仅提示）
_BROAD_EXCEPT_PAT = re.compile(r"^\s*except\s+(Exception|BaseException)\s*:")
# 可变默认参数
_MUTABLE_DEFAULT_PAT = re.compile(r"def\s+\w+\([^)]*=\s*(\[\]|\{\})")

# 函数过长阈值（行）
_LONG_FUNC_LINES = 60


def _iter_py_files(paths):
    """展开输入路径为 .py 文件列表"""
    for p in paths:
        path = Path(p)
        if path.is_file() and path.suffix == ".py":
            yield path
        elif path.is_dir():
            for f in sorted(path.rglob("*.py")):
                if "__pycache__" not in f.parts:
                    yield f


def _scan_file(path: Path):
    """扫描单个文件，返回 [(severity, lineno, message), ...]"""
    findings = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as e:
        return [("[M]", 0, f"无法读取: {e}")]

    func_start = None
    func_name = None
    func_indent = 0

    for i, line in enumerate(lines, 1):
        if _DEBUG_PAT.search(line):
            findings.append(("[M]", i, "调试残留（print/breakpoint）"))
        if _TODO_PAT.search(line):
            findings.append(("[L]", i, "未完成标记（TODO/FIXME）"))
        if _BARE_EXCEPT_PAT.search(line):
            findings.append(("[H]", i, "裸 except: —— 会吞掉所有异常（含 KeyboardInterrupt）"))
        elif _BROAD_EXCEPT_PAT.search(line):
            findings.append(("[M]", i, "except Exception 过宽 —— 建议捕获具体异常类型"))
        if _MUTABLE_DEFAULT_PAT.search(line):
            findings.append(("[H]", i, "可变默认参数（=[] 或 ={}）—— 经典陷阱，会跨调用共享"))

        # 简单的函数长度检测
        stripped = line.lstrip()
        if stripped.startswith("def ") or stripped.startswith("async def "):
            if func_start is not None and func_name is not None:
                length = i - func_start
                if length > _LONG_FUNC_LINES:
                    findings.append(("[M]", func_start, f"函数 {func_name}() 过长（{length} 行 > {_LONG_FUNC_LINES}）"))
            func_start = i
            func_indent = len(line) - len(stripped)
            m = re.match(r"(?:async\s+)?def\s+(\w+)", stripped)
            func_name = m.group(1) if m else "?"

    # 收尾：最后一个函数
    if func_start is not None and func_name is not None:
        length = len(lines) - func_start + 1
        if length > _LONG_FUNC_LINES:
            findings.append(("[M]", func_start, f"函数 {func_name}() 过长（{length} 行 > {_LONG_FUNC_LINES}）"))

    return findings


def main(argv):
    if len(argv) < 2:
        print("用法: python scan_smells.py <文件或目录> [更多路径...]")
        return 2

    files = list(_iter_py_files(argv[1:]))
    if not files:
        print("未找到 .py 文件")
        return 0

    total = 0
    by_sev = {"[H]": 0, "[M]": 0, "[L]": 0}

    for f in files:
        for sev, lineno, msg in _scan_file(f):
            print(f"{sev} {f}:{lineno}  {msg}")
            total += 1
            by_sev[sev] = by_sev.get(sev, 0) + 1

    print("\n--- 扫描汇总 ---")
    print(f"扫描文件: {len(files)}")
    print(f"发现: {total} 处  ([H] {by_sev['[H]']}  [M] {by_sev['[M]']}  [L] {by_sev['[L]']})")
    print("注意: 这是机械扫描，语义级 bug 仍需人工审查。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
