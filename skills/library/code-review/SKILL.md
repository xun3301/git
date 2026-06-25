---
name: code-review
description: 系统性审查代码，查找 bug、安全隐患与可简化点。当用户要求"审查/review 代码"、"检查这个文件/函数有没有问题"、"看看我的改动"时使用。
allowed-tools: read_file, grep_search, glob_search, list_directory, run_command
license: MIT
compatibility: 适用于 Python 项目；scripts/scan_smells.py 需要 Python 3.8+，无第三方依赖。
metadata:
  author: agent-framework
  version: "1.1"
  category: code-quality
---

# 代码审查工作流

你正在执行一次专业代码审查。目标是**找出真正的问题**，而不是泛泛点评。

## 步骤

1. **定位范围**
   - 若用户指定了文件，直接 `read_file` 读取。
   - 若用户说"我的改动"但没给文件，先 `list_directory` / `glob_search` 确认目标，必要时用 `ask_user` 澄清要审查哪些文件。

2. **快速扫描坏味道**（可选，省时）
   - 对目标文件/目录先跑附带脚本 `scripts/scan_smells.py` 做机械扫描：
     `run_command("python <scan_smells.py 的绝对路径> <要审查的文件或目录>")`
   - 它会列出超长函数、调试残留（print/breakpoint）、TODO/FIXME、裸 except 等可机械发现的问题，
     让你把精力集中在需要人判断的部分。

3. **通读 + 建立上下文**
   - 完整读取目标文件（大文件用 offset/limit 分段）。
   - 用 `grep_search` 找出被审查函数/类的**调用方**，理解它如何被使用——很多 bug 只在调用上下文里才暴露。

4. **按维度排查**（逐条对照，不要跳过）
   - 完整的分维度清单见参考文档 `references/review_checklist.md`——
     **不确定某维度要查什么时，才用 `read_file` 读它**（按需加载，避免浪费上下文）。
   - 核心维度：正确性、安全、资源管理、可简化性。

5. **输出报告**
   按严重度分组（🔴 必须修 / 🟡 建议改 / 🟢 可选），每条包含：
   - `文件:行号`（用可点击格式）
   - 问题是什么、为什么是问题
   - 具体的修复建议

## 原则
- 不确定的问题标注"待确认"，不要编造。
- 没问题就明说"未发现 X 类问题"，不要硬凑。
- 优先报高置信度的真 bug，而非风格偏好。
- 脚本只负责机械扫描；语义级 bug（逻辑、边界、并发）仍需你亲自读代码判断。
