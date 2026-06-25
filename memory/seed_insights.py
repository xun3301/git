"""
种子经验库 — 为超级记忆系统预置经过验证的通用经验。

这些经验基于 agent 开发中的常见模式，让新 agent 从一开始就有"经验"
可用，避免从零摸索。每条经验附带来源标注和适用场景。

用法:
    from memory.seed_insights import get_seed_insights, seed_if_empty
    from memory.super_memory import SuperMemoryManager

    sm = SuperMemoryManager(router, memory)
    count = seed_if_empty(sm)  # 只在无经验时播种
"""

from datetime import datetime
from .super_memory import LearnedInsight


# ================================================================
#  种子经验定义
# ================================================================

SEED_INSIGHTS: list[dict] = [
    # ── YAML / 配置文件操作 ───────────────────────────
    {
        "task_pattern": "修改 YAML 配置文件",
        "winning_strategy": "先 read_file 确认当前内容和缩进 → 精确复制要替换的字符串（含缩进） → edit_file 替换 → 再次 read_file 同一位置验证",
        "pitfall": "不确认当前缩进层级就直接 edit_file，old_string 因缩进不匹配而失败，或更糟——破坏了 YAML 结构但没有语法报错",
        "recovery": "read_file 重新确认当前内容 → 逐字符匹配 old_string（包括空格和换行） → 重新 edit_file",
        "tags": ["yaml", "config", "edit_file", "read_file", "缩进"],
        "source": "通用最佳实践",
    },
    {
        "task_pattern": "修改 JSON 配置文件",
        "winning_strategy": "先 read_file 查看结构 → 定位目标字段 → edit_file 时包含完整的键值对和逗号 → read_file 验证 JSON 仍然合法",
        "pitfall": "edit_file 替换 JSON 片段时遗漏逗号或括号，导致 JSON 解析失败",
        "recovery": "read_file 确认当前状态 → 使用 JSON 解析器验证修改后的文件 → 如有错误修正逗号和括号",
        "tags": ["json", "config", "edit_file", "验证"],
        "source": "通用最佳实践",
    },
    {
        "task_pattern": "修改 Python 源代码",
        "winning_strategy": "先 read_file 了解代码结构和缩进 → edit_file 时精确匹配 old_string（含 Python 缩进） → read_file 验证语法 → 如有测试则运行",
        "pitfall": "Python 缩进错误导致 IndentationError，但 edit_file 本身不报错",
        "recovery": "read_file 确认修改后的缩进 → 修正缩进 → 如有需要用 python -m py_compile 验证语法",
        "tags": ["python", "edit_file", "缩进", "语法验证"],
        "source": "通用最佳实践",
    },

    # ── 文件搜索 ──────────────────────────────────────
    {
        "task_pattern": "在项目中搜索特定代码/内容",
        "winning_strategy": "先用 glob_search 确认目标文件存在 → 再用 grep_search 搜索内容 → 找到后 read_file 读取上下文验证",
        "pitfall": "直接 grep_search 找不到时，不知道是文件不存在还是内容不匹配",
        "recovery": "glob_search 确认文件路径 → 换同义词/放宽关键词重新 grep_search → 检查是否搜了正确的目录",
        "tags": ["搜索", "grep_search", "glob_search", "read_file"],
        "source": "通用最佳实践",
    },
    {
        "task_pattern": "查找函数或类定义",
        "winning_strategy": "grep_search 搜索 'def 函数名' 或 'class 类名' → read_file 读取定义所在区域（带 context 行数）",
        "pitfall": "只搜函数名可能匹配到调用而非定义；Python 用 'def ' 前缀，JS 用 'function ' 前缀",
        "recovery": "在搜索词前加 'def ' 或 'class ' 前缀 → 如果还找不到，考虑搜索装饰器或导出语句",
        "tags": ["搜索", "函数定义", "grep_search", "python"],
        "source": "通用最佳实践",
    },

    # ── 大文件处理 ────────────────────────────────────
    {
        "task_pattern": "处理超过 200 行的大文件",
        "winning_strategy": "先用 limit 参数分段读取（每次 100-200 行） → 找到目标区域后精确 edit_file → 不要一次性读取整个文件",
        "pitfall": "全部读入后上下文超长，后续编辑时 old_string 匹配困难；或者模型 '忘记' 了文件的其他部分",
        "recovery": "用 read_file + offset + limit 分段查看 → 只关注需要修改的那一段",
        "tags": ["大文件", "read_file", "offset", "limit"],
        "source": "通用最佳实践",
    },

    # ── 错误处理 ──────────────────────────────────────
    {
        "task_pattern": "edit_file 报错 'old_string not found'",
        "winning_strategy": "不要重复尝试相同的 old_string。立即 read_file 重新确认当前内容 → 逐字符比对 → 用新的 old_string 重试",
        "pitfall": "反复重试相同的 old_string，期待不同的结果——这是最常见的时间浪费",
        "recovery": "read_file 获取最新内容 → 仔细检查缩进、空格、换行符 → 用新确认的字符串重试",
        "tags": ["edit_file", "错误恢复", "read_file", "old_string"],
        "source": "高频错误模式",
    },
    {
        "task_pattern": "grep_search 返回空结果",
        "winning_strategy": "先 glob_search 确认目标文件/目录存在 → 简化搜索关键词 → 检查搜索路径是否正确",
        "pitfall": "关键词过于具体（如包含标点符号），或搜索路径写错了",
        "recovery": "glob_search 确认文件 → 用更短/更通用的关键词 → 逐一尝试不同路径",
        "tags": ["grep_search", "搜索", "错误恢复"],
        "source": "高频错误模式",
    },
    {
        "task_pattern": "read_file 文件不存在",
        "winning_strategy": "用 glob_search 确认文件的正确路径 → 检查文件名大小写（Windows 不敏感但某些工具敏感）",
        "pitfall": "路径拼写错误、相对路径基准目录不对、大小写问题",
        "recovery": "glob_search 搜索文件名 → 列出目录内容 → 确认工作目录",
        "tags": ["read_file", "文件路径", "glob_search"],
        "source": "高频错误模式",
    },

    # ── 多步骤任务 ────────────────────────────────────
    {
        "task_pattern": "创建新文件并写入内容",
        "winning_strategy": "write_file 创建文件 → read_file 验证内容完整 → 如果是代码文件，考虑运行/验证",
        "pitfall": "write_file 成功后直接假设内容正确，但可能遗漏了某部分内容",
        "recovery": "read_file 读取刚创建的文件 → 检查关键内容是否存在 → 如有遗漏，edit_file 补充",
        "tags": ["write_file", "创建文件", "验证", "read_file"],
        "source": "通用最佳实践",
    },
    {
        "task_pattern": "批量修改多个文件",
        "winning_strategy": "先列计划（哪些文件、改什么） → 逐个修改 → 每个修改后立即验证 → 不要一次性改完所有文件才验证",
        "pitfall": "一次性修改多个文件后才发现第一个就改错了，所有后续修改都要重来",
        "recovery": "read_file 逐个检查 → 从第一个出错的文件开始修正 → 验证通过后再继续",
        "tags": ["批量操作", "edit_file", "验证", "计划"],
        "source": "通用最佳实践",
    },

    # ── 信息获取 ──────────────────────────────────────
    {
        "task_pattern": "从网页获取信息",
        "winning_strategy": "web_search 搜索 → web_fetch 打开前 2-3 个结果 → 交叉验证关键信息 → 注明来源",
        "pitfall": "只看搜索摘要（snippet）就下结论，摘要经常不准确或过时",
        "recovery": "必须 web_fetch 打开原文确认 → 至少 2 个独立来源交叉验证",
        "tags": ["web_search", "web_fetch", "信息验证"],
        "source": "通用最佳实践（与 system_prompt 中的 web_guidance 一致）",
    },
    {
        "task_pattern": "分析代码库结构",
        "winning_strategy": "先 glob_search 了解目录结构 → 再 glob_search 了解文件类型分布 → 针对关键文件 read_file 深入",
        "pitfall": "一上来就 read_file 读一个大文件，对全局结构没有概念",
        "recovery": "退回全局视角 → glob_search 看目录树 → 确定关键入口文件 → 再深入阅读",
        "tags": ["代码分析", "glob_search", "read_file", "结构"],
        "source": "通用最佳实践",
    },

    # ── Debug / 排错 ──────────────────────────────────
    {
        "task_pattern": "排查程序错误",
        "winning_strategy": "read_file 读取相关文件 → grep_search 搜索错误信息 → 定位错误行 → 理解上下文 → edit_file 修复 → 验证",
        "pitfall": "没有完整理解错误上下文就急着修改，可能修了一个引入另一个",
        "recovery": "重新 read_file 错误行前后 20 行 → 理解数据流 → 确保修复不破坏其他逻辑",
        "tags": ["debug", "错误排查", "read_file", "grep_search"],
        "source": "通用最佳实践",
    },

    # ── edit_file 精确编辑（P0 新工具）────────────────
    {
        "task_pattern": "用 edit_file 精确修改代码",
        "winning_strategy": "read_file 确认要修改的精确文本（含缩进） → 复制为 old_string → edit_file 替换 → read_file 验证修改结果",
        "pitfall": "old_string 的缩进/空格与文件不一致导致未找到匹配；或 replace_all=true 时意外替换了不该替换的内容",
        "recovery": "read_file 重新确认当前文件的精确文本 → 逐字符（含空格、Tab）比对 old_string → 重新 edit_file",
        "tags": ["edit_file", "精确编辑", "old_string", "缩进", "验证"],
        "source": "edit_file 工具最佳实践",
    },
    {
        "task_pattern": "新建文件后编辑",
        "winning_strategy": "write_file 创建骨架 → edit_file 逐步完善（而不是反复 write_file 重写整个文件）",
        "pitfall": "习惯性地用 write_file 重写整个文件，导致每次都要重新生成全部内容",
        "recovery": "先用 read_file 确认当前内容 → 用 edit_file 做增量修改 → 保留文件其他部分不变",
        "tags": ["edit_file", "write_file", "增量修改"],
        "source": "edit_file 工具最佳实践",
    },

    # ── run_command 命令执行（P0 新工具）──────────────
    {
        "task_pattern": "修改代码后验证",
        "winning_strategy": "edit_file 修改代码 → run_command 'python -m py_compile 文件' 检查语法 → 如有错误用 edit_file 修正 → 再次 run_command 验证",
        "pitfall": "修改代码后不验证，多个错误累积到最后才发现",
        "recovery": "每次 edit_file 后立即 run_command 编译检查 → 从第一个错误开始逐个修正",
        "tags": ["run_command", "验证", "编译检查", "edit_file"],
        "source": "run_command 工具最佳实践",
    },
    {
        "task_pattern": "运行测试验证功能",
        "winning_strategy": "run_command 'pytest test_xxx.py -v' 或 'python -m pytest' → 查看失败用例 → read_file 定位错误 → edit_file 修复 → 重复运行直到全绿",
        "pitfall": "不看测试输出就直接改代码；或测试失败后不分析原因就重复运行",
        "recovery": "仔细阅读测试失败输出 → 理解预期值和实际值的差异 → 针对性修复",
        "tags": ["run_command", "测试", "pytest", "验证"],
        "source": "run_command 工具最佳实践",
    },
    {
        "task_pattern": "安装项目依赖",
        "winning_strategy": "read_file requirements.txt 确认依赖 → run_command 'pip install -r requirements.txt' → 检查输出确认安装成功",
        "pitfall": "依赖安装失败时不看错误信息就重试；或忽略了版本冲突警告",
        "recovery": "检查 stderr 中的具体错误 → 版本冲突时调整版本约束 → 权限问题时用 --user 标志",
        "tags": ["run_command", "pip", "依赖安装"],
        "source": "run_command 工具最佳实践",
    },

    # ── ask_user 用户交互（P1 新工具）─────────────────
    {
        "task_pattern": "遇到歧义时主动询问用户",
        "winning_strategy": "当指令有歧义时，用 ask_user 列出 2-3 个具体选项让用户选择 → 根据用户选择继续执行",
        "pitfall": "在歧义面前猜测用户意图并直接执行——可能完全偏离用户本意，浪费大量步骤",
        "recovery": "停下来用 ask_user 确认 → 如果用户之前没说清楚，提供清晰的选择项",
        "tags": ["ask_user", "歧义", "用户交互", "确认"],
        "source": "ask_user 工具最佳实践",
    },

    # ── delegate_task 子 agent 委派（P1 新工具）──────
    {
        "task_pattern": "大规模文件搜索",
        "winning_strategy": "delegate_task 将搜索任务委派给子 agent → 子 agent 用 grep_search + glob_search 批量扫描 → 只返回结论摘要",
        "pitfall": "主 agent 自己做大规模搜索会占用大量对话历史，后续推理质量下降",
        "recovery": "用 delegate_task 重新委派搜索任务 → 限制工具 allowlist 为只读工具",
        "tags": ["delegate_task", "搜索", "子agent", "大规模"],
        "source": "delegate_task 工具最佳实践",
    },

    # ── todo_write 任务跟踪（P2 工具）─────────────────
    {
        "task_pattern": "执行 3+ 步骤的复杂任务",
        "winning_strategy": "开始时用 todo_write 列出所有步骤（status: pending） → 执行第一步时标记 in_progress → 完成时标记 completed → 逐项推进",
        "pitfall": "复杂任务不列计划，执行到一半忘记进度或遗漏关键步骤",
        "recovery": "用 todo_write 重新梳理剩余步骤 → 从当前状态继续推进",
        "tags": ["todo_write", "任务跟踪", "计划", "复杂任务"],
        "source": "todo_write 工具最佳实践",
    },
]


def get_seed_insights() -> list[LearnedInsight]:
    """
    将种子经验转换为 LearnedInsight 列表。

    每条种子经验带 created_at 时间戳和 source 标记，
    方便区分预置经验和自动学习的经验。
    """
    insights = []
    base_time = datetime.now().isoformat()

    for seed in SEED_INSIGHTS:
        insight = LearnedInsight(
            insight_id="",  # 由 store_insight 自动生成
            session_id="__seed__",
            created_at=base_time,
            task_pattern=seed["task_pattern"],
            winning_strategy=seed["winning_strategy"],
            pitfall=seed["pitfall"],
            recovery=seed["recovery"],
            tags=seed.get("tags", []) + ["seed"],
            success_rate=0.95,  # 预置经验假定高成功率
            times_used=0,
            plan_subgoals=[],
            trajectory_summary="",
            final_outcome=f"来源: {seed.get('source', '通用最佳实践')}",
        )
        insights.append(insight)

    return insights


def seed_if_empty(sm_manager, force: bool = False) -> int:
    """
    如果超级记忆为空（或 force=True），播种种子经验。

    Args:
        sm_manager: SuperMemoryManager 实例
        force: 是否强制播种（即使已有经验）

    Returns:
        播种的经验数量
    """
    current_count = sm_manager._embedding.size()

    if current_count > 0 and not force:
        print(f"[SeedInsights] 已有 {current_count} 条经验，跳过播种")
        return 0

    if current_count > 0 and force:
        print(f"[SeedInsights] 强制播种（当前 {current_count} 条）...")

    insights = get_seed_insights()
    for insight in insights:
        sm_manager.store_insight(insight)

    print(f"[SeedInsights] 🌱 已播种 {len(insights)} 条种子经验")
    return len(insights)
