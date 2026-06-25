"""
超级记忆系统 — 对比推理链与轨迹数据，提炼可迁移经验。

融合了 Reasonix 的记忆结构设计：
  - TypedPlanState  → PlanState（预期推理链）
  - Append-Only Log  → TrajectoryStep[]（实际执行轨迹）
  - 对比引擎 → 计划 vs 实际，提炼 LearnedInsight
  - 向量检索 → Embedding-based 相似经验召回

三区对应：
  Immutable Prefix  → system_prompt + tool_schemas（已有）
  Append-Only Log   → AgentResponse.tool_calls（已有）
  Volatile Scratch  → 每轮临时状态（不持久化）

用法:
    from memory.super_memory import SuperMemoryManager

    manager = SuperMemoryManager(model_router, memory_storage)

    # 生成计划
    plan = manager.generate_plan("修改 config.yaml 中的 timeout")

    # 记录轨迹
    manager.record_step_start("read_file", {"path": "config.yaml"})
    manager.record_step_end("read_file", {"path": "config.yaml"}, result="...")

    # 对比 & 学习
    insights = manager.compare_and_learn(final_text="修改完成")

    # 检索相关经验
    relevant = manager.retrieve_relevant("修改 YAML 配置文件", top_k=3)
"""

import json
import os
import time
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


# ================================================================
#  数据结构 — 对应 Reasonix 的 TypedPlanState
# ================================================================


@dataclass
class PlanState:
    """
    预期推理链（对应 Reasonix 的 TypedPlanState）。

    R1 模型中通过 thought harvesting 提取；普通模型通过一次
    独立的轻量 LLM 调用（tools disabled）生成。
    """
    subgoals: list[str] = field(default_factory=list)
    """模型识别出的子目标列表"""

    hypotheses: list[str] = field(default_factory=list)
    """模型对任务的假设"""

    uncertainties: list[str] = field(default_factory=list)
    """模型不确定的地方"""

    rejected_paths: list[str] = field(default_factory=list)
    """模型考虑后放弃的路径"""

    expected_tools: list[str] = field(default_factory=list)
    """预期会使用的工具"""

    raw_response: str = ""
    """原始 LLM 输出（调试用）"""


@dataclass
class TrajectoryStep:
    """
    单个执行步骤（对应 Reasonix Append-Only Log 中的一条记录）。
    """
    iteration: int
    tool_name: str
    tool_input: dict
    result_preview: str = ""
    success: bool = True
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def duration_ms(self) -> int:
        return int((self.end_time - self.start_time) * 1000)

    def summary(self) -> str:
        inp = json.dumps(self.tool_input, ensure_ascii=False)[:120]
        res = self.result_preview[:150]
        status = "✓" if self.success else "✗"
        return f"[{status}] {self.tool_name}({inp}) → {res}"


@dataclass
class SubgoalVerdict:
    """单个子目标的对比结论"""
    subgoal: str
    completed: bool
    actual_steps: str = ""
    deviation: str = ""
    was_rejection_correct: bool = True


@dataclass
class LearnedInsight:
    """
    从一次执行中提炼的可迁移经验（超级记忆的最小单元）。

    存储在 memory_data/super/insights/ 下，每个 insight 一个 JSON 文件。
    检索时通过 embedding 余弦相似度匹配。
    """
    insight_id: str = ""
    session_id: str = ""
    created_at: str = ""

    task_pattern: str = ""
    """可泛化的任务模式，如 "修改 YAML 配置文件" """

    winning_strategy: str = ""
    """成功的策略，如 "先读取确认格式 → 精确匹配替换 → 再读取验证" """

    pitfall: str = ""
    """遇到的陷阱"""

    recovery: str = ""
    """如何恢复的"""

    tags: list[str] = field(default_factory=list)
    """检索标签"""

    success_rate: float = 1.0
    times_used: int = 0

    # 关联的原始数据
    plan_subgoals: list[str] = field(default_factory=list)
    trajectory_summary: str = ""
    final_outcome: str = ""


@dataclass
class ComparisonReport:
    """一次完整的对比报告"""
    session_id: str
    plan: PlanState
    trajectory: list[TrajectoryStep]
    subgoal_verdicts: list[SubgoalVerdict] = field(default_factory=list)
    insights: list[LearnedInsight] = field(default_factory=list)
    overall_assessment: str = ""


@dataclass
class FactMemory:
    """
    声明性事实记忆 —— 跨会话记住项目/用户的关键信息。

    与 LearnedInsight 的区别：
      - LearnedInsight 是「怎么做」（过程性经验，从轨迹对比中提炼）
      - FactMemory 是「是什么」（声明性事实：项目配置、用户偏好、已知问题）

    两者共享同一套 embedding 索引，检索时混排返回。
    存储在 memory_data/super/facts/ 下，每个 fact 一个 JSON 文件。
    """
    fact_id: str = ""
    content: str = ""
    """事实内容，如 '项目测试框架是 pytest，运行命令是 pytest tests/'"""

    tags: list[str] = field(default_factory=list)
    """检索标签，如 ['python', 'test', 'pytest']"""

    created_at: str = ""
    session_id: str = ""
    source: str = "agent"
    """来源: 'agent'（agent 主动记）/ 'auto-extract'（后台自动提取）/ 'user'（用户手动加）"""

    times_recalled: int = 0
    """被跨会话召回的次数"""

    importance: float = 1.0
    """重要性评分（1.0 起，每次命中 +0.1，长期未命中衰减）"""

    def search_text(self) -> str:
        """用于 embedding 编码的检索文本"""
        return f"{self.content} {' '.join(self.tags)}"


# ================================================================
#  常见错误 & 恢复策略表
#  匹配逻辑：检查工具结果字符串中是否包含 key_pattern
# ================================================================

PITFALL_RECOVERY_TABLE: dict[str, dict] = {
    # ── edit_file ─────────────────────────────────────
    "edit_file:old_string_not_found": {
        "key_patterns": [
            "old_string not found",
            "未找到",
            "not found in file",
            "字符串不存在",
        ],
        "cause": "文件内容已被之前的操作改变，或 old_string 的缩进/空格不匹配",
        "recovery": (
            "【自动恢复建议】不要重试相同的 old_string。"
            "立即用 read_file 重新读取文件当前内容 → 逐字符确认字符串（含缩进/空格/换行）"
            " → 用新确认的 exact string 重新 edit_file"
        ),
        "severity": "high",
    },

    # ── grep_search ───────────────────────────────────
    "grep_search:no_results": {
        "key_patterns": [
            "no results",
            "0 matches",
            "未找到匹配",
            "没有找到",
            "无结果",
        ],
        "cause": "搜索关键词过于具体，或搜索路径/glob 不正确",
        "recovery": (
            "【自动恢复建议】先用 glob_search 确认目标文件/目录存在 "
            "→ 简化搜索关键词（只用最关键的 1-2 个词）"
            " → 检查 glob 过滤条件是否太窄 → 扩大搜索范围重试"
        ),
        "severity": "medium",
    },

    # ── read_file ─────────────────────────────────────
    "read_file:file_not_found": {
        "key_patterns": [
            "file not found",
            "no such file",
            "文件不存在",
            "找不到文件",
            "路径不存在",
            "does not exist",
            "FileNotFoundError",
        ],
        "cause": "文件路径拼写错误、相对路径基准目录不对、或文件已被删除/移动",
        "recovery": (
            "【自动恢复建议】用 glob_search 搜索文件名确认正确路径 "
            "→ 检查当前工作目录 → 检查文件名大小写"
        ),
        "severity": "high",
    },

    # ── write_file ────────────────────────────────────
    "write_file:permission_denied": {
        "key_patterns": [
            "permission denied",
            "PermissionError",
            "权限",
            "access denied",
            "拒绝访问",
        ],
        "cause": "目标目录没有写入权限，或文件被其他程序锁定",
        "recovery": (
            "【自动恢复建议】检查目标目录权限 → 尝试写入到 ./workspace/ 目录 "
            "→ 确认文件没有被其他程序打开/锁定"
        ),
        "severity": "high",
    },

    # ── run_command ──────────────────────────────────
    "run_command:non_zero_exit": {
        "key_patterns": [
            "退出码: 1",
            "退出码: 2",
            "exit code: 1",
            "非零退出",
        ],
        "cause": "命令执行失败（非零退出码），可能是语法错误、文件不存在或测试失败",
        "recovery": (
            "【自动恢复建议】检查 stderr 中的错误信息 → 确认文件路径正确 "
            "→ 如果是语法错误，read_file 查看相关代码 → 修正后重新 run_command 验证"
        ),
        "severity": "high",
    },
    "run_command:timeout": {
        "key_patterns": [
            "[超时]",
            "timed out",
            "timeout",
        ],
        "cause": "命令执行时间超过设定的超时限制",
        "recovery": (
            "【自动恢复建议】检查命令是否陷入死循环或等待输入 "
            "→ 增加 timeout_ms 参数重试 → 或拆分任务为更小的步骤"
        ),
        "severity": "medium",
    },
    "run_command:permission_denied": {
        "key_patterns": [
            "Permission denied",
            "permission denied",
            "权限",
        ],
        "cause": "没有执行权限（如尝试直接执行 .sh 文件）",
        "recovery": (
            "【自动恢复建议】Windows: 确认文件关联正确；Linux: 用 bash/sh 显式执行 "
            "→ 如 'bash script.sh' 代替 './script.sh'"
        ),
        "severity": "medium",
    },

    # ── delegate_task ─────────────────────────────────
    "delegate_task:sub_agent_failed": {
        "key_patterns": [
            "执行失败",
            "SubAgent",
            "子 Agent",
        ],
        "cause": "子 agent 执行任务失败（工具调用异常/超时/模型错误）",
        "recovery": (
            "【自动恢复建议】检查子 agent 的工具 allowlist 是否包含必要工具 "
            "→ 简化任务描述 → 减小任务范围重试"
        ),
        "severity": "medium",
    },

    # ── 通用 ──────────────────────────────────────────
    "general:tool_execution_failed": {
        "key_patterns": [
            "[错误]",
            "[工具执行失败]",
            "execution failed",
            "执行失败",
        ],
        "cause": "工具执行过程中发生异常",
        "recovery": (
            "【自动恢复建议】检查工具参数是否正确 → 确认目标资源存在且可访问 "
            "→ 考虑换一种方式达成相同目标（如 read_file 失败时先 glob_search 确认路径）"
        ),
        "severity": "medium",
    },
}


def match_pitfall(tool_name: str, result: str) -> dict | None:
    """
    匹配工具执行结果中的已知错误模式。

    Args:
        tool_name: 工具名称
        result: 工具执行结果字符串

    Returns:
        匹配到的 pitfall 条目（包含 cause, recovery 等），未匹配返回 None
    """
    result_lower = result.lower()

    # 先尝试精确匹配（工具名:错误类型）
    for key, entry in PITFALL_RECOVERY_TABLE.items():
        if key.startswith(f"{tool_name}:") or key.startswith("general:"):
            for pattern in entry["key_patterns"]:
                if pattern.lower() in result_lower:
                    return entry

    return None


# ================================================================
#  Embedding Store — 向量化 & 相似度检索
# ================================================================


class EmbeddingStore:
    """
    管理 embedding 的计算和相似度搜索。

    首选: sentence-transformers + BAAI/bge-small-zh-v1.5（中英文双语，24MB）
    后备: 字符 bigram 哈希（纯 Python，无需安装任何依赖）

    注意: bge 系列模型是非对称检索模型，query 端需要加指令前缀才能对齐
    文档端的语义空间。hash 后备模式只做字面匹配，阈值和语义模式不同。
    """

    # bge 系列 query 指令前缀（仅对 query 端生效，文档端不加）
    _BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self._model = None
        self._model_loaded = False
        self._model_name = model_name
        self._use_hash_fallback = False  # 加载失败后置为 True
        # insight_id → embedding (list[float])
        self._index: dict[str, list[float]] = {}
        self._metadata: dict[str, dict] = {}

    # ── 模型加载 ────────────────────────────────────────

    @property
    def model(self):
        """延迟加载 embedding 模型"""
        if not self._model_loaded:
            self._model = self._load_model()
            self._model_loaded = True
        return self._model

    def _load_model(self):
        """尝试加载 sentence-transformers，失败则标记为 hash 后备并返回 None"""
        try:
            from sentence_transformers import SentenceTransformer
            print(f"[SuperMemory] 加载 embedding 模型: {self._model_name}")
            model = SentenceTransformer(self._model_name)
            print(f"[SuperMemory] Embedding 模型就绪 (维度: {model.get_sentence_embedding_dimension()})")
            self._use_hash_fallback = False
            return model
        except ImportError:
            print("[SuperMemory] 💡 sentence-transformers 未安装，使用轻量字符哈希（无需额外依赖）")
            print("[SuperMemory]    如需语义级检索（更准确的记忆匹配）：pip install sentence-transformers")
            self._use_hash_fallback = True
            return None
        except Exception as e:
            print(f"[SuperMemory] ⚠️ 模型加载失败: {e}，降级为轻量字符哈希")
            self._use_hash_fallback = True
            return None

    # ── 编码 ────────────────────────────────────────────

    def encode(self, text: str, is_query: bool = False) -> list[float]:
        """
        将文本编码为 embedding 向量。

        Args:
            text: 要编码的文本
            is_query: True 时为检索 query（加 bge 前缀），False 时为文档

        如果 sentence-transformers 可用，返回语义向量（384 或 768 维）；
        否则返回字符 bigram 哈希向量（384 维，确定性，仅字面匹配）。
        """
        if not text or not text.strip():
            return [0.0] * 384

        model = self.model
        if model is not None:
            try:
                # bge 系列：query 端加指令前缀以对齐文档端语义空间
                encode_text = text
                if is_query and "bge" in self._model_name.lower():
                    encode_text = self._BGE_QUERY_PREFIX + text
                emb = model.encode(encode_text, show_progress_bar=False)
                if hasattr(emb, 'tolist'):
                    return emb.tolist()
                return list(emb)
            except Exception:
                pass  # fall through to fallback

        return self._hash_embedding(text)

    def _hash_embedding(self, text: str, dim: int = 384) -> list[float]:
        """
        基于字符 bigram 的确定性哈希向量（纯 Python，零依赖）。

        原理：
        - 对文本中的每个字符对（bigram）做 MD5 哈希
        - 取哈希的前 8 位十六进制转整数，模 dim
        - 在对应维度累加计数
        - 最后 L2 归一化

        中英文均适用，对短文本也有效。
        """
        result = [0.0] * dim
        if not text:
            return result

        # 字符 unigrams + bigrams
        for i, ch in enumerate(text):
            # unigram
            h = int(hashlib.md5(ch.encode('utf-8', errors='replace')).hexdigest()[:8], 16)
            result[h % dim] += 1.0
            # bigram
            if i < len(text) - 1:
                bigram = text[i:i+2]
                h = int(hashlib.md5(bigram.encode('utf-8', errors='replace')).hexdigest()[:8], 16)
                result[h % dim] += 2.0  # bigram 权重更高

        # L2 归一化
        norm = sum(v * v for v in result) ** 0.5
        if norm > 0:
            result = [v / norm for v in result]
        return result

    def cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """余弦相似度（假设向量已归一化）"""
        if len(a) != len(b):
            min_len = min(len(a), len(b))
            a, b = a[:min_len], b[:min_len]
        return sum(x * y for x, y in zip(a, b))

    # ── 索引管理 ────────────────────────────────────────

    def index_insight(self, insight_id: str, text: str, metadata: dict | None = None):
        """将一个 insight 加入检索索引"""
        embedding = self.encode(text)
        self._index[insight_id] = embedding
        self._metadata[insight_id] = metadata or {}

    def remove_insight(self, insight_id: str):
        """从索引中移除"""
        self._index.pop(insight_id, None)
        self._metadata.pop(insight_id, None)

    def search(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.3,
    ) -> list[tuple[str, float, dict]]:
        """
        检索最相似的 past insights。

        hash 后备模式自动降低阈值到 0.15（字面哈希向量相似度天然偏低），
        并在 metadata 中标注 low_confidence=True。

        Returns:
            [(insight_id, similarity_score, metadata), ...] 按相似度降序
        """
        if not self._index:
            return []

        # hash 后备时降阈值：字符哈希给不出语义级别的高相似度，
        # 两个相关但字面不同的话题 cosine 通常在 0.15-0.4 之间
        effective_threshold = threshold
        if self._use_hash_fallback:
            effective_threshold = min(threshold, 0.15)

        query_emb = self.encode(query, is_query=True)

        scored = []
        for iid, emb in self._index.items():
            sim = self.cosine_similarity(query_emb, emb)
            if sim >= effective_threshold:
                meta = dict(self._metadata.get(iid, {}))
                if self._use_hash_fallback:
                    meta["low_confidence"] = True
                scored.append((iid, sim, meta))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def size(self) -> int:
        return len(self._index)

    def load_index(self, index_data: dict):
        """从磁盘恢复索引"""
        self._index = index_data.get("embeddings", {})
        self._metadata = index_data.get("metadata", {})

    def dump_index(self) -> dict:
        """导出索引用于持久化"""
        return {
            "embeddings": dict(self._index),
            "metadata": dict(self._metadata),
        }


# ================================================================
#  Super Memory Manager — 核心管理器
# ================================================================


class SuperMemoryManager:
    """
    超级记忆管理器：计划生成 → 轨迹记录 → 对比融合 → 检索召回。

    集成点：
    - on_agent_start  → generate_plan() + retrieve_relevant()
    - pre/post_tool    → record_step_start() / record_step_end()
    - on_agent_end    → compare_and_learn() + store_insight()
    """

    def __init__(
        self,
        model_router=None,
        memory_storage=None,
        config: dict | None = None,
    ):
        self._router = model_router
        self._memory = memory_storage  # FileMemory 实例
        self._config = config or {}

        # 存储路径
        storage_path = self._config.get("memory", {}).get("path", "./memory_data")
        self._super_path = Path(storage_path) / "super"
        self._insights_path = self._super_path / "insights"
        self._insights_path.mkdir(parents=True, exist_ok=True)
        self._facts_path = self._super_path / "facts"
        self._facts_path.mkdir(parents=True, exist_ok=True)
        self._index_path = self._super_path / "index.json"
        self._trajectories_path = self._super_path / "trajectories"
        self._trajectories_path.mkdir(parents=True, exist_ok=True)

        # 嵌入存储
        embedding_model = self._config.get("super_memory", {}).get(
            "embedding_model", "BAAI/bge-small-zh-v1.5"
        )
        self._embedding = EmbeddingStore(model_name=embedding_model)
        self._load_index()

        # 当前会话状态
        self._current_plan: PlanState | None = None
        self._current_trajectory: list[TrajectoryStep] = []
        self._step_index: int = 0
        self._pending_start: dict[str, float] = {}  # tool_call_key → start_time
        self._pending_recovery: str = ""  # 待注入的恢复建议

        # 配置参数
        sm_config = self._config.get("super_memory", {})
        self._enabled = sm_config.get("enabled", True)
        self._top_k = sm_config.get("retrieval", {}).get("top_k", 3)
        self._threshold = sm_config.get("retrieval", {}).get("similarity_threshold", 0.3)
        self._auto_learn = sm_config.get("auto_learn", True)
        self._max_insights = sm_config.get("max_insights", 200)
        self._max_facts = sm_config.get("max_facts", 300)
        # 当前会话已存 facts 的 id 列表（用于 on_agent_end 去重）
        self._session_fact_ids: list[str] = []
        # 待注入的记忆提示（显性化回忆机制：缓存检索结果摘要，供 pre_llm_call 提示模型）
        self._pending_memory_hint: str = ""

    # ── 计划生成（预期推理链）────────────────────────────

    def generate_plan(self, user_message: str) -> PlanState | None:
        """
        独立轻量计划步骤：用一次无工具 LLM 调用生成结构化计划。

        对应 Reasonix 的 R1 Thought Harvesting → TypedPlanState。
        这里用普通模型 + JSON 模式替代 R1 的 reasoning_content 提取。
        """
        if not self._enabled or not self._router:
            return None

        client = self._router.get_client()
        model_id = self._router.resolve_model_id()

        prompt = f"""你是一个任务规划助手。请分析用户的任务，输出结构化的执行计划。

## Few-shot 示例

示例 1 — 用户任务："帮我把 config.yaml 里的 timeout 改成 30"
```json
{{
  "subgoals": ["读取 config.yaml 查看当前内容", "定位 timeout 字段", "用 edit_file 精确替换值", "再次读取 config.yaml 验证修改成功"],
  "hypotheses": ["timeout 字段应该存在于 agent 配置段中", "timeout 的值可能是整数类型"],
  "uncertainties": ["timeout 字段可能不存在，需要先确认", "不确定 timeout 在文件中的确切行号"],
  "rejected_paths": ["放弃重写整个配置文件——风险太大", "放弃用正则批量替换——YAML 缩进敏感"],
  "expected_tools": ["read_file", "edit_file", "read_file"]
}}
```

示例 2 — 用户任务："帮我找出项目中所有 TODO 注释"
```json
{{
  "subgoals": ["用 grep_search 搜索 'TODO' 关键词", "统计不同文件中的 TODO 数量", "按文件列出 TODO 内容"],
  "hypotheses": ["TODO 主要分布在 Python 文件中", "可能也存在于 Markdown 文档中"],
  "uncertainties": ["搜索范围可能太大，需要限制文件类型", "不确定用户想要的输出格式"],
  "rejected_paths": ["放弃逐个文件 read_file 搜索——效率太低", "放弃用 glob_search——它不能搜索文件内容"],
  "expected_tools": ["grep_search"]
}}

---

用户任务：{user_message}

请以 JSON 格式输出（只输出 JSON，不要其他内容）：
```json
{{
  "subgoals": ["子目标1", "子目标2", "子目标3"],
  "hypotheses": ["假设1", "假设2"],
  "uncertainties": ["不确定点1", "不确定点2"],
  "rejected_paths": ["考虑过但放弃的方法"],
  "expected_tools": ["预期使用的工具名"]
}}
```

注意：
- subgoals: 3-5 个具体的、可验证的子目标
- hypotheses: 你对任务背景和条件的假设（执行中会验证）
- uncertainties: 你不确定的、需要执行中验证的地方
- rejected_paths: 你考虑过但认为不可行/太危险的方法，以及为什么放弃
- expected_tools: 你预期会调用的工具名称列表（只用实际存在的工具名）"""

        try:
            response = client.messages.create(
                model=model_id,
                max_tokens=1024,
                system="你是一个精确的任务规划助手。只输出 JSON，不要任何解释。",
                messages=[{"role": "user", "content": prompt}],
                # 不使用 tools，强制纯文本输出
            )

            raw_text = self._extract_text(response)
            plan = self._parse_plan_json(raw_text)
            plan.raw_response = raw_text
            self._current_plan = plan
            return plan

        except Exception as e:
            print(f"[SuperMemory] 计划生成失败: {e}")
            self._current_plan = None
            return None

    def _parse_plan_json(self, raw: str) -> PlanState:
        """从 LLM 输出中提取 JSON 并解析为 PlanState"""
        # 尝试提取 JSON 块
        json_str = raw
        if "```json" in raw:
            start = raw.index("```json") + 7
            end = raw.index("```", start)
            json_str = raw[start:end].strip()
        elif "```" in raw:
            start = raw.index("```") + 3
            end = raw.index("```", start)
            json_str = raw[start:end].strip()

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            # 尝试用更宽松的方式：找第一个 { 到最后一个 }
            brace_start = raw.find("{")
            brace_end = raw.rfind("}")
            if brace_start >= 0 and brace_end > brace_start:
                try:
                    data = json.loads(raw[brace_start:brace_end + 1])
                except json.JSONDecodeError:
                    data = {}

        return PlanState(
            subgoals=data.get("subgoals", []),
            hypotheses=data.get("hypotheses", []),
            uncertainties=data.get("uncertainties", []),
            rejected_paths=data.get("rejected_paths", []),
            expected_tools=data.get("expected_tools", []),
        )

    @staticmethod
    def _extract_text(response) -> str:
        """从 SDK 响应中提取纯文本"""
        texts = []
        for block in response.content:
            if hasattr(block, 'type') and block.type == "text":
                texts.append(block.text)
            elif isinstance(block, dict) and block.get("type") == "text":
                texts.append(block.get("text", ""))
        return "\n".join(texts)

    # ── 轨迹记录（实际执行路径）──────────────────────────

    def record_step_start(self, tool_name: str, tool_input: dict):
        """记录工具执行开始"""
        if not self._enabled:
            return
        self._step_index += 1
        key = f"{tool_name}_{self._step_index}"
        self._pending_start[key] = time.time()

    def record_step_end(self, tool_name: str, tool_input: dict, result: str):
        """记录工具执行结束"""
        if not self._enabled:
            return

        # 找到对应的 start 记录
        key = f"{tool_name}_{self._step_index}"
        start_time = self._pending_start.pop(key, time.time())
        end_time = time.time()

        # 判断是否成功
        success = True
        result_str = str(result)
        if result_str.startswith("[错误]") or result_str.startswith("[工具执行失败]"):
            success = False
        if result_str.startswith("[权限拒绝]") or result_str.startswith("[用户取消操作]"):
            success = False

        step = TrajectoryStep(
            iteration=len(self._current_trajectory) + 1,
            tool_name=tool_name,
            tool_input=dict(tool_input),
            result_preview=result_str[:200],
            success=success,
            start_time=start_time,
            end_time=end_time,
        )
        self._current_trajectory.append(step)

    # ── 对比与融合 ──────────────────────────────────────

    def compare_and_learn(self, final_text: str) -> list[LearnedInsight]:
        """
        对比计划 vs 实际轨迹，提炼可迁移经验。

        #7 学习门槛：只在以下情况触发 LLM 对比（有学习价值时）：
          - 轨迹中出现过失败的工具调用
          - 实际使用的工具集与预期明显不同（Jaccard < 0.5）
          - 触发过 pitfall 检测（pending_recovery 曾被设置）
        平凡的"按计划成功"不值得花 LLM 对比调用。
        """
        if not self._enabled:
            return []

        plan = self._current_plan
        trajectory = self._current_trajectory

        if plan is None or not plan.subgoals:
            print("[SuperMemory] 无计划可对比，跳过学习")
            return []

        if not trajectory:
            print("[SuperMemory] 无轨迹数据，跳过学习")
            return []

        # ── #7 学习门槛判定 ──────────────────────────────
        failed_steps = [s for s in trajectory if not s.success]
        actual_tools = set(s.tool_name for s in trajectory)
        expected_tools = set(plan.expected_tools)
        # Jaccard 相似度
        if expected_tools:
            jaccard = len(actual_tools & expected_tools) / len(actual_tools | expected_tools)
        else:
            jaccard = 1.0
        tool_deviated = jaccard < 0.5

        had_pitfall = bool(self._pending_recovery)  # 本轮是否触发过 pitfall

        should_learn = bool(failed_steps) or tool_deviated or had_pitfall
        if not should_learn:
            print("[SuperMemory] 任务按计划完成，无需 LLM 对比（跳过学习以节省 token）")
            return []
        print(
            f"[SuperMemory] 触发学习: failed={len(failed_steps)}, "
            f"tool_deviated={tool_deviated}(jaccard={jaccard:.2f}), pitfall={had_pitfall}"
        )

        # 如果没有 router，只做本地分析
        if not self._router:
            return self._simple_compare(plan, trajectory, final_text)

        client = self._router.get_client()
        model_id = self._router.resolve_model_id()

        # 构建对比 prompt
        plan_json = json.dumps({
            "subgoals": plan.subgoals,
            "hypotheses": plan.hypotheses,
            "uncertainties": plan.uncertainties,
            "rejected_paths": plan.rejected_paths,
            "expected_tools": plan.expected_tools,
        }, ensure_ascii=False, indent=2)

        trajectory_json = json.dumps(
            [s.summary() for s in trajectory],
            ensure_ascii=False,
            indent=2,
        )

        prompt = f"""你是一个经验提炼助手。对比 agent 的计划和实际执行，提炼可迁移的经验。

## 原始计划（PlanState）
{plan_json}

## 实际执行轨迹（Trajectory）
{trajectory_json}

## 最终结果
{final_text[:500]}

请以 JSON 格式输出（只输出 JSON）：
```json
{{
  "subgoal_verdicts": [
    {{
      "subgoal": "子目标描述",
      "completed": true/false,
      "actual_steps": "实际做了什么",
      "deviation": "偏离计划的原因（如无偏离则为空字符串）",
      "was_rejection_correct": true/false
    }}
  ],
  "insights": [
    {{
      "task_pattern": "可泛化的任务模式（如：修改 YAML 配置文件）",
      "winning_strategy": "在这次执行中被验证成功的策略",
      "pitfall": "遇到的陷阱或失败点",
      "recovery": "如何恢复的",
      "tags": ["标签1", "标签2"]
    }}
  ],
  "overall_assessment": "整体评估，1-2 句话"
}}
```

注意：
- insights 只提炼真正有价值的经验，宁缺毋滥
- task_pattern 要能泛化到类似任务
- 如果所有子目标都按计划完成且无意外，insights 可以为空数组"""

        try:
            response = client.messages.create(
                model=model_id,
                max_tokens=2048,
                system="你是一个精确的经验提炼助手。只输出 JSON，不要任何解释。",
                messages=[{"role": "user", "content": prompt}],
            )

            raw = self._extract_text(response)
            data = self._parse_comparison_json(raw)

            # 构建 insights
            insights = []
            for item in data.get("insights", []):
                insight = LearnedInsight(
                    insight_id="",
                    session_id="",
                    created_at=datetime.now().isoformat(),
                    task_pattern=item.get("task_pattern", ""),
                    winning_strategy=item.get("winning_strategy", ""),
                    pitfall=item.get("pitfall", ""),
                    recovery=item.get("recovery", ""),
                    tags=item.get("tags", []),
                    plan_subgoals=plan.subgoals,
                    trajectory_summary="; ".join(s.summary() for s in trajectory),
                    final_outcome=final_text[:300],
                )
                insights.append(insight)

            print(f"[SuperMemory] 对比完成: {len(insights)} 条经验提炼, "
                  f"评估: {data.get('overall_assessment', '')[:80]}")

            return insights

        except Exception as e:
            print(f"[SuperMemory] 对比失败: {e}")
            return self._simple_compare(plan, trajectory, final_text)

    def _simple_compare(
        self, plan: PlanState, trajectory: list[TrajectoryStep], final_text: str
    ) -> list[LearnedInsight]:
        """
        无 LLM 时的简单对比（纯规则，作为 LLM 调用失败时的后备）。
        """
        insights = []

        # 检查 expected_tools vs actual tools
        expected = set(plan.expected_tools)
        actual = set(s.tool_name for s in trajectory)
        extra_tools = actual - expected
        missing_tools = expected - actual

        # 检查是否有失败的工具调用
        failed_steps = [s for s in trajectory if not s.success]

        # 检查 uncertainties 是否导致了问题
        uncertainty_hits = []
        for u in plan.uncertainties:
            for s in failed_steps:
                if any(word in s.result_preview.lower() for word in u.lower().split()[:3]):
                    uncertainty_hits.append(u)
                    break

        if extra_tools:
            insights.append(LearnedInsight(
                task_pattern="通用",
                winning_strategy=f"计划外的工具 {extra_tools} 被实际使用",
                pitfall=f"计划中未预期使用 {extra_tools}",
                recovery="agent 自主判断并使用了额外工具",
                tags=list(extra_tools),
                plan_subgoals=plan.subgoals,
                trajectory_summary="",
                final_outcome=final_text[:300],
            ))

        if failed_steps:
            for fs in failed_steps:
                insights.append(LearnedInsight(
                    task_pattern=f"执行 {fs.tool_name}",
                    winning_strategy="",
                    pitfall=f"{fs.tool_name} 执行失败: {fs.result_preview[:100]}",
                    recovery="需要人工检查",
                    tags=[fs.tool_name, "failed"],
                    plan_subgoals=plan.subgoals,
                    trajectory_summary=fs.summary(),
                    final_outcome="",
                ))

        if not insights:
            insights.append(LearnedInsight(
                task_pattern="通用",
                winning_strategy="计划与实际执行一致",
                pitfall="",
                recovery="",
                tags=["success", "no_deviation"],
                plan_subgoals=plan.subgoals,
                trajectory_summary="",
                final_outcome=final_text[:300],
            ))

        print(f"[SuperMemory] 简单对比完成: {len(insights)} 条经验（无 LLM 模式）")
        return insights

    def _parse_comparison_json(self, raw: str) -> dict:
        """解析对比 LLM 输出的 JSON"""
        json_str = raw
        if "```json" in raw:
            start = raw.index("```json") + 7
            end = raw.index("```", start)
            json_str = raw[start:end].strip()
        elif "```" in raw:
            start = raw.index("```") + 3
            end = raw.index("```", start)
            json_str = raw[start:end].strip()

        brace_start = json_str.find("{")
        brace_end = json_str.rfind("}")
        if brace_start >= 0 and brace_end > brace_start:
            try:
                return json.loads(json_str[brace_start:brace_end + 1])
            except json.JSONDecodeError:
                pass
        return {}

    # ── 存储 ────────────────────────────────────────────

    def store_insight(self, insight: LearnedInsight):
        """
        将经验保存到超级记忆（含 embedding 索引）。

        去重逻辑：先检索高相似度的已有 insight，命中时强化（合并
        winning_strategy、更新计数），而非新增副本。
        """
        if not self._enabled:
            return

        # 去重检索：相似度 ≥ 0.85 认为是同一类经验
        search_text = (
            f"{insight.task_pattern} {' '.join(insight.tags)} "
            f"{insight.winning_strategy} {insight.pitfall}"
        )
        duplicates = self._embedding.search(search_text, top_k=1, threshold=0.85)

        if duplicates:
            dup_id, sim, _ = duplicates[0]
            dup_path = self._insights_path / f"{dup_id}.json"
            if dup_path.exists():
                existing = self._dict_to_insight(self._read_json(dup_path))
                # 强化已有经验而非新建
                self._reinforce_insight(existing, insight, dup_path)
                return

        # 无近似经验 → 存新 insight
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20]
        insight.insight_id = f"insight_{ts}"
        insight.created_at = datetime.now().isoformat()

        self._embedding.index_insight(
            insight.insight_id,
            search_text,
            metadata={
                "task_pattern": insight.task_pattern,
                "tags": insight.tags,
                "created_at": insight.created_at,
                "success_rate": insight.success_rate,
            },
        )

        filepath = self._insights_path / f"{insight.insight_id}.json"
        self._write_json(filepath, self._insight_to_dict(insight))
        self._save_index()
        self._evict_low_survival()

        print(f"[SuperMemory] 💡 新经验已存储: {insight.task_pattern[:60]} "
              f"({insight.insight_id})")

    def _reinforce_insight(
        self,
        existing: "LearnedInsight",
        new: "LearnedInsight",
        filepath,
    ):
        """强化已有经验：LLM 合成精炼版（有 LLM 时）或机械拼接（后备）。"""
        if self._router and self._enabled:
            try:
                self._synthesize_insights(existing, new, filepath)
                return
            except Exception as e:
                print(f"[SuperMemory] 合成失败，回退拼接: {e}")

        # ── 后备：机械拼接 ────────────────────────────
        if new.winning_strategy and new.winning_strategy not in existing.winning_strategy:
            existing.winning_strategy = (
                existing.winning_strategy + " | " + new.winning_strategy
                if existing.winning_strategy
                else new.winning_strategy
            )
        if new.pitfall and new.pitfall not in existing.pitfall:
            existing.pitfall = (
                existing.pitfall + " | " + new.pitfall
                if existing.pitfall
                else new.pitfall
            )
        existing.tags = list(set(existing.tags + new.tags))
        existing.success_rate = 0.7 * existing.success_rate + 0.3 * new.success_rate
        existing.times_used += 1

        self._write_json(filepath, self._insight_to_dict(existing))
        self._embedding._metadata[existing.insight_id] = {
            "task_pattern": existing.task_pattern,
            "tags": existing.tags,
            "created_at": existing.created_at,
            "success_rate": existing.success_rate,
        }
        self._save_index()
        print(f"[SuperMemory] 🔄 已强化已有经验: {existing.task_pattern[:60]} "
              f"(success_rate={existing.success_rate:.2f})")

    def _synthesize_insights(
        self,
        existing: "LearnedInsight",
        new: "LearnedInsight",
        filepath,
    ):
        """用 LLM 将两条相似经验合成为一条精炼版。"""
        client = self._router.get_client()
        model_id = self._router.resolve_model_id()

        prompt = f"""合并以下两条相似经验，输出一条更精炼的版本。去除冗余，保留两条的精华。

A:
  任务模式: {existing.task_pattern}
  成功策略: {existing.winning_strategy}
  陷阱: {existing.pitfall or '(无)'}
  恢复: {existing.recovery or '(无)'}

B:
  成功策略: {new.winning_strategy}
  陷阱: {new.pitfall or '(无)'}
  恢复: {new.recovery or '(无)'}

输出 JSON:
```json
{{
  "task_pattern": "合并后的任务模式（≤30字）",
  "winning_strategy": "合并后的成功策略（≤100字）",
  "pitfall": "合并后的陷阱（≤60字，无则空字符串）",
  "recovery": "合并后的恢复方法（≤60字，无则空字符串）"
}}
```"""

        response = client.messages.create(
            model=model_id,
            max_tokens=256,
            system="你是一个精确的经验提炼助手。只输出 JSON。",
            messages=[{"role": "user", "content": prompt}],
        )

        raw = self._extract_text(response)
        data = self._parse_comparison_json(raw)

        # 用合成结果更新 existing
        existing.task_pattern = data.get("task_pattern", existing.task_pattern)
        existing.winning_strategy = data.get("winning_strategy", existing.winning_strategy)
        pitfall = data.get("pitfall", "")
        if pitfall:
            existing.pitfall = pitfall
        recovery = data.get("recovery", "")
        if recovery:
            existing.recovery = recovery
        existing.tags = list(set(existing.tags + new.tags))
        existing.success_rate = 0.7 * existing.success_rate + 0.3 * new.success_rate
        existing.times_used += 1

        self._write_json(filepath, self._insight_to_dict(existing))
        self._embedding._metadata[existing.insight_id] = {
            "task_pattern": existing.task_pattern,
            "tags": existing.tags,
            "created_at": existing.created_at,
            "success_rate": existing.success_rate,
        }
        self._save_index()
        print(f"[SuperMemory] 🧬 已合成精炼经验: {existing.task_pattern[:60]} "
              f"(success_rate={existing.success_rate:.2f})")

    # ── 声明性事实记忆（跨文件记忆的第一层+第二层）───────

    def store_fact(
        self,
        content: str,
        tags: list[str] | None = None,
        source: str = "agent",
        session_id: str = "",
    ) -> str:
        """
        存储一条声明性事实。

        Args:
            content: 事实内容（自然语言）
            tags: 检索标签
            source: 'agent' / 'auto-extract' / 'user'
            session_id: 来源会话 ID

        Returns:
            分配到的 fact_id 字符串
        """
        if not self._enabled or not content.strip():
            return ""

        tags = tags or []

        # 去重：语义模式用 embedding 搜索，hash 后备模式用精确内容比较
        content_lower = content.strip().lower()
        if self._embedding._use_hash_fallback:
            # hash 模式下直接遍历已有事实做精确去重
            for fp in self._facts_path.glob("fact_*.json"):
                try:
                    data = self._read_json(fp)
                    if data.get("content", "").strip().lower() == content_lower:
                        fact = self._dict_to_fact(data)
                        fact.times_recalled += 1
                        fact.importance = min(2.0, fact.importance + 0.05)
                        self._write_json(fp, self._fact_to_dict(fact))
                        if fact.fact_id in self._embedding._metadata:
                            self._embedding._metadata[fact.fact_id]["importance"] = fact.importance
                            self._save_index()
                        print(f"[SuperMemory] [PIN] 事实已存在，强化: {content[:60]}... ({fact.fact_id})")
                        return fact.fact_id
                except Exception:
                    continue
        else:
            existing = self._embedding.search(content, top_k=1, threshold=0.85)
            for dup_id, _, _ in existing:
                dup_path = self._facts_path / f"{dup_id}.json"
                if dup_path.exists():
                    data = self._read_json(dup_path)
                    fact = self._dict_to_fact(data)
                    fact.times_recalled += 1
                    fact.importance = min(2.0, fact.importance + 0.05)
                    self._write_json(dup_path, self._fact_to_dict(fact))
                    if dup_id in self._embedding._metadata:
                        self._embedding._metadata[dup_id]["importance"] = fact.importance
                        self._save_index()
                    print(f"[SuperMemory] [PIN] 事实已存在，强化: {content[:60]}... ({dup_id})")
                    return dup_id

        # 新事实
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20]
        fact = FactMemory(
            fact_id=f"fact_{ts}",
            content=content.strip(),
            tags=tags,
            created_at=datetime.now().isoformat(),
            session_id=session_id,
            source=source,
        )
        search_text = fact.search_text()

        self._embedding.index_insight(
            fact.fact_id,
            search_text,
            metadata={
                "type": "fact",
                "content_preview": content[:100],
                "tags": tags,
                "created_at": fact.created_at,
                "importance": fact.importance,
            },
        )

        fp = self._facts_path / f"{fact.fact_id}.json"
        self._write_json(fp, self._fact_to_dict(fact))
        self._save_index()
        self._evict_low_survival_facts()
        self._session_fact_ids.append(fact.fact_id)

        print(f"[SuperMemory] 📌 事实已存储: {content[:60]}... ({fact.fact_id})")
        return fact.fact_id

    def retrieve_facts(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[tuple["FactMemory", float]]:
        """
        检索与当前会话最相关的声明性事实。

        Returns:
            [(fact, weighted_score), ...] 按加权分降序
        """
        if not self._enabled:
            return []

        top_k = top_k or self._top_k
        threshold = threshold or self._threshold

        results = self._embedding.search(query, top_k=top_k * 2, threshold=threshold)

        facts = []
        for iid, sim_score, meta in results:
            fp = self._facts_path / f"{iid}.json"
            if not fp.exists():
                continue
            data = self._read_json(fp)
            fact = self._dict_to_fact(data)

            # 反馈回路：命中即回写计数
            fact.times_recalled += 1
            fact.importance = min(2.0, fact.importance + 0.05)
            self._write_json(fp, self._fact_to_dict(fact))

            importance_weight = min(1.3, 0.7 + 0.3 * fact.importance)
            weighted = sim_score * importance_weight

            if meta.get("low_confidence"):
                weighted *= 0.5

            facts.append((fact, weighted))

        facts.sort(key=lambda x: x[1], reverse=True)
        facts = facts[:top_k]

        return facts

    def _fact_to_dict(self, fact: "FactMemory") -> dict:
        return {
            "fact_id": fact.fact_id,
            "content": fact.content,
            "tags": fact.tags,
            "created_at": fact.created_at,
            "session_id": fact.session_id,
            "source": fact.source,
            "times_recalled": fact.times_recalled,
            "importance": fact.importance,
        }

    def _dict_to_fact(self, data: dict) -> "FactMemory":
        return FactMemory(
            fact_id=data.get("fact_id", ""),
            content=data.get("content", ""),
            tags=data.get("tags", []),
            created_at=data.get("created_at", ""),
            session_id=data.get("session_id", ""),
            source=data.get("source", "agent"),
            times_recalled=data.get("times_recalled", 0),
            importance=data.get("importance", 1.0),
        )

    def _evict_low_survival_facts(self):
        """淘汰 importance 最低的旧事实（而非 FIFO）。"""
        files = list(self._facts_path.glob("fact_*.json"))
        if len(files) <= self._max_facts:
            return

        scored = []
        for fp in files:
            try:
                data = self._read_json(fp)
                importance = data.get("importance", 1.0)
                times_recalled = data.get("times_recalled", 0)
                survival = importance * (1.0 + 0.5 * min(times_recalled, 20))
                scored.append((survival, fp))
            except Exception:
                scored.append((0.0, fp))

        scored.sort(key=lambda x: x[0])
        excess = len(files) - self._max_facts
        for _, fp in scored[:excess]:
            fid = fp.stem
            self._embedding.remove_insight(fid)
            fp.unlink()

        self._save_index()
        if excess > 0:
            print(f"[SuperMemory] 淘汰了 {excess} 条低价值事实（保留 {len(files) - excess} 条）")

    def _insight_to_dict(self, insight: LearnedInsight) -> dict:
        return {
            "insight_id": insight.insight_id,
            "session_id": insight.session_id,
            "created_at": insight.created_at,
            "task_pattern": insight.task_pattern,
            "winning_strategy": insight.winning_strategy,
            "pitfall": insight.pitfall,
            "recovery": insight.recovery,
            "tags": insight.tags,
            "success_rate": insight.success_rate,
            "times_used": insight.times_used,
            "plan_subgoals": insight.plan_subgoals,
            "trajectory_summary": insight.trajectory_summary,
            "final_outcome": insight.final_outcome,
        }

    def _dict_to_insight(self, data: dict) -> LearnedInsight:
        return LearnedInsight(
            insight_id=data.get("insight_id", ""),
            session_id=data.get("session_id", ""),
            created_at=data.get("created_at", ""),
            task_pattern=data.get("task_pattern", ""),
            winning_strategy=data.get("winning_strategy", ""),
            pitfall=data.get("pitfall", ""),
            recovery=data.get("recovery", ""),
            tags=data.get("tags", []),
            success_rate=data.get("success_rate", 1.0),
            times_used=data.get("times_used", 0),
            plan_subgoals=data.get("plan_subgoals", []),
            trajectory_summary=data.get("trajectory_summary", ""),
            final_outcome=data.get("final_outcome", ""),
        )

    # ── 检索 ────────────────────────────────────────────

    def retrieve_relevant(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
        min_success_rate: float = 0.3,
    ) -> list[tuple["LearnedInsight", float]]:
        """
        检索与当前任务最相关的历史经验。

        过滤成功率 < min_success_rate 的低质量经验（但至少保留 top_k 条）。
        命中时自动回写 times_used 计数（反馈回路）。
        排序权重 = 语义相似度 × 经验可信度（success_rate 加权）。

        Returns:
            [(insight, weighted_score), ...] 按加权分降序
        """
        if not self._enabled:
            return []

        top_k = top_k or self._top_k
        threshold = threshold or self._threshold

        results = self._embedding.search(query, top_k=top_k * 3, threshold=threshold)

        insights = []
        for iid, sim_score, meta in results:
            filepath = self._insights_path / f"{iid}.json"
            if not filepath.exists():
                continue
            data = self._read_json(filepath)
            insight = self._dict_to_insight(data)

            # 低质量过滤：成功率太低的先跳过（后面兜底）
            if insight.times_used >= 2 and insight.success_rate < min_success_rate:
                continue

            # 反馈回路：命中即回写 times_used
            insight.times_used += 1
            self._write_json(filepath, self._insight_to_dict(insight))

            # 加权分 = 相似度 × 可信度
            confidence = insight.success_rate
            weighted = sim_score * (0.7 + 0.3 * confidence)

            if meta.get("low_confidence"):
                weighted *= 0.5

            insights.append((insight, weighted))

        # 按加权分降序
        insights.sort(key=lambda x: x[1], reverse=True)

        # 兜底：如果过滤后不够 top_k，放宽门槛再补
        if len(insights) < top_k:
            # 从已跳过的低质量经验中补足（但排在后面）
            fallback = []
            for iid, sim_score, meta in results:
                filepath = self._insights_path / f"{iid}.json"
                if not filepath.exists():
                    continue
                data = self._read_json(filepath)
                insight = self._dict_to_insight(data)
                if insight.times_used >= 2 and insight.success_rate < min_success_rate:
                    weighted = sim_score * (0.7 + 0.3 * insight.success_rate)
                    if meta.get("low_confidence"):
                        weighted *= 0.5
                    fallback.append((insight, weighted * 0.5))  # 额外惩罚
            fallback.sort(key=lambda x: x[1], reverse=True)
            insights.extend(fallback)

        insights = insights[:top_k]

        if insights:
            mode = "hash" if self._embedding._use_hash_fallback else "semantic"
            top_score = insights[0][1]
            print(f"[SuperMemory] 🔍 检索到 {len(insights)} 条相关经验 "
                  f"(top weighted_score: {top_score:.3f}, mode: {mode})")

        return insights

    def format_for_prompt(
        self,
        insights: list[tuple["LearnedInsight", float]] | None = None,
        facts: list[tuple["FactMemory", float]] | None = None,
    ) -> str:
        """
        将检索到的经验和事实格式化为可注入 system prompt 的文本。

        Args:
            insights: retrieve_relevant() 的返回值（过程性经验）
            facts: retrieve_facts() 的返回值（声明性事实）

        Returns:
            格式化后的 Markdown 文本，无内容时返回空字符串。
        """
        insights = insights or []
        facts = facts or []

        if not insights and not facts:
            return ""

        lines = ["[SuperMemory]"]
        if facts:
            for fact, _ in facts:
                lines.append(f"F: {fact.content}")
        if insights:
            for insight, _ in insights:
                parts = [f"I: {insight.task_pattern}"]
                if insight.winning_strategy:
                    parts.append(f"do: {insight.winning_strategy}")
                if insight.pitfall:
                    parts.append(f"avoid: {insight.pitfall}")
                if insight.recovery:
                    parts.append(f"fix: {insight.recovery}")
                lines.append(" | ".join(parts))
        return "\n".join(lines)

    # ── 索引持久化 ──────────────────────────────────────

    def _save_index(self):
        """保存 embedding 索引到磁盘"""
        index_data = self._embedding.dump_index()
        self._write_json(self._index_path, index_data)

    def _load_index(self):
        """从磁盘恢复 embedding 索引"""
        if self._index_path.exists():
            try:
                index_data = self._read_json(self._index_path)
                self._embedding.load_index(index_data)
                print(f"[SuperMemory] 已加载索引: {self._embedding.size()} 条经验")
            except Exception as e:
                print(f"[SuperMemory] 索引加载失败: {e}，将重建")

    def _evict_low_survival(self):
        """淘汰 survival_score 最低的经验，而非最旧的（FIFO）。"""
        files = list(self._insights_path.glob("insight_*.json"))
        if len(files) <= self._max_insights:
            return

        now = datetime.now()
        scored = []
        for fp in files:
            try:
                data = self._read_json(fp)
                insight = self._dict_to_insight(data)
            except Exception:
                scored.append((0.0, fp))
                continue

            sr = insight.success_rate
            tu = insight.times_used
            try:
                created = datetime.fromisoformat(data.get("created_at", "2000-01-01"))
            except Exception:
                created = datetime(2000, 1, 1)
            days_ago = max(0, (now - created).days)
            recency = 1.0 / (1.0 + days_ago / 90)  # 90 天半衰
            survival = sr * (1.0 + 0.5 * min(tu, 20)) * recency
            scored.append((survival, fp))

        scored.sort(key=lambda x: x[0])
        excess = len(files) - self._max_insights
        for _, fp in scored[:excess]:
            iid = fp.stem
            self._embedding.remove_insight(iid)
            fp.unlink()
            print(f"[SuperMemory] 🗑️ 淘汰低价值经验: {iid}")

        self._save_index()
        if excess > 0:
            print(f"[SuperMemory] 淘汰了 {excess} 条低价值经验（保留 {len(files) - excess} 条）")

    # ── 会话重置 ────────────────────────────────────────

    def reset_session(self):
        """开始新会话时重置轨迹和计划。轨迹已在 on_agent_end 中保存。"""
        self._current_plan = None
        self._current_trajectory = []
        self._step_index = 0
        self._pending_start.clear()
        self._pending_recovery = ""
        self._session_fact_ids = []  # 重置本轮已存事实列表

    # ── 轨迹持久化 ──────────────────────────────────────

    def save_trajectory(self, session_id: str = ""):
        """
        将当前会话的完整轨迹持久化为 JSON 文件。

        存储内容：时间戳、用户首条消息摘要、计划、每一步工具调用详情。
        存储在 memory_data/super/trajectories/<session_id>.json
        """
        if not self._current_trajectory:
            return ""

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_id = session_id or f"traj_{ts}"
        safe_id = "".join(c for c in safe_id if c.isalnum() or c in "-_")

        steps = []
        for s in self._current_trajectory:
            steps.append({
                "iteration": s.iteration,
                "tool_name": s.tool_name,
                "tool_input": s.tool_input,
                "result_preview": s.result_preview[:500],
                "success": s.success,
                "duration_ms": s.duration_ms,
            })

        data = {
            "trajectory_id": safe_id,
            "created_at": datetime.now().isoformat(),
            "plan": {
                "subgoals": self._current_plan.subgoals if self._current_plan else [],
                "expected_tools": self._current_plan.expected_tools if self._current_plan else [],
                "uncertainties": self._current_plan.uncertainties if self._current_plan else [],
            },
            "steps": steps,
            "total_steps": len(steps),
            "failed_steps": sum(1 for s in steps if not s["success"]),
        }

        filepath = self._trajectories_path / f"{safe_id}.json"
        self._write_json(filepath, data)
        print(f"[SuperMemory] 📍 轨迹已保存: {safe_id}.json ({len(steps)} 步, "
              f"{data['failed_steps']} 失败)")

        self._cleanup_oldest_trajectories()
        return safe_id

    def list_trajectories(self, limit: int = 20) -> list[dict]:
        """列出最近的轨迹摘要"""
        files = sorted(
            self._trajectories_path.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        summaries = []
        for fp in files[:limit]:
            data = self._read_json(fp)
            summaries.append({
                "trajectory_id": data.get("trajectory_id", fp.stem),
                "created_at": data.get("created_at", ""),
                "total_steps": data.get("total_steps", 0),
                "failed_steps": data.get("failed_steps", 0),
                "subgoals": data.get("plan", {}).get("subgoals", []),
            })
        return summaries

    def load_trajectory(self, trajectory_id: str) -> dict | None:
        """加载某条轨迹的完整内容"""
        safe_id = "".join(c for c in trajectory_id if c.isalnum() or c in "-_")
        filepath = self._trajectories_path / f"{safe_id}.json"
        if not filepath.exists():
            return None
        return self._read_json(filepath)

    def _cleanup_oldest_trajectories(self):
        """清理超出上限的旧轨迹文件（默认保留 100 条）"""
        files = sorted(
            self._trajectories_path.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
        )
        max_traj = 100
        excess = len(files) - max_traj
        if excess > 0:
            for fp in files[:excess]:
                fp.unlink()
            print(f"[SuperMemory] 清理了 {excess} 条旧轨迹")

    def seed_insights(self, force: bool = False) -> int:
        """
        播种种子经验（如果超级记忆为空或 force=True）。

        Returns:
            播种的经验数量
        """
        from .seed_insights import seed_if_empty
        return seed_if_empty(self, force=force)

    @property
    def current_plan(self) -> PlanState | None:
        return self._current_plan

    @property
    def trajectory(self) -> list[TrajectoryStep]:
        return list(self._current_trajectory)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    # ── 错误恢复 ──────────────────────────────────────

    @property
    def pending_recovery(self) -> str:
        return self._pending_recovery

    def set_pending_recovery(self, hint: str):
        """设置待注入的恢复建议（在 pre_llm_call 中消费）"""
        self._pending_recovery = hint

    def consume_pending_recovery(self) -> str:
        """取出并清除待注入的恢复建议"""
        hint = self._pending_recovery
        self._pending_recovery = ""
        return hint

    # ── 显性化记忆提示（pending_memory_hint）────────────────

    def set_pending_memory_hint(self, hint: str):
        """设置待展示的记忆可用提示（在 pre_llm_call 中消费）"""
        self._pending_memory_hint = hint

    def get_pending_memory_hint(self) -> str:
        """获取当前待展示的记忆提示（不会清除，需手动 consume）"""
        return self._pending_memory_hint

    def consume_pending_memory_hint(self) -> str:
        """取出并清除待展示的记忆提示"""
        hint = self._pending_memory_hint
        self._pending_memory_hint = ""
        return hint

    # ── 辅助 ────────────────────────────────────────────

    @staticmethod
    def _read_json(filepath: Path) -> dict:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(filepath: Path, data: dict):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ── 反馈更新（#5）────────────────────────────────────

    def update_success_feedback(self, insight_id: str, success: bool):
        """
        外部调用：根据任务成败更新某条经验的 success_rate（EWMA α=0.3）。

        可在 on_agent_end 拿到最终 stop_reason 后调用，
        或在用户明确说"这次方案不对"时调用。
        """
        fp = self._insights_path / f"{insight_id}.json"
        if not fp.exists():
            return
        data = self._read_json(fp)
        insight = self._dict_to_insight(data)
        insight.success_rate = 0.7 * insight.success_rate + 0.3 * (1.0 if success else 0.0)
        self._write_json(fp, self._insight_to_dict(insight))
        # 同步 metadata
        if insight_id in self._embedding._metadata:
            self._embedding._metadata[insight_id]["success_rate"] = insight.success_rate
            self._save_index()

    # ── 动态 pitfall 同步（#8）───────────────────────────

    def sync_learned_pitfalls(self, min_success_rate: float = 0.7, min_times_used: int = 2):
        """
        将可信度足够高的 learned recovery 动态注册进 PITFALL_RECOVERY_TABLE，
        使其能在 post_tool_execute 时被硬触发（而非仅靠 embedding 软召回）。

        只注册满足 success_rate ≥ min_success_rate 且 times_used ≥ min_times_used 的经验。
        键名前缀 "learned:" 区分于内置条目。
        """
        registered = 0
        for fp in self._insights_path.glob("insight_*.json"):
            try:
                data = self._read_json(fp)
                insight = self._dict_to_insight(data)
            except Exception:
                continue

            if (insight.success_rate < min_success_rate
                    or insight.times_used < min_times_used
                    or not insight.pitfall
                    or not insight.recovery):
                continue

            key = f"learned:{fp.stem}"
            if key in PITFALL_RECOVERY_TABLE:
                continue  # 已注册

            # 从 pitfall 文本提取匹配关键词（取前 3 个有意义的词）
            keywords = [
                w for w in insight.pitfall.replace("【", "").replace("】", "").split()
                if len(w) >= 2
            ][:3]
            if not keywords:
                continue

            PITFALL_RECOVERY_TABLE[key] = {
                "key_patterns": keywords,
                "cause": insight.pitfall,
                "recovery": insight.recovery,
                "severity": "medium",
                "learned": True,  # 标记来源
            }
            registered += 1

        if registered:
            print(f"[SuperMemory] 📌 已将 {registered} 条 learned recovery 注册进 pitfall 表")
        return registered

    def __repr__(self) -> str:
        fact_count = len(list(self._facts_path.glob("fact_*.json")))
        insight_count = len(list(self._insights_path.glob("insight_*.json")))
        return (
            f"SuperMemoryManager(enabled={self._enabled}, "
            f"insights={insight_count}, facts={fact_count}, "
            f"steps={len(self._current_trajectory)})"
        )
