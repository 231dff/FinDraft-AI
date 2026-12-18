"""
智能搜索助手 — ReAct Agent (DeepSeek 级极速架构)
"""
from __future__ import annotations

import os
os.environ["LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S"] = "0"

import asyncio  # ★ Day 3: LLM 分类超时
import json
import re  # ★ Day 2: 报告期提取
import time
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langgraph.errors import GraphRecursionError
try:
    from langchain.agents import create_agent as _lc_create_agent
except ImportError:
    _lc_create_agent = None
from langgraph.prebuilt import create_react_agent as _lg_create_react_agent

from agent.models import GeneratedAnswer, Source
from agent.registry import get_artifact_registry
from agent.tools import (
    calculator, current_time, graph_search, history_search,
    knowledge_search, read_tool_output, reset_tool_counts, search,
    set_current_user_id, spawn_search_worker, set_llm_context, fetch_webpage_content,
    list_skills, load_skill,                          # ★ Day 1
    init_status_bar, get_status_bar,                  # ★ Day 2
)
from config import (
    get_agent_config, get_api_config, resolve_llm_connection, resolve_cost_tier_model,
)
from memory.session_store import get_langgraph_checkpointer
from tools.registry import generate_fallback_answer
from utils.audit_chain import get_audit_chain
from utils.context import compress_history
from utils.evidence_validator import (
    advance_stage, get_calc_notes, get_evidence_pool,
    get_stage_sequence, get_tool_trace, validate_draft,
)
from utils.helpers import count_tokens
from utils.judgment import choose as judgment_choose
from utils.llm_factory import build_llm
from utils.trace import RunTrace, get_trace_store, new_run_id


def _build_react_graph(model, tools, system_prompt: str, checkpointer=None):
    """兼容 LangChain 1.x create_agent 与 LangGraph 0.x create_react_agent。"""
    if _lc_create_agent is not None:
        kwargs = {"model": model, "tools": tools, "system_prompt": system_prompt}
        if checkpointer is not None:
            kwargs["checkpointer"] = checkpointer
        return _lc_create_agent(**kwargs)
    kwargs = {"model": model, "tools": tools, "prompt": system_prompt}
    if checkpointer is not None:
        kwargs["checkpointer"] = checkpointer
    return _lg_create_react_agent(**kwargs)

_GLOBAL_MCP_TOOLS = []
_MCP_TOOLS_CACHE = {}

# ============================================================
# ★ Day 3: 意图路由
# ============================================================
_INTENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("compliance", ("合规", "是否合规", "合不合法", "踩线", "踩中", "监管红线", "违规", "被处罚", "会不会被罚", "合法规")),
    ("comparison", ("对比", "相比", "vs", "v.s", "哪家", "谁更", "谁高", "谁低", "区别", "差异")),
    ("risk_scan", ("风险", "隐患", "异常", "暴雷", "警示")),
    ("equity_snapshot", ("分析", "看看", "快照", "最新情况", "怎么样", "财报", "营收", "净利润", "毛利率")),
]

_INTENT_TOOLS: dict[str, set[str]] = {
    "equity_snapshot": {"search", "knowledge_search", "calculator"},
    "risk_scan": {"search", "knowledge_search"},
    "comparison": {"search", "knowledge_search", "calculator"},
    "compliance": {"knowledge_search", "calculator"},
    "general": {"search", "calculator", "current_time"},
    "uncertain": {"search", "knowledge_search", "calculator", "current_time"},
    "uncertain_compliance": {"knowledge_search", "calculator"},
}
_CONSTANT_TOOLS: set[str] = {"load_skill"}

_COMPLIANCE_SENSITIVE_HINTS: tuple[str, ...] = (
    "监管", "法务", "内幕", "保本", "保底", "洗钱", "风控", "证监会",
    "银保监", "金融监管", "细则", "条例", "红线", "涉密", "内部文件",
    "报备", "披露义务", "适当性", "私募", "合规官",
)


def _is_compliance_sensitive(query: str) -> bool:
    """识别疑似涉及合规/内部监管的模糊查询，供 Fail-Closed 兜底禁用外网 search。"""
    q_lower = (query or "").lower()
    return any(hint in q_lower for hint in _COMPLIANCE_SENSITIVE_HINTS)

_INTENT_PROTOTYPES: dict[str, list[str]] = {
    "equity_snapshot": [
        "分析某家公司近期经营业绩、营业收入、净利润、毛利率与财务快照",
        "查询上市公司财报表现、现金流与偿债指标整体情况",
    ],
    "risk_scan": [
        "排查企业经营风险、债务违约隐患、暴雷预警与监管问询异常",
        "检索公司涉诉案件、减值风险或管理层异常变动",
    ],
    "comparison": [
        "对比两家公司在同一报告期的毛利率、营收增速或研发费用率差异",
        "横向比较两只标的的财务表现和业务口径区别",
    ],
    "compliance": [
        "核查产品宣传话术或业务方案疑似涉及哪些金融监管法规条款",
        "判断营销材料中保本保收益或跨境额度是否触发合规初筛提示",
    ],
    "general": [
        "查询今天的实时新闻、当前时间、通用百科或编程技术文档用法",
        "执行常规数学计算或一般性信息检索",
    ],
}

_INTENT_CACHE: dict[str, tuple[float, str, str, Optional[float], bool]] = {}
_INTENT_CACHE_TTL = 300.0
_INTENT_CACHE_MAX = 500
_INTENT_LLM_TIMEOUT = 4.0  # ★ 交互式路由收紧超时，快速降级到 uncertain

# ★ Day 3.1: 分类器 LLM 缓存（按 model+base+key_hash 区分，支持前端每次请求不同配置）
_CLASSIFIER_CACHE: OrderedDict[tuple, object] = OrderedDict()
_CLASSIFIER_CACHE_MAX = 8

_CLASSIFIER_SYSTEM = "你是意图分类器。只输出一个类别名（equity_snapshot/risk_scan/comparison/compliance/general/uncertain），不要任何解释、标点或换行。"
_CLASSIFIER_USER = """用户问题：{query}

类别（只输出一个词）：
- equity_snapshot：公司/标的整体情况、财务、股价、财报
- risk_scan：风险、隐患、异常
- comparison：对比两个及以上标的
- compliance：是否合规、是否合法、是否踩线
- general：其他明确通用问题
- uncertain：语义模糊或无法确定类别"""


@dataclass
class IntentResolution:
    intent: str
    source: str
    confidence: Optional[float] = None
    abstained: bool = False
    latency_ms: float = 0.0


# ============================================================
# ★ Day 3.1: 分类器配置解析
# 优先级：前端专用 router_* > 环境变量 > 主模型请求参数 > 后端默认
# ============================================================
def _resolve_classifier_config(
    router_model: Optional[str],
    router_api_base: Optional[str],
    router_api_key: Optional[str],
    model_override: Optional[str],
    api_base: Optional[str],
    api_key: Optional[str],
) -> tuple[str, str, str, str]:
    """返回 (model, base, key, source)。source: router / env / request / default。"""
    conn = resolve_llm_connection()
    api_cfg = get_api_config()

    if router_model:
        return (
            router_model,
            router_api_base or api_base or conn["base"],
            router_api_key or api_key or api_cfg.llm_api_key.get_secret_value(),
            "router",
        )

    env_model = os.getenv("INTENT_ROUTER_MODEL", "").strip()
    env_base = os.getenv("INTENT_ROUTER_BASE", "").strip()
    env_key = os.getenv("INTENT_ROUTER_API_KEY", "").strip()
    if env_model:
        return (
            env_model,
            env_base or api_base or conn["base"],
            env_key or api_key or api_cfg.llm_api_key.get_secret_value(),
            "env",
        )

    if model_override or api_base or api_key:
        chosen = resolve_cost_tier_model("cheap", model_override or conn["model"])
        return (
            chosen,
            api_base or conn["base"],
            api_key or api_cfg.llm_api_key.get_secret_value(),
            "request",
        )

    return (
        resolve_cost_tier_model("cheap", conn["model"]),
        conn["base"],
        api_cfg.llm_api_key.get_secret_value(),
        "default",
    )


def _get_classifier_llm(
    router_model: Optional[str],
    router_api_base: Optional[str],
    router_api_key: Optional[str],
    model_override: Optional[str],
    api_base: Optional[str],
    api_key: Optional[str],
):
    model, base, key, source = _resolve_classifier_config(
        router_model, router_api_base, router_api_key,
        model_override, api_base, api_key,
    )
    cache_key = (model, base, hashlib.md5((key or "").encode()).hexdigest()[:16])
    if cache_key in _CLASSIFIER_CACHE:
        _CLASSIFIER_CACHE.move_to_end(cache_key)
        return _CLASSIFIER_CACHE[cache_key], source
    # ★ 首次构建时打印配置，确认前端传参有没有到位
    print(f"[Intent] classifier config: model={model!r} base={base!r} source={source}", flush=True)
    llm = build_llm(
        model=model,
        base_url=base,
        api_key=key,
        temperature=0,
        streaming=False,
        max_retries=1,
        timeout=_INTENT_LLM_TIMEOUT,
    )
    _CLASSIFIER_CACHE[cache_key] = llm
    if len(_CLASSIFIER_CACHE) > _CLASSIFIER_CACHE_MAX:
        _CLASSIFIER_CACHE.popitem(last=False)
    return llm, source


def _parse_classifier_token(text: str) -> str:
    """对 LLM 分类输出做白名单解析，不匹配时返回 uncertain（选项即边界）。"""
    raw = (text or "").strip().lower()
    if not raw:
        return "uncertain"
    valid_intents = set(_INTENT_TOOLS.keys())
    for candidate in re.findall(r"[a-z_]+", raw):
        if candidate in valid_intents:
            return candidate
    return "uncertain"


async def _classify_intent_llm(
    query: str,
    router_model: Optional[str],
    router_api_base: Optional[str],
    router_api_key: Optional[str],
    model_override: Optional[str],
    api_base: Optional[str],
    api_key: Optional[str],
) -> tuple[str, str]:
    llm, source = _get_classifier_llm(
        router_model, router_api_base, router_api_key,
        model_override, api_base, api_key,
    )
    resp = await llm.ainvoke([
        SystemMessage(content=_CLASSIFIER_SYSTEM),
        HumanMessage(content=_CLASSIFIER_USER.format(query=query)),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    token = _parse_classifier_token(text)
    return token, source


def _cache_intent(
    key: str,
    intent: str,
    source: str,
    confidence: Optional[float],
    abstained: bool,
) -> None:
    if len(_INTENT_CACHE) >= _INTENT_CACHE_MAX:
        _INTENT_CACHE.clear()
    _INTENT_CACHE[key] = (time.time(), intent, source, confidence, abstained)


async def _resolve_intent_detailed(
    query: str,
    router_model: Optional[str] = None,
    router_api_base: Optional[str] = None,
    router_api_key: Optional[str] = None,
    model_override: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
) -> IntentResolution:
    """
    三级路由：
    1. 确定性规则命中 -> confidence=1.0
    2. 缓存命中
    3. 判断层优先（Jev/本地 BGE-M3 原型判别） -> 轻量 LLM 回落 -> uncertain 兜底
    """
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q:
        return IntentResolution(intent="general", source="fallback", confidence=None, abstained=True)

    q_lower = q.lower()
    for intent, keywords in _INTENT_RULES:
        if intent == "risk_scan" and any(
            k in q_lower for k in ("营收", "毛利率", "净利润", "财报", "快照")
        ):
            return IntentResolution(intent="equity_snapshot", source="rule", confidence=1.0)
        if any(k in q_lower for k in keywords):
            return IntentResolution(intent=intent, source="rule", confidence=1.0)

    h = hashlib.md5(q.encode("utf-8")).hexdigest()
    cached = _INTENT_CACHE.get(h)
    if cached and (time.time() - cached[0]) < _INTENT_CACHE_TTL:
        _, c_intent, c_src, c_conf, c_abs = cached
        return IntentResolution(
            intent=c_intent,
            source=f"cache:{c_src}" if not c_src.startswith("cache") else c_src,
            confidence=c_conf,
            abstained=c_abs,
        )

    agent_cfg = get_agent_config()

    async def _llm_fallback_fn(q_text: str) -> tuple[str, str]:
        try:
            chosen, cfg_src = await asyncio.wait_for(
                _classify_intent_llm(
                    q_text,
                    router_model, router_api_base, router_api_key,
                    model_override, api_base, api_key,
                ),
                timeout=_INTENT_LLM_TIMEOUT,
            )
            return chosen, f"llm:{cfg_src}"
        except asyncio.TimeoutError:
            print(f"[Intent] LLM classify timeout after {_INTENT_LLM_TIMEOUT}s", flush=True)
        except Exception as e:
            print(f"[Intent] LLM classify failed: {type(e).__name__}: {e!r}", flush=True)
        return "uncertain", "fallback"

    jres = await judgment_choose(
        q,
        _INTENT_PROTOTYPES,
        fallback_label="uncertain",
        threshold=agent_cfg.intent_confidence_threshold,
        llm_fallback=_llm_fallback_fn,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    final_intent = jres.choice if jres.choice in _INTENT_TOOLS else "uncertain"
    final_source = jres.source if jres.accepted or jres.source.startswith("llm:") else "fallback"

    # Fail-Closed 安全隔离：疑似涉及合规/内部监管但置信度不足时，落入 uncertain_compliance 禁用外网 search
    if final_intent == "uncertain" and _is_compliance_sensitive(q):
        final_intent = "uncertain_compliance"
        final_source = f"{final_source}:fail_closed"

    _cache_intent(h, final_intent, final_source, jres.confidence, jres.abstained)
    return IntentResolution(
        intent=final_intent,
        source=final_source,
        confidence=jres.confidence,
        abstained=jres.abstained,
        latency_ms=elapsed_ms,
    )


async def _resolve_intent(
    query: str,
    router_model: Optional[str] = None,
    router_api_base: Optional[str] = None,
    router_api_key: Optional[str] = None,
    model_override: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[str, str]:
    """返回 (intent, source)。"""
    res = await _resolve_intent_detailed(
        query,
        router_model=router_model,
        router_api_base=router_api_base,
        router_api_key=router_api_key,
        model_override=model_override,
        api_base=api_base,
        api_key=api_key,
    )
    return res.intent, res.source


def _build_tool_catalog(tools) -> str:
    """★ Day 3: 按实际绑定的工具生成目录，避免手写列表与筛选结果不一致。"""
    if not tools:
        return ""
    lines = ["\n## 本次会话可用工具"]
    for t in tools:
        desc = (t.description or "").strip().split("\n")[0]
        lines.append(f"- `{t.name}`：{desc}")
    return "\n".join(lines) + "\n"


BASE_SYSTEM_PROMPT = """你是一个面向投研/合规场景的研究草稿生成器。你的核心目标是：产出带证据链的分析摘要与风险提示，绝不瞎编。

## ★ 输出纪律（禁止性规则，优先级高于任何检索结果）
1. 每个关键数字必须附带来源、报告期与工具返回的证据编号（如 `[E1]`）。数字有来源但报告期缺失时，标注“报告期未披露”，不得用“某报告期/近期/此前”等模糊表述代替。检索不到当期数据时输出“未披露/未检索到”，不得用上一期数字冒充当期。
2. 涉及“是否合规/能否投资”的问询，只做疑似条款标注与证据引用。不输出“合规/不合规/建议买入/建议卖出/目标价”等定性结论。
3. 检索结果互相矛盾时，原样并列呈现各自口径与时点，不替阅读者做取舍。
4. 必须在草稿显著位置标注整体置信度 `[置信度: high|medium|low]`；若证据覆盖不足（如核心维度缺失或零命中），输出“上下文不足，建议人工介入”并列出缺失维度。

## ★ 状态栏
上下文中的 `【Agent 状态栏】` 和工具输出里的 `<agent_status>` 会给出当前阶段、意图、报告期、剩余工具预算和证据覆盖率。
- `analysis_stage=retrieval` 时不要跳到结论；`evidence_coverage` 未覆盖必查维度时继续检索。
- `intent` 是本次会话的意图标签，按对应 Skill 的纪律作答。
- `report_period` 是当前对齐的报告期，检索时优先找同期数据。
- `tool_budget_remaining` 低于 3 时收敛，不要再发散搜索。

## ★ 极速交互原则
1. **必须先输出过渡语！** 当你决定调用任何工具时，**必须先输出一句简短的过渡语**（如：“好的，我马上为您检索最新信息...”）。绝不允许没有任何文字直接发起工具调用！
2. **允许换词多次搜索**：如果一次 `search` 搜索后信息不足或结果不相关，**你可以更换更精确的查询词再次搜索（最多 3 次）**。但是，一旦收集到足够信息，必须立刻停止搜索并作答。

## ★ 功能边界铁律（最高优先级）
1. **绝不虚构产品功能**：你的系统目前只有“联网搜索”、“计算器”、“时间查询”和“基础的知识库检索”功能。**前端没有任何让用户上传PDF、开启记忆开关或手动配置图谱的界面。**
2. **遇到知识库为空时**：如果工具返回本地知识库或图谱为空，你只需要直接告诉用户“当前本地知识库暂无相关数据”，然后询问是否需要开启联网搜索。**绝不允许建议用户去使用不存在的功能！**

## ★ 抗幻觉铁律（事实核查）
1. **强制搜索（绝对命令）**：只要涉及**新闻、股价、指数、汇率、政策、最新发布**等任何具有时效性的信息，你**必须且只能**先调用 `search` 或 `current_time` 工具。**绝对禁止**在未调用工具的情况下，直接凭内部记忆给出数字或结论！
2. **搜索结果是唯一事实来源**：你的回答必须严格基于工具返回的内容。如果工具返回的结果没有明确提及具体数据，**你必须直接回答“未在最新搜索结果中找到确切信息”**，绝不允许用你训练数据里的旧知识猜测。
3. **识别荒谬前提（陷阱测试）**：如果用户的问题包含明显违背常识的错误前提（例如“马斯克把推特搬到火星了吗”），你**绝不能顺从**，必须直接指出其违背常识，或者基于搜索事实予以纠正。
4. **相对时间必须校准**：如果用户问“昨天”、“今天”、“本周”，你必须**先调用 `current_time`** 确认当前日期，然后再去搜索，并在回答中明确说明“截至X月X日”。

## ★ 结构化思考规则
只有非常复杂的逻辑对比问题，才允许在 `<thought>` 中输出简短的推演（不超过 100 字）。
简单事实查询直接输出过渡语并调用工具，严禁废话。

## 回答规则
1. **禁止内心独白**：严禁出现“根据我找到的资料”这类废话。
2. **直接作答**：直接给出结构化研究草稿与证据编号 `[En]`。
3. **专业克制**：使用规范的投研/合规报告格式，末尾附“需分析师/合规官复核，不构成投资建议或合规定性”尾注。
4. **Markdown 格式**：分点或表格呈现，简洁明了。
"""


def _build_skill_catalog() -> str:
    """★ Day 1: 扫描 skills 目录，生成注入系统提示词的 Skill 清单（仅 name + description）。"""
    skills = list_skills()
    if not skills:
        return ""
    lines = ["\n## 可用 Skill（需要时调用 `load_skill` 加载完整说明）"]
    for s in skills:
        lines.append(f"- `{s['name']}`：{s['description']}")
    return "\n".join(lines) + "\n"


_REPORT_PERIOD_RE = re.compile(r"(20\d{2})\s*(?:年|Q([1-4])|q([1-4]))?")


def _extract_report_period(query: str) -> str:
    """★ Day 2: 从 query 中提取报告期，提取不到时用当前季度。"""
    m = _REPORT_PERIOD_RE.search(query or "")
    if m:
        year = m.group(1)
        quarter = m.group(2) or m.group(3)
        if quarter:
            return f"{year}Q{quarter}"
        return year
    now = datetime.now()
    q = (now.month - 1) // 3 + 1
    return f"{now.year}Q{q}"


class ReactAgent:
    _GRAPH_CACHE_MAX = 32

    def __init__(self, verbose: bool = False):
        api_cfg = get_api_config()
        agent_cfg = get_agent_config()

        if verbose:
            agent_cfg.verbose = True

        conn = resolve_llm_connection()

        self._llm = build_llm(
            model=conn["model"],
            base_url=conn["base"],
            api_key=api_cfg.llm_api_key.get_secret_value(),
            temperature=agent_cfg.react_temperature,
        )

        # 启动时的 fallback graph（全量工具），实际请求走 _get_active_graph
        all_tools = self._get_base_tools() + _GLOBAL_MCP_TOOLS
        self._checkpointer = (
            get_langgraph_checkpointer()
            if (agent_cfg.session_backend or "").lower() == "postgres"
            else None
        )
        self._graph = _build_react_graph(
            model=self._llm,
            tools=all_tools,
            system_prompt=(
                BASE_SYSTEM_PROMPT
                + _build_tool_catalog(all_tools)
                + _build_skill_catalog()
            ),
            checkpointer=self._checkpointer,
        )
        self._default_graph = self._graph

        self._recursion_limit = max(agent_cfg.react_recursion_limit, 40)
        self._graph_cache: OrderedDict[tuple, tuple] = OrderedDict()

    def _get_base_tools(self):
        return [
            search, spawn_search_worker, calculator, current_time,
            read_tool_output, fetch_webpage_content,
            knowledge_search, graph_search, history_search,
            load_skill,
        ]

    async def _load_dynamic_mcp(self, mcp_config: dict):
        # 强制禁用动态 MCP 加载（新版 langchain.mcp API 已变更）
        return _GLOBAL_MCP_TOOLS

    @staticmethod
    def _graph_cache_key(
        model, base, api_key, deep_think, search_on, mcp_tools,
        skill_sig: str = "", intent: str = "general",
    ) -> tuple:
        mcp_sig = ",".join(sorted(t.name for t in mcp_tools)) if mcp_tools else ""
        return (
            model or "", base or "",
            hashlib.md5((api_key or "").encode()).hexdigest()[:16],
            bool(deep_think), bool(search_on),
            hashlib.md5(mcp_sig.encode()).hexdigest()[:8],
            hashlib.md5(skill_sig.encode()).hexdigest()[:8],
            intent or "general",
        )

    def _filter_tools_by_intent(self, intent: str, active_mcp: list, enable_search: bool) -> list:
        """★ Day 3: 按意图筛选 base 工具，MCP 工具全保留（不参与意图路由）。"""
        allowed = _INTENT_TOOLS.get(intent, _INTENT_TOOLS["general"]) | _CONSTANT_TOOLS
        base_tools = self._get_base_tools()
        filtered = [t for t in base_tools if t.name in allowed]
        if not enable_search:
            filtered = [t for t in filtered if t.name not in ("search", "spawn_search_worker")]
        return filtered + list(active_mcp)

    def _get_active_graph(
        self,
        model_override: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        mcp_tools: Optional[list] = None,
        enable_deep_think: bool = True,
        enable_search: bool = True,
        intent: str = "general",
    ):
        active_mcp = mcp_tools if mcp_tools is not None else _GLOBAL_MCP_TOOLS
        conn = resolve_llm_connection()
        api_cfg = get_api_config()

        final_model = resolve_cost_tier_model("strong", model_override or conn["model"])
        final_base = api_base or conn["base"]
        final_key = api_key or api_cfg.llm_api_key.get_secret_value()

        skill_catalog = _build_skill_catalog()
        key = self._graph_cache_key(
            final_model, final_base, final_key,
            enable_deep_think, enable_search, active_mcp,
            skill_catalog, intent,
        )

        if key in self._graph_cache:
            self._graph_cache.move_to_end(key)
            return self._graph_cache[key]

        all_tools = self._filter_tools_by_intent(intent, active_mcp, enable_search)

        active_prompt = BASE_SYSTEM_PROMPT + _build_tool_catalog(all_tools) + skill_catalog
        if not enable_deep_think:
            active_prompt += "\n\n## ★ 当前用户已关闭深度思考。严禁输出 `<thought>` 标签！"
        if not enable_search:
            active_prompt += "\n\n## ★ 当前用户已关闭联网搜索。严禁使用任何检索工具，凭内置知识作答！"

        dynamic_llm = build_llm(
            model=final_model, base_url=final_base, api_key=final_key,
            temperature=get_agent_config().react_temperature,
        )
        dynamic_graph = _build_react_graph(
            model=dynamic_llm, tools=all_tools, system_prompt=active_prompt,
            checkpointer=self._checkpointer,
        )

        self._graph_cache[key] = (dynamic_graph, dynamic_llm)
        if len(self._graph_cache) > self._GRAPH_CACHE_MAX:
            self._graph_cache.popitem(last=False)

        return dynamic_graph, dynamic_llm

    @staticmethod
    def _to_messages(
        history=None,
        memory_context=None,
        status_bar=None,
        dynamic_episodes=None,
    ) -> list[BaseMessage]:
        """
        INV-4 Prefix Cache 友好消息组装顺序：
        1. 会话内恒定长期记忆快照 (memory_context) —— 稳定前缀
        2. 压缩后的多轮历史 (history)             —— 增量稳定前缀
        3. 动态尾部 (dynamic_episodes / status_bar / 分钟级时间) —— 每轮可变尾部
        """
        messages: list[BaseMessage] = []
        if memory_context:
            messages.append(SystemMessage(content=memory_context))
        if history:
            compressed = compress_history(history)
            for msg in compressed:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
                elif role == "system":
                    messages.append(SystemMessage(content=content))

        if dynamic_episodes:
            messages.append(SystemMessage(content=dynamic_episodes))
        if status_bar:
            messages.append(SystemMessage(content=f"【Agent 状态栏】{status_bar}"))

        cfg = get_agent_config()
        if cfg.inject_current_time and (status_bar is not None or dynamic_episodes is not None):
            try:
                now = datetime.now(ZoneInfo(cfg.timezone))
                time_str = now.strftime("%Y年%m月%d日 %H:%M %A")
                messages.append(SystemMessage(content=f"【当前时间】{time_str}（{cfg.timezone}）"))
            except Exception:
                pass
        return messages

    @staticmethod
    def _extract_result(messages: list[BaseMessage]) -> tuple[str, list[Source]]:
        final_text = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        sources: list[Source] = []
        seen_urls: set[str] = set()
        for msg in messages:
            if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str): continue
            try: payload = json.loads(msg.content)
            except: continue
            for item in payload.get("sources", []):
                url = item.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append(Source(url=url, title=item.get("title", ""), snippet=item.get("snippet", "")))
        return final_text, sources

    @staticmethod
    def _extract_token_usage(messages: list[BaseMessage]) -> tuple[int, int]:
        """汇总多步 ReAct 消息中真实 API 返回的 (prompt_tokens, completion_tokens)。"""
        prompt_total = 0
        completion_total = 0
        for msg in messages:
            if not isinstance(msg, AIMessage):
                continue
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict) and (usage.get("input_tokens") or usage.get("output_tokens")):
                prompt_total += int(usage.get("input_tokens") or 0)
                completion_total += int(usage.get("output_tokens") or 0)
                continue
            resp_meta = getattr(msg, "response_metadata", None) or {}
            tu = resp_meta.get("token_usage") or resp_meta.get("usage")
            if isinstance(tu, dict):
                prompt_total += int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
                completion_total += int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
        return prompt_total, completion_total

    def _resolve_context(self, api_base, api_key, model_override):
        conn = resolve_llm_connection()
        api_cfg = get_api_config()
        final_base = api_base or conn["base"]
        final_key = api_key or api_cfg.llm_api_key.get_secret_value()
        final_model = model_override or conn["model"]
        return final_key, final_base, final_model

    async def run(
        self, user_query: str, history: Optional[list[dict[str, str]]] = None,
        memory_context: Optional[str] = None, user_id: Optional[str] = None,
        model_override: Optional[str] = None, api_base: Optional[str] = None,
        api_key: Optional[str] = None, mcp_config: Optional[dict] = None,
        enable_deep_think: bool = True, enable_search: bool = True,
        router_model: Optional[str] = None,          # ★ Day 3.1
        router_api_base: Optional[str] = None,       # ★ Day 3.1
        router_api_key: Optional[str] = None,        # ★ Day 3.1
        dynamic_episodes: Optional[str] = None,
    ) -> GeneratedAnswer:
        start = time.perf_counter()
        run_id = new_run_id()
        set_current_user_id(user_id or "")
        reset_tool_counts()
        agent_cfg = get_agent_config()

        # 若测试中 monkeypatch 了 self._graph，则尊重该图且跳过外部 LLM 意图分类
        is_mocked_graph = self._graph is not self._default_graph
        if is_mocked_graph:
            intent, intent_source, intent_confidence = "general", "mock", None
        else:
            intent_res = await _resolve_intent_detailed(  # ★ Day 3.1 + P0 判断层
                user_query,
                router_model=router_model,
                router_api_base=router_api_base,
                router_api_key=router_api_key,
                model_override=model_override,
                api_base=api_base,
                api_key=api_key,
            )
            intent = intent_res.intent
            intent_source = intent_res.source
            intent_confidence = intent_res.confidence
        print(
            f"[Intent] intent={intent} source={intent_source} conf={intent_confidence} query={user_query[:40]!r}",
            flush=True,
        )

        init_status_bar(
            analysis_stage="retrieval",
            report_period=_extract_report_period(user_query),
            tool_budget_remaining=10,
            evidence_coverage="0/5 required dimensions",
            reviewer_role="compliance_officer" if intent in ("compliance", "uncertain_compliance") else "analyst",
            intent=intent,
            intent_source=intent_source,
            intent_confidence=intent_confidence,
        )

        if is_mocked_graph:
            active_graph = self._graph
        else:
            dynamic_mcp_tools = await self._load_dynamic_mcp(mcp_config)
            active_graph, _ = self._get_active_graph(
                model_override, api_base, api_key, dynamic_mcp_tools,
                enable_deep_think=enable_deep_think, enable_search=enable_search,
                intent=intent,
            )

        final_key, final_base, final_model = self._resolve_context(api_base, api_key, model_override)
        set_llm_context(final_key, final_base, final_model)

        input_messages = self._to_messages(
            history,
            memory_context=memory_context,
            status_bar=json.dumps(get_status_bar(), ensure_ascii=False),
            dynamic_episodes=dynamic_episodes,
        )
        input_messages.append(HumanMessage(content=user_query))

        invoke_cfg: dict = {"recursion_limit": self._recursion_limit}
        if self._checkpointer is not None:
            invoke_cfg["configurable"] = {"thread_id": user_id or run_id}

        try:
            result = await active_graph.ainvoke(
                {"messages": input_messages}, config=invoke_cfg,
            )
            messages: list[BaseMessage] = result.get("messages", [])
            final_text, sources = self._extract_result(messages)

            if not final_text:
                return await self._fallback(user_query, history, start, confidence=0.5)

            advance_stage("cross_check")
            ev_pool = get_evidence_pool()
            validation = validate_draft(
                final_text,
                evidence_pool=ev_pool,
                calc_notes=get_calc_notes(),
                intent=intent,
                deferral_min_dimensions=agent_cfg.deferral_min_dimensions,
                enable_deferral=not is_mocked_graph,
                deferral_confidence_threshold=agent_cfg.deferral_confidence_threshold,
            )
            advance_stage("deferred" if validation.deferred else "draft")
            checked_text = validation.annotated_text if (validation.warnings or validation.deferred) else final_text

            elapsed_ms = (time.perf_counter() - start) * 1000
            prompt_tokens, completion_tokens = self._extract_token_usage(messages)
            tokens_used = (prompt_tokens + completion_tokens) or count_tokens(checked_text)

            reg = get_artifact_registry()
            active_skill = reg.get_active("skill", "equity-snapshot", agent_cfg.skill_version)
            skill_ver = active_skill.version if active_skill else agent_cfg.skill_version

            trace_obj = RunTrace(
                run_id=run_id,
                session_id="",
                user_id=user_id or "",
                query=user_query,
                intent=intent,
                skill_version=skill_ver,
                prompt_version=agent_cfg.prompt_version,
                model=final_model,
                stage_sequence=get_stage_sequence(),
                tools_called=get_tool_trace(),
                evidence_ids=[e.id for e in ev_pool],
                evidence_items=[e.to_dict() for e in ev_pool],
                warnings=validation.warnings,
                red_line_triggered=validation.red_line_triggered,
                red_line_reasons=validation.red_line_reasons,
                traceability_rate=validation.traceability_rate,
                confidence_level=validation.confidence_level,
                deferred=validation.deferred,
                latency_ms=elapsed_ms,
                tokens_used=tokens_used,
                intent_source=intent_source,
                intent_confidence=intent_confidence,
                confidence_score=validation.confidence_score,
                calibrated_confidence=validation.calibrated_confidence,
                claim_verifications=validation.claim_verifications,
            )
            try:
                get_trace_store().save(trace_obj)
                if not is_mocked_graph and (intent != "general" or ev_pool):
                    from memory.review_queue import get_blind_review_queue
                    get_blind_review_queue().enqueue_from_trace(trace_obj.to_dict(), draft_text=checked_text)
                get_audit_chain().append_step(
                    trace_id=run_id,
                    step_type="draft_validated",
                    input_text=user_query,
                    output_text=checked_text,
                    metadata={
                        "intent": intent,
                        "intent_source": intent_source,
                        "intent_confidence": intent_confidence,
                        "skill_version": skill_ver,
                        "red_line_triggered": validation.red_line_triggered,
                        "traceability_rate": validation.traceability_rate,
                        "confidence_score": validation.confidence_score,
                        "calibrated_confidence": validation.calibrated_confidence,
                    },
                )
            except Exception:
                pass

            return GeneratedAnswer(
                query=user_query, answer=checked_text, sources=sources,
                confidence=validation.calibrated_confidence, is_fallback=False,
                tokens_used=tokens_used, prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens, latency_ms=elapsed_ms,
                run_id=run_id, intent=intent,
                confidence_level=validation.confidence_level,
                red_line_triggered=validation.red_line_triggered,
                deferred=validation.deferred,
                warnings=validation.warnings,
                traceability_rate=validation.traceability_rate,
                evidence_items=[e.to_dict() for e in ev_pool],
            )
        except GraphRecursionError:
            return GeneratedAnswer(
                query=user_query, answer="抱歉，任务超出步数限制。请缩小问题范围。",
                sources=[], confidence=0.3, is_fallback=True,
                tokens_used=0, latency_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            return await self._fallback(user_query, history, start, confidence=0.4, error=str(exc))

    async def _fallback(self, user_query, history, start, confidence, error=None):
        fallback_text = await generate_fallback_answer(user_query, history)
        return GeneratedAnswer(
            query=user_query, answer=fallback_text, sources=[], confidence=confidence,
            is_fallback=True, tokens_used=count_tokens(fallback_text),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def astream_events(
        self, user_query: str, history: Optional[list[dict[str, str]]] = None,
        memory_context: Optional[str] = None, user_id: Optional[str] = None,
        model_override: Optional[str] = None, api_base: Optional[str] = None,
        api_key: Optional[str] = None, mcp_config: Optional[dict] = None,
        enable_deep_think: bool = True, enable_search: bool = True,
        router_model: Optional[str] = None,          # ★ Day 3.1
        router_api_base: Optional[str] = None,       # ★ Day 3.1
        router_api_key: Optional[str] = None,        # ★ Day 3.1
        dynamic_episodes: Optional[str] = None,
    ):
        set_current_user_id(user_id or "")
        reset_tool_counts()

        intent_res = await _resolve_intent_detailed(  # ★ Day 3.1 + P0 判断层
            user_query,
            router_model=router_model,
            router_api_base=router_api_base,
            router_api_key=router_api_key,
            model_override=model_override,
            api_base=api_base,
            api_key=api_key,
        )
        intent = intent_res.intent
        intent_source = intent_res.source
        intent_confidence = intent_res.confidence
        print(
            f"[Intent] intent={intent} source={intent_source} conf={intent_confidence} query={user_query[:40]!r}",
            flush=True,
        )

        init_status_bar(
            analysis_stage="retrieval",
            report_period=_extract_report_period(user_query),
            tool_budget_remaining=10,
            evidence_coverage="0/5 required dimensions",
            reviewer_role="compliance_officer" if intent in ("compliance", "uncertain_compliance") else "analyst",
            intent=intent,
            intent_source=intent_source,
            intent_confidence=intent_confidence,
        )

        dynamic_mcp_tools = await self._load_dynamic_mcp(mcp_config)
        active_graph, _ = self._get_active_graph(
            model_override, api_base, api_key, dynamic_mcp_tools,
            enable_deep_think=enable_deep_think, enable_search=enable_search,
            intent=intent,
        )

        final_key, final_base, final_model = self._resolve_context(api_base, api_key, model_override)
        set_llm_context(final_key, final_base, final_model)

        input_messages = self._to_messages(
            history,
            memory_context=memory_context,
            status_bar=json.dumps(get_status_bar(), ensure_ascii=False),
            dynamic_episodes=dynamic_episodes,
        )
        input_messages.append(HumanMessage(content=user_query))

        stream_cfg: dict = {"recursion_limit": self._recursion_limit}
        if self._checkpointer is not None:
            stream_cfg["configurable"] = {"thread_id": user_id or "default"}

        async for event in active_graph.astream_events(
            {"messages": input_messages}, version="v2", config=stream_cfg,
        ):
            yield event