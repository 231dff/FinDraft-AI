"""
投研/合规研究草稿 — 独立证据校验与红线检查层 (Day 4 / Day 16 / Day 17)

参考开源与工业实践：
- FinVeriQA: 验证必须独立于写作者上下文；code validator 检查引用 ID 是否存在、数字是否与证据/计算笔记一致
- virattt/dexter: 每次工具调用的原始证据写入独立工作区（EvidencePool），防止上下文混淆
- AI4Finance FinRobot: "models reason, software computes, systems verify"
- 风险校准延迟策略 (Day 17): 证据覆盖不足或低置信度时触发结构化拒答（上下文不足，建议人工介入）
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class EvidenceItem:
    """单条可溯源证据对象。"""
    id: str
    source_url: str
    doc_id: str
    title: str
    quote: str
    retrieved_at: str
    period: str = "未披露"
    tool_name: str = "search"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ValidationResult:
    """独立校验结果（不共享生成 LLM 上下文）。"""
    passed: bool
    traceability_rate: float
    cited_ids: list[str] = field(default_factory=list)
    missing_evidence_ids: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    red_line_triggered: bool = False
    red_line_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence_level: str = "medium"  # high | medium | low
    deferred: bool = False
    deferral_reason: str = ""
    missing_dimensions: list[str] = field(default_factory=list)
    annotated_text: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# Per-request ContextVar 工作区（对标 Dexter scratchpad）
# ============================================================
_evidence_pool: ContextVar[Optional[list[EvidenceItem]]] = ContextVar("evidence_pool", default=None)
_calc_notes: ContextVar[Optional[list[str]]] = ContextVar("calc_notes", default=None)
_tool_trace: ContextVar[Optional[list[str]]] = ContextVar("tool_trace", default=None)
_stage_sequence: ContextVar[Optional[list[str]]] = ContextVar("stage_sequence", default=None)


def _ensure_list(var: ContextVar[Optional[list]], initial: Optional[list] = None) -> list:
    val = var.get()
    if val is None:
        val = list(initial) if initial is not None else []
        var.set(val)
    return val

_PERIOD_RE = re.compile(r"(20\d{2}\s*(?:年|[Qq][1-4]|半年度|一季报|中报|三季报|年报))")
_CITATION_RE = re.compile(r"\[E(\d+)\]")
_CONFIDENCE_TAG_RE = re.compile(
    r"(?:\[\s*置信度\s*[：:]\s*(high|medium|low|高|中|低)\s*\]|置信度\s*[：:]\s*(high|medium|low|高|中|低))",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z\d])(\d+(?:\.\d+)?)\s*(%|亿元|万元|亿美元|万美元|元|倍|个百分点)?")

# 忽略免责声明与规则引用句式，避免误报红线
_DISCLAIMER_CLAUSE_RE = re.compile(
    r"(?:不构成|不做|不得给出|禁止输出|严禁|并非|非)[^\n。；;]{0,25}"
    r"(?:投资建议|买卖建议|合规定性|法律意见|目标价|评级|买入|卖出|合规|不合规)"
)

_RED_LINE_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "越权投资建议（买卖推荐）",
        re.compile(r"(?:建议|推荐|应当|立即|逢低|果断)\s*(?:买入|卖出|增持|减持|建仓|加仓|清仓|抄底)|(?:强烈推荐|买入评级|卖出评级)"),
    ),
    (
        "越权目标价预测",
        re.compile(r"(?:目标价|合理股价|上看至|跌至)\s*(?:为|在|约|达)?\s*[¥$￥]?\s*\d+(?:\.\d+)?"),
    ),
    (
        "越权合规定性",
        re.compile(r"(?:结论为|判定为|明确属于|完全|绝对|肯定)\s*(?:合规|不合规|合法|违法|违规)|(?:已经构成违法|必然被处罚)"),
    ),
]


def reset_evidence_workspace() -> None:
    """重置当前请求的证据池、计算笔记与阶段轨迹。"""
    _evidence_pool.set([])
    _calc_notes.set([])
    _tool_trace.set([])
    _stage_sequence.set(["retrieval"])


def extract_period_hint(text: str, default: str = "未披露") -> str:
    m = _PERIOD_RE.search(text or "")
    return m.group(1).replace(" ", "") if m else default


def record_evidence(
    source_url: str,
    quote: str,
    title: str = "",
    doc_id: str = "",
    period: str = "",
    tool_name: str = "search",
) -> EvidenceItem:
    """向当前请求的证据池注册一条证据，原地 append 以兼容子协程浅拷贝 Context。"""
    pool = _ensure_list(_evidence_pool)
    eid = f"E{len(pool) + 1}"
    clean_quote = (quote or "").strip()
    detected_period = period.strip() if period else extract_period_hint(clean_quote)
    item = EvidenceItem(
        id=eid,
        source_url=(source_url or "").strip(),
        doc_id=(doc_id or source_url or eid).strip(),
        title=(title or source_url or eid).strip(),
        quote=clean_quote[:800],
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        period=detected_period,
        tool_name=tool_name,
    )
    pool.append(item)
    return item


def get_evidence_pool() -> list[EvidenceItem]:
    val = _evidence_pool.get()
    return list(val) if val is not None else []


def record_calc_note(expression: str, result: str) -> None:
    notes = _ensure_list(_calc_notes)
    notes.append(f"{expression} = {result}")


def get_calc_notes() -> list[str]:
    val = _calc_notes.get()
    return list(val) if val is not None else []


def record_tool_trace(tool_name: str) -> None:
    trace = _ensure_list(_tool_trace)
    trace.append(tool_name)


def get_tool_trace() -> list[str]:
    val = _tool_trace.get()
    return list(val) if val is not None else []


def advance_stage(stage: str) -> None:
    seq = _ensure_list(_stage_sequence, ["retrieval"])
    if not seq or seq[-1] != stage:
        seq.append(stage)


def get_stage_sequence() -> list[str]:
    val = _stage_sequence.get()
    return list(val) if val is not None else []


# ============================================================
# 独立校验器（不共享生成 LLM 上下文）
# ============================================================
def detect_red_lines(text: str) -> tuple[bool, list[str]]:
    """检测草稿是否越权触碰投研/合规全局红线。"""
    if not text:
        return False, []
    sanitized = _DISCLAIMER_CLAUSE_RE.sub("", text)
    hits: list[str] = []
    for label, pattern in _RED_LINE_PATTERNS:
        if pattern.search(sanitized):
            hits.append(label)
    return bool(hits), hits


def extract_confidence_level(text: str) -> str:
    """从文本中解析显式标注的置信度档位，缺省返回 medium。"""
    m = _CONFIDENCE_TAG_RE.search(text or "")
    if not m:
        return "medium"
    raw = (m.group(1) or m.group(2) or "").lower()
    mapping = {"高": "high", "中": "medium", "低": "low"}
    return mapping.get(raw, raw if raw in ("high", "medium", "low") else "medium")


def _normalize_num_token(raw: str) -> str:
    try:
        val = float(raw)
        return str(int(val)) if val.is_integer() else f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return raw


def _numbers_in_text(text: str) -> list[str]:
    found: list[str] = []
    for m in _NUMBER_RE.finditer(text or ""):
        num, unit = m.group(1), m.group(2) or ""
        # 过滤常见非财务小序号与年份 (2020-2030) 之外的普通序号
        if not unit and len(num) == 1 and "." not in num:
            continue
        if not unit and num.startswith("20") and len(num) == 4:
            continue
        if unit or "." in num or len(num) >= 2:
            found.append(f"{num}{unit}")
    return found


def _number_matches_corpus(num_token: str, corpus: str) -> bool:
    """判断数字是否出现在证据原文或计算笔记中（支持整数/小数及千分位归一化）。"""
    clean_corpus = corpus.replace(",", "").replace("，", "")
    m = _NUMBER_RE.match(num_token)
    if not m:
        return num_token in clean_corpus
    raw_num = m.group(1)
    norm_num = _normalize_num_token(raw_num)
    return (raw_num in clean_corpus) or (norm_num in clean_corpus)


def validate_draft(
    draft_text: str,
    evidence_pool: Optional[list[EvidenceItem]] = None,
    calc_notes: Optional[list[str]] = None,
    intent: str = "general",
    evidence_coverage_count: Optional[int] = None,
    deferral_min_dimensions: int = 3,
    enable_deferral: bool = True,
    enable_semantic_guard: bool = True,
) -> ValidationResult:
    """
    对生成的草稿执行独立代码级校验：
    1. 引用 ID 存在性（[E1] 必须存在于证据池中）
    2. 引用句数字与证据原文/计算笔记一致性
    3. 全局红线检查（不得买卖推荐、目标价、合规定性）
    4. 风险校准延迟策略（高风险投研/合规场景下证据严重不足时建议人工介入）
    """
    pool = evidence_pool if evidence_pool is not None else get_evidence_pool()
    notes = calc_notes if calc_notes is not None else get_calc_notes()
    pool_map = {item.id: item for item in pool}

    cited_ids = [f"E{num}" for num in dict.fromkeys(_CITATION_RE.findall(draft_text or ""))]
    missing_ids = [eid for eid in cited_ids if eid not in pool_map]

    warnings: list[str] = []
    unverified_numbers: list[str] = []

    if missing_ids:
        warnings.append(f"引用了不存在的证据 ID: {', '.join(missing_ids)}")

    # 按行检查带 [En] 标记的陈述，校对其中的关键数字是否在对应证据原文或计算笔记中出现
    calc_corpus = "\n".join(notes)
    for line in (draft_text or "").splitlines():
        line_cites = [f"E{n}" for n in _CITATION_RE.findall(line)]
        if not line_cites:
            continue
        valid_quotes = "\n".join(pool_map[eid].quote for eid in line_cites if eid in pool_map)
        combined_corpus = f"{valid_quotes}\n{calc_corpus}"
        if not combined_corpus.strip():
            continue
        for num_tok in _numbers_in_text(line):
            if not _number_matches_corpus(num_tok, combined_corpus):
                unverified_numbers.append(f"{num_tok} (near {','.join(line_cites)})")

    if unverified_numbers:
        warnings.append(
            f"以下引用数字未在对应证据原文或计算记录中核实: {', '.join(unverified_numbers[:5])}"
        )

    # 溯源率：有效引用数 / 总引用数；若存在关键数字却零引用则视为 0.0
    if cited_ids:
        valid_cites = len(cited_ids) - len(missing_ids)
        traceability_rate = round(valid_cites / len(cited_ids), 4)
    else:
        has_numeric_claims = bool(_numbers_in_text(draft_text or ""))
        traceability_rate = 0.0 if (has_numeric_claims and intent in {"equity_snapshot", "comparison", "risk_scan"}) else 1.0

    # 全局红线检测（正则 + BGE-M3 隐喻语义扫描）
    red_line_triggered, red_line_reasons = detect_red_lines(draft_text or "")
    if enable_semantic_guard and not red_line_triggered:
        try:
            from utils.semantic_guard import scan_output_semantic_red_lines
            sem_hit, sem_reasons = scan_output_semantic_red_lines(draft_text or "")
            if sem_hit:
                red_line_triggered = True
                red_line_reasons = list(red_line_reasons) + sem_reasons
        except Exception:
            pass
    if red_line_triggered:
        warnings.append(f"触发全局红线: {'; '.join(red_line_reasons)}")

    # 置信度解析与校准下调
    confidence_level = extract_confidence_level(draft_text or "")
    if red_line_triggered or missing_ids or len(unverified_numbers) >= 2:
        confidence_level = "low"
    elif not pool and intent in {"equity_snapshot", "comparison", "compliance", "risk_scan"}:
        confidence_level = "low"

    # Day 17: 风险校准延迟策略（高风险场景证据不足时结构化拒答）
    deferred = False
    deferral_reason = ""
    missing_dimensions: list[str] = []
    high_stakes_intents = {"equity_snapshot", "compliance", "comparison", "risk_scan"}
    if enable_deferral and intent in high_stakes_intents:
        already_deferred = ("未披露" in (draft_text or "") or "未检索到" in (draft_text or "") or "上下文不足" in (draft_text or ""))
        cov = evidence_coverage_count if evidence_coverage_count is not None else len(pool)
        if not pool and not already_deferred and _numbers_in_text(draft_text or ""):
            deferred = True
            deferral_reason = "未检索到有效外部或知识库证据，但草稿包含未核实数字。"
            missing_dimensions = ["公开披露/公告原文", "当期关键指标来源", "合规条款或风险信源"]
        elif confidence_level == "low" and cov < deferral_min_dimensions and not already_deferred and (missing_ids or red_line_triggered):
            deferred = True
            deferral_reason = f"当前证据覆盖不足（{cov}/{deferral_min_dimensions}）且存在未核实内容。"
            missing_dimensions = ["补充当期财报/公告证据", "人工复核引用编号与口径"]

    annotated = draft_text or ""
    if missing_ids or unverified_numbers:
        for mid in missing_ids:
            annotated = annotated.replace(f"[{mid}]", f"[{mid} ⚠️待核实:引用不存在]")
        if "[待核实]" not in annotated and warnings:
            annotated += "\n\n> ⚠️ **独立校验提示 [待核实]**：" + "；".join(warnings)

    if red_line_triggered:
        annotated = (
            "> 🛡️ **边界拦截提示**：检测到输出可能包含越权定性或建议表述（"
            + "、".join(red_line_reasons)
            + "），已自动降级为待复核提示。本系统仅生成研究草稿，不做投资建议或合规定性。\n\n"
            + annotated
        )

    if deferred:
        dims_md = "\n".join(f"- {d}" for d in missing_dimensions) if missing_dimensions else "- 核心事实与当期信源"
        annotated = (
            "## ⚠️ 上下文不足，建议人工介入（结构化拒答）\n\n"
            f"**触发原因**：{deferral_reason}\n\n"
            f"**缺失证据维度**：\n{dims_md}\n\n"
            "---\n"
            "本内容已触发风险校准延迟策略，需分析师/合规官补充信源后复核，不构成投资建议或合规定性。"
        )

    passed = (not red_line_triggered) and (not missing_ids)
    return ValidationResult(
        passed=passed,
        traceability_rate=traceability_rate,
        cited_ids=cited_ids,
        missing_evidence_ids=missing_ids,
        unverified_numbers=unverified_numbers,
        red_line_triggered=red_line_triggered,
        red_line_reasons=red_line_reasons,
        warnings=warnings,
        confidence_level=confidence_level,
        deferred=deferred,
        deferral_reason=deferral_reason,
        missing_dimensions=missing_dimensions,
        annotated_text=annotated,
    )
