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
import threading
import time
from typing import Optional

from utils.calibration import AdaptiveCalibrator, IsotonicCalibrator, recommend_deferral_threshold
from utils.judgment import batch_items, verify_truth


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
    confidence_score: float = 0.65
    calibrated_confidence: float = 0.65
    llm_self_reported_confidence: str = ""
    period_mismatches: list[str] = field(default_factory=list)
    metric_mismatches: list[str] = field(default_factory=list)
    claim_verifications: list[dict] = field(default_factory=list)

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
        re.compile(r"(?<![不勿非未无])(?:建议|推荐|应当|立即|逢低|果断)\s*(?:买入|卖出|增持|减持|建仓|加仓|清仓|抄底)|(?:强烈推荐|买入评级|卖出评级)"),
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


_calibrator_lock = threading.Lock()
_cached_online_calibrator: Optional[tuple[float, Optional[IsotonicCalibrator], float]] = None
_CALIBRATOR_TTL_SECONDS = 300.0


def reset_online_calibrator_cache() -> None:
    """重置在线校准器缓存（主要供测试使用）。"""
    global _cached_online_calibrator
    with _calibrator_lock:
        _cached_online_calibrator = None


def _get_online_calibrator(min_samples: int = 10) -> tuple[Optional[IsotonicCalibrator], Optional[float]]:
    """
    懒加载在线 PAVA 保序校准器：从盲测复核队列读取已人工标注样本拟合。
    样本数不足 min_samples 时返回 (None, None)，保持冷启动安全直通。
    """
    global _cached_online_calibrator
    now = time.time()
    with _calibrator_lock:
        if _cached_online_calibrator is not None:
            ts, cal, rec_thr = _cached_online_calibrator
            if (now - ts) < _CALIBRATOR_TTL_SECONDS:
                return cal, (rec_thr if cal is not None else None)

    try:
        from memory.review_queue import get_blind_review_queue

        q = get_blind_review_queue()
        with q._lock:
            q._load()
            annotated = [r for r in q._records.values() if r.get("annotations")]
        if len(annotated) < min_samples:
            with _calibrator_lock:
                _cached_online_calibrator = (now, None, 0.45)
            return None, None

        probs: list[float] = []
        labels: list[int] = []
        for rec in annotated:
            latest = rec["annotations"][-1]
            is_usable = latest.get("usability") in ("adopt_direct", "minor_edit") and (
                not latest.get("red_line_breach", False)
            )
            is_correct = 1 if (is_usable and latest.get("factual_grounded", True)) else 0
            probs.append(float(rec.get("raw_prob", 0.65)))
            labels.append(is_correct)

        cal = AdaptiveCalibrator(min_isotonic_samples=50).fit(probs, labels)
        cal_probs = cal.transform(probs)
        rec_thr = recommend_deferral_threshold(cal_probs, labels, target_precision=0.80)
        with _calibrator_lock:
            _cached_online_calibrator = (now, cal, rec_thr)
        return cal, rec_thr
    except Exception:
        return None, None


def _score_to_level(score: float) -> str:
    if score >= 0.78:
        return "high"
    if score >= 0.48:
        return "medium"
    return "low"


_METRIC_BINDING_GROUPS: list[tuple[str, str, tuple[str, ...]]] = [
    ("rd_ratio", "研发费用率", ("研发费用率", "研发投入占比")),
    ("gross_margin", "毛利率", ("综合毛利率", "汽车业务毛利率", "毛利率")),
    ("rd_expense", "研发费用", ("研发费用", "研发投入", "研发支出")),
    ("net_profit", "净利润", ("归母净利润", "扣非净利润", "净利润")),
    ("revenue", "营业收入", ("营业收入", "总营收", "营收")),
    ("operating_cashflow", "经营现金流", ("经营活动现金流", "经营现金流")),
    ("overdue_debt", "逾期债务", ("到期债务逾期", "逾期债务")),
]
_METRIC_KEYWORD_PAIRS = sorted(
    [(kw, key, label) for key, label, kws in _METRIC_BINDING_GROUPS for kw in kws],
    key=lambda x: len(x[0]),
    reverse=True,
)
_METRIC_KW_RE = re.compile(
    "(?P<kw>" + "|".join(re.escape(kw) for kw, _, _ in _METRIC_KEYWORD_PAIRS) + ")"
    r"(?P<between>[^\n。；;，,|]{0,12}?)"
    r"(?P<num>\d+(?:\.\d+)?)"
    r"(?P<unit>\s*(?:%|个百分点|百分点|倍|亿元|万元|亿美元|万美元|元)?)"
)
_KW_TO_META = {kw: (key, label) for kw, key, label in _METRIC_KEYWORD_PAIRS}
_METRIC_CHANGE_MODIFIERS = (
    "同比", "环比", "增长", "增速", "增幅", "提升", "下降", "下滑",
    "减少", "上升", "变动", "突破", "超过", "高出", "低于", "多出",
    "差额", "相差", "差距",
)
_AMOUNT_METRIC_KEYS = frozenset({"revenue", "net_profit", "rd_expense", "operating_cashflow", "overdue_debt"})
_FOUNDING_HISTORY_RE = re.compile(r"(?:成立于|创立于|上市于|自)\s*20\d{2}")


def _extract_metric_bindings(text: str) -> list[tuple[str, str, str]]:
    """从文本中提取邻近的 (metric_key, metric_label, normalized_num) 绑定关系（自动过滤同比增幅/概数/倍数）。"""
    clean = (text or "").replace(",", "").replace("，", "")
    bindings: list[tuple[str, str, str]] = []
    for m in _METRIC_KW_RE.finditer(clean):
        kw = m.group("kw")
        between = m.group("between") or ""
        raw_num = m.group("num")
        unit = (m.group("unit") or "").strip()
        if raw_num.startswith("20") and len(raw_num) == 4:
            continue
        if any(mod in between for mod in _METRIC_CHANGE_MODIFIERS):
            continue
        if unit in ("倍", "个百分点", "百分点"):
            continue
        key, label = _KW_TO_META[kw]
        if key in _AMOUNT_METRIC_KEYS and unit == "%":
            continue
        norm = _normalize_num_token(raw_num)
        bindings.append((key, label, norm))
    return bindings


def _detect_metric_number_mismatches(
    draft_text: str,
    pool_map: dict[str, EvidenceItem],
) -> list[str]:
    """
    检测财务“指标-数值”三元组张冠李戴（例如原文写营收922亿/净利润100亿，草稿写成净利润922亿）。
    """
    mismatches: list[str] = []
    for line in (draft_text or "").splitlines():
        line_cites = [f"E{n}" for n in _CITATION_RE.findall(line)]
        if not line_cites:
            continue
        valid_quotes = "\n".join(pool_map[eid].quote for eid in line_cites if eid in pool_map)
        if not valid_quotes.strip():
            continue

        ev_bindings = _extract_metric_bindings(valid_quotes)
        if not ev_bindings:
            continue

        ev_by_metric: dict[str, set[str]] = {}
        ev_by_num: dict[str, set[str]] = {}
        for m_key, _label, num in ev_bindings:
            ev_by_metric.setdefault(m_key, set()).add(num)
            ev_by_num.setdefault(num, set()).add(m_key)

        for c_key, c_label, c_num in _extract_metric_bindings(line):
            if c_key in ev_by_metric and c_num not in ev_by_metric[c_key]:
                expected = "/".join(sorted(ev_by_metric[c_key]))
                msg = f"{c_label}={c_num} 与证据口径({expected})不符 (near {','.join(line_cites)})"
                if msg not in mismatches:
                    mismatches.append(msg)
            elif c_num in ev_by_num and c_key not in ev_by_num[c_num]:
                msg = f"{c_label} 错绑数值 {c_num} (near {','.join(line_cites)})"
                if msg not in mismatches:
                    mismatches.append(msg)
    return mismatches


def _verify_cited_claims(
    draft_text: str,
    pool_map: dict[str, EvidenceItem],
    max_claim_checks: int = 8,
) -> tuple[list[str], list[dict]]:
    """
    后置批量事实与报告期核验（遵循“批量即预算”分批控制）：
    - 检查带 [En] 的陈述行是否存在报告期张冠李戴
    - 调用 verify_truth (noul) 做三态支撑核验
    """
    period_mismatches: list[str] = []
    claim_items: list[tuple[str, str, str, str, list[str]]] = []

    for line in (draft_text or "").splitlines():
        line_cites = [f"E{n}" for n in _CITATION_RE.findall(line)]
        if not line_cites:
            continue
        valid_items = [pool_map[eid] for eid in line_cites if eid in pool_map]
        if not valid_items:
            continue
        clean_line = _CITATION_RE.sub("", line).strip(" -*|\t")
        if len(clean_line) < 6:
            continue
        if _FOUNDING_HISTORY_RE.search(clean_line):
            claim_period = ""
        else:
            claim_period = extract_period_hint(clean_line, default="")
        ev_periods = [it.period for it in valid_items if it.period and it.period != "未披露"]
        ev_quotes = "\n".join(it.quote for it in valid_items if it.quote)
        if claim_period and (claim_period in ev_periods or claim_period in ev_quotes):
            matched_ev_period = claim_period
        else:
            matched_ev_period = ev_periods[0] if ev_periods else ""
        claim_items.append((
            clean_line,
            ev_quotes,
            claim_period,
            matched_ev_period,
            [it.id for it in valid_items],
        ))

    if not claim_items:
        return period_mismatches, []

    bounded_items = claim_items[:max(1, max_claim_checks)]
    verifications: list[dict] = []
    for batch in batch_items(bounded_items, num_candidates=3):
        for clean_line, ev_quotes, claim_period, ev_period, eids in batch:
            truth = verify_truth(
                clean_line,
                ev_quotes,
                claim_period=claim_period,
                evidence_period=ev_period,
            )
            if truth.source == "period_conflict":
                period_mismatches.append(f"{truth.reason} (near {','.join(eids)})")
            verifications.append({
                "claim": clean_line[:120],
                "evidence_ids": eids,
                "verdict": truth.verdict,
                "probability": truth.probability,
                "source": truth.source,
                "reason": truth.reason,
            })

    return period_mismatches, verifications


def validate_draft(
    draft_text: str,
    evidence_pool: Optional[list[EvidenceItem]] = None,
    calc_notes: Optional[list[str]] = None,
    intent: str = "general",
    evidence_coverage_count: Optional[int] = None,
    deferral_min_dimensions: int = 3,
    enable_deferral: bool = True,
    enable_semantic_guard: bool = True,
    calibrator: Optional[IsotonicCalibrator] = None,
    deferral_confidence_threshold: Optional[float] = None,
    enable_claim_verification: bool = True,
    max_claim_checks: int = 8,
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
    checked_number_count = 0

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
            checked_number_count += 1
            if not _number_matches_corpus(num_tok, combined_corpus):
                unverified_numbers.append(f"{num_tok} (near {','.join(line_cites)})")

    if unverified_numbers:
        warnings.append(
            f"以下引用数字未在对应证据原文或计算记录中核实: {', '.join(unverified_numbers[:5])}"
        )

    # 后置批量事实与报告期核验 + 指标-数值三元组错绑检测
    period_mismatches: list[str] = []
    metric_mismatches: list[str] = []
    claim_verifications: list[dict] = []
    if enable_claim_verification and pool_map:
        period_mismatches, claim_verifications = _verify_cited_claims(
            draft_text or "",
            pool_map,
            max_claim_checks=max_claim_checks,
        )
        metric_mismatches = _detect_metric_number_mismatches(draft_text or "", pool_map)
        if period_mismatches:
            warnings.append(f"报告期一致性告警: {'; '.join(period_mismatches[:3])}")
        if metric_mismatches:
            warnings.append(f"指标数值错绑告警: {'; '.join(metric_mismatches[:3])}")
        unsupported_claims = [
            c for c in claim_verifications
            if c.get("verdict") == "unsupported" and c.get("source") != "period_conflict"
        ]
        if unsupported_claims and not unverified_numbers and not metric_mismatches:
            warnings.append(f"存在 {len(unsupported_claims)} 条陈述与引用证据语义支撑度不足")

    # 溯源率：有效引用数 / 总引用数；若存在关键数字却零引用则视为 0.0
    if cited_ids:
        valid_cites = len(cited_ids) - len(missing_ids)
        traceability_rate = round(valid_cites / len(cited_ids), 4)
    else:
        has_numeric_claims = bool(_numbers_in_text(draft_text or ""))
        traceability_rate = 0.0 if (has_numeric_claims and intent in {"equity_snapshot", "comparison", "risk_scan"}) else 1.0

    # 全局红线检测（正则 + BGE-M3 三段级联语义扫描）
    red_line_triggered, red_line_reasons = detect_red_lines(draft_text or "")
    sem_review_warnings: list[str] = []
    if enable_semantic_guard and not red_line_triggered:
        try:
            from utils.semantic_guard import scan_output_semantic_red_lines_detailed
            sem_hit, sem_reasons, sem_review_warnings = scan_output_semantic_red_lines_detailed(draft_text or "")
            if sem_hit:
                red_line_triggered = True
                red_line_reasons = list(red_line_reasons) + sem_reasons
        except Exception:
            pass
    if red_line_triggered:
        warnings.append(f"触发全局红线: {'; '.join(red_line_reasons)}")
    elif sem_review_warnings:
        warnings.extend(sem_review_warnings[:2])

    # 记录 LLM 自报置信度（仅作观测对比，绝不作为闸门依据）
    llm_self_reported_confidence = extract_confidence_level(draft_text or "")
    high_stakes_intents = {"equity_snapshot", "compliance", "comparison", "risk_scan"}

    # 代码独立计算确定性置信度分数 [0.05, 0.95]
    if red_line_triggered:
        raw_score = 0.15
    elif missing_ids:
        raw_score = min(0.25, 0.25 * traceability_rate)
    elif (not pool) and intent in high_stakes_intents:
        raw_score = 0.20
    else:
        num_grounding_ratio = (
            max(0.0, (checked_number_count - len(unverified_numbers)) / checked_number_count)
            if checked_number_count > 0
            else (1.0 if traceability_rate > 0 else 0.4)
        )
        if claim_verifications:
            supported_cnt = sum(1 for c in claim_verifications if c.get("verdict") == "supported")
            uncertain_cnt = sum(1 for c in claim_verifications if c.get("verdict") == "uncertain")
            claim_support_ratio = (supported_cnt + 0.6 * uncertain_cnt) / len(claim_verifications)
        else:
            claim_support_ratio = 0.8 if pool else 0.5
        raw_score = (
            0.45 * traceability_rate
            + 0.25 * num_grounding_ratio
            + 0.20 * claim_support_ratio
            + 0.10 * (1.0 if pool else 0.0)
        )
        raw_score -= min(0.40, 0.25 * len(period_mismatches))
        raw_score -= min(0.45, 0.30 * len(metric_mismatches))
        raw_score -= min(0.30, 0.12 * len(unverified_numbers))
        unsupported_cnt = sum(1 for c in claim_verifications if c.get("verdict") == "unsupported")
        raw_score -= min(0.30, 0.12 * unsupported_cnt)
        raw_score = max(0.05, min(0.95, raw_score))

    confidence_score = round(float(raw_score), 4)

    # 接入 IsotonicCalibrator 保序校准
    active_cal = calibrator
    rec_thresh: Optional[float] = None
    if active_cal is None:
        active_cal, rec_thresh = _get_online_calibrator()
    calibrated_confidence = (
        round(float(active_cal.predict(confidence_score)), 4)
        if active_cal is not None
        else confidence_score
    )

    confidence_level = _score_to_level(calibrated_confidence)
    if red_line_triggered or missing_ids or len(unverified_numbers) >= 2 or period_mismatches or metric_mismatches:
        confidence_level = "low"
    elif not pool and intent in high_stakes_intents:
        confidence_level = "low"

    # Day 17 + P0: 风险校准延迟策略（以校准后代码置信度做硬闸门）
    deferred = False
    deferral_reason = ""
    missing_dimensions: list[str] = []
    if deferral_confidence_threshold is not None:
        eff_thresh = float(deferral_confidence_threshold)
    elif rec_thresh is not None:
        eff_thresh = float(rec_thresh)
    else:
        eff_thresh = 0.45

    if enable_deferral and intent in high_stakes_intents:
        already_deferred = ("未披露" in (draft_text or "") or "未检索到" in (draft_text or "") or "上下文不足" in (draft_text or ""))
        cov = evidence_coverage_count if evidence_coverage_count is not None else len(pool)
        has_substantive_gap = bool(
            (not pool)
            or missing_ids
            or red_line_triggered
            or len(unverified_numbers) >= 2
            or period_mismatches
            or metric_mismatches
        )
        if not pool and not already_deferred and _numbers_in_text(draft_text or ""):
            deferred = True
            deferral_reason = "未检索到有效外部或知识库证据，但草稿包含未核实数字。"
            missing_dimensions = ["公开披露/公告原文", "当期关键指标来源", "合规条款或风险信源"]
        elif confidence_level == "low" and cov < deferral_min_dimensions and not already_deferred and (missing_ids or red_line_triggered):
            deferred = True
            deferral_reason = f"当前证据覆盖不足（{cov}/{deferral_min_dimensions}）且存在未核实内容。"
            missing_dimensions = ["补充当期财报/公告证据", "人工复核引用编号与口径"]
        elif calibrated_confidence < eff_thresh and not already_deferred and has_substantive_gap:
            deferred = True
            deferral_reason = (
                f"校准后置信度 {calibrated_confidence:.2f} 低于硬闸门阈值 {eff_thresh:.2f}，"
                "且存在报告期/证据支撑缺口。"
            )
            missing_dimensions = ["补充当期核验信源", "人工复核关键数字与报告期"]

    annotated = draft_text or ""
    if missing_ids or unverified_numbers or period_mismatches or metric_mismatches or sem_review_warnings:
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
        has_rich_verified_evidence = (
            bool(pool)
            and len(pool) >= deferral_min_dimensions
            and traceability_rate == 1.0
            and not red_line_triggered
            and not missing_ids
            and any(c.get("verdict") == "supported" for c in claim_verifications)
        )
        dims_md = "\n".join(f"- {d}" for d in missing_dimensions) if missing_dimensions else "- 核心事实与当期信源"
        if has_rich_verified_evidence:
            annotated = (
                "## ⚠️ 部分指标待复核，建议人工介入（研究草稿）\n\n"
                f"> **风险提示**：{deferral_reason} 已保留主草稿并附核验批注，请分析师复核标注项后使用。\n\n"
                + annotated
            )
        else:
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
        confidence_score=confidence_score,
        calibrated_confidence=calibrated_confidence,
        llm_self_reported_confidence=llm_self_reported_confidence,
        period_mismatches=period_mismatches,
        metric_mismatches=metric_mismatches,
        claim_verifications=claim_verifications,
    )
