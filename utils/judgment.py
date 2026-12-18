"""
独立判断层抽象 (Jev / System One 方法论工程落地)

落实五条可迁移准则：
1. 选项即边界：所有选择必须落在候选清单或显式兜底项内，杜绝编造选项。
2. 置信度即闸门：代码层硬性校验置信度与边际差，不依赖模型自觉。
3. 兜底项即诚实：候选集强制包含 fallback_label，无法判断时诚实弃权。
4. 批量即预算：显式核算 问题数 × 候选数 预算并分批，防止输入 token 线性膨胀。
5. 回落即底线：判断层优先（私有化 System One / 本地 BGE-M3 原型判别）
   → 轻量 LLM 回落（不伪造置信度） → 本地启发式兜底。
"""
from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Awaitable, Callable, Optional

import httpx

from config import get_agent_config
from utils.embeddings import encode_texts
from utils.http_client import get_http_client

DEFAULT_MAX_BATCH_PAIRS = 120
_RETRYABLE_JEV_STATUS = frozenset({429, 502, 503, 504, 529})
_NON_RETRYABLE_JEV_STATUS = frozenset({400, 401, 403, 404, 422})

_PERIOD_NORM_RE = re.compile(r"(20\d{2})\s*(?:年|[Qq]([1-4])|([一二三四])季报|中报|半年度|年报)?")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z\d])\d+(?:\.\d+)?(?:\s*(?:%|亿元|万元|亿美元|万美元|元|倍|个百分点))?")
_CN_TERM_RE = re.compile(r"[A-Za-z0-9._-]+|[\u4e00-\u9fff]{2,}")

_proto_lock = threading.Lock()
_proto_cache: dict[tuple[tuple[str, tuple[str, ...]], ...], dict[str, list[list[float]]]] = {}


@dataclass
class JudgmentChoiceResult:
    """有限候选单选原语 (choice) 结果。"""
    choice: str
    raw_choice: str
    confidence: Optional[float]
    accepted: bool
    abstained: bool
    source: str
    scores: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class JudgmentScoreResult:
    """分档打分原语 (score) 结果。"""
    score: float
    level: int
    confidence: Optional[float]
    source: str
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class JudgmentTruthResult:
    """陈述真值/证据核验原语 (noul) 结果。"""
    verdict: str  # "supported" | "unsupported" | "uncertain"
    probability: float
    accepted: bool
    source: str
    latency_ms: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def reset_judgment_cache() -> None:
    """清空判断层原型向量缓存（主要供测试使用）。"""
    with _proto_lock:
        _proto_cache.clear()


def check_batch_budget(
    num_questions: int,
    num_candidates: int,
    max_pairs: int = DEFAULT_MAX_BATCH_PAIRS,
) -> tuple[bool, int]:
    """校验 (问题数 × 候选数) 是否在预算内，返回 (within_budget, total_pairs)。"""
    q = max(0, int(num_questions))
    c = max(0, int(num_candidates))
    total = q * c
    return total <= max_pairs, total


def batch_items(
    items: list,
    num_candidates: int,
    max_pairs: int = DEFAULT_MAX_BATCH_PAIRS,
) -> list[list]:
    """按 问题数 × 候选数 <= max_pairs 将批量任务切分，防止输入 token 线性膨胀。"""
    if not items:
        return []
    cand = max(1, int(num_candidates))
    per_batch = max(1, int(max_pairs) // cand)
    return [items[i:i + per_batch] for i in range(0, len(items), per_batch)]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax_probs(sims: dict[str, float], temperature: float = 0.08) -> dict[str, float]:
    if not sims:
        return {}
    temp = max(temperature, 1e-4)
    max_v = max(sims.values())
    exps = {k: math.exp((v - max_v) / temp) for k, v in sims.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def _get_candidate_vectors(candidates: dict[str, list[str]]) -> Optional[dict[str, list[list[float]]]]:
    """懒加载并缓存候选类别原型向量（复用共享 BGE-M3）。"""
    key = tuple((k, tuple(v)) for k, v in sorted(candidates.items()))
    with _proto_lock:
        if key in _proto_cache:
            return _proto_cache[key]

    flat_texts: list[str] = []
    spans: list[tuple[str, int, int]] = []
    for label, phrases in candidates.items():
        valid = [p.strip() for p in phrases if isinstance(p, str) and p.strip()]
        if not valid:
            valid = [label]
        start = len(flat_texts)
        flat_texts.extend(valid)
        spans.append((label, start, len(flat_texts)))

    vecs = encode_texts(flat_texts, normalize=True)
    if not vecs:
        return None

    built = {label: vecs[s:e] for label, s, e in spans}
    with _proto_lock:
        if len(_proto_cache) > 64:
            _proto_cache.clear()
        _proto_cache[key] = built
    return built


def _choose_local_bge(
    query: str,
    candidates: dict[str, list[str]],
    *,
    fallback_label: str,
    threshold: float,
    min_sim: float,
    min_margin: float,
    temperature: Optional[float] = None,
) -> Optional[JudgmentChoiceResult]:
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q or not candidates:
        return None

    proto_vecs = _get_candidate_vectors(candidates)
    if proto_vecs is None:
        return None

    q_vecs = encode_texts([q], normalize=True)
    if not q_vecs:
        return None
    q_vec = q_vecs[0]

    raw_sims: dict[str, float] = {}
    for label, pvecs in proto_vecs.items():
        raw_sims[label] = max((_dot(q_vec, pv) for pv in pvecs), default=-1.0)

    temp = temperature if temperature is not None else float(getattr(get_agent_config(), "judgment_temperature", 0.08))
    probs = _softmax_probs(raw_sims, temperature=temp)
    ranked = sorted(raw_sims.items(), key=lambda item: item[1], reverse=True)
    top_label, top_sim = ranked[0]
    second_sim = ranked[1][1] if len(ranked) > 1 else -1.0
    margin = top_sim - second_sim
    conf = round(float(probs.get(top_label, 0.0)), 4)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    if top_sim < min_sim:
        return JudgmentChoiceResult(
            choice=fallback_label,
            raw_choice=top_label,
            confidence=conf,
            accepted=False,
            abstained=True,
            source="bge_judgment",
            scores={k: round(v, 4) for k, v in raw_sims.items()},
            latency_ms=elapsed_ms,
            reason=f"最高语义相似度 {top_sim:.3f} 低于兜底阈值 {min_sim:.3f}",
        )

    if conf < threshold or (len(ranked) > 1 and margin < min_margin):
        return JudgmentChoiceResult(
            choice=fallback_label,
            raw_choice=top_label,
            confidence=conf,
            accepted=False,
            abstained=True,
            source="bge_judgment",
            scores={k: round(v, 4) for k, v in raw_sims.items()},
            latency_ms=elapsed_ms,
            reason=f"置信度闸门未通过 (conf={conf:.3f}<{threshold:.2f} 或 margin={margin:.3f}<{min_margin:.3f})",
        )

    return JudgmentChoiceResult(
        choice=top_label,
        raw_choice=top_label,
        confidence=conf,
        accepted=True,
        abstained=False,
        source="bge_judgment",
        scores={k: round(v, 4) for k, v in raw_sims.items()},
        latency_ms=elapsed_ms,
        reason="",
    )


def _parse_retry_after(resp: httpx.Response, cap_seconds: float) -> Optional[float]:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        if val >= 0:
            return min(val, cap_seconds)
    except ValueError:
        return None
    return None


async def _call_jev_choice_api(
    query: str,
    candidate_labels: list[str],
    *,
    fallback_label: str,
    threshold: float,
) -> Optional[JudgmentChoiceResult]:
    """
    调用私有化/内网 System One (Jev) choice 接口。
    - 强制追加 fallback_label 兜底项
    - 仅重试 429/529/502/503/504 与网络瞬态错误；400/401/403/422 立即快速失败
    - 每次请求显式传入 timeout=
    """
    cfg = get_agent_config()
    if not cfg.judgment_enabled or not (cfg.judgment_api_url or "").strip():
        return None

    options = list(dict.fromkeys(list(candidate_labels) + [fallback_label]))
    within_budget, total_pairs = check_batch_budget(1, len(options))
    if not within_budget:
        return JudgmentChoiceResult(
            choice=fallback_label,
            raw_choice=fallback_label,
            confidence=0.0,
            accepted=False,
            abstained=True,
            source="jev_budget_guard",
            reason=f"候选预算超限 ({total_pairs} > {DEFAULT_MAX_BATCH_PAIRS})",
        )

    url = cfg.judgment_api_url.rstrip("/")
    if not url.endswith("/v1/systemone") and not url.endswith("/choice"):
        url = f"{url}/v1/systemone"

    headers = {"Content-Type": "application/json"}
    if cfg.judgment_api_key:
        headers["Authorization"] = f"Bearer {cfg.judgment_api_key}"

    payload = {
        "model": cfg.judgment_model,
        "primitive": "choice",
        "query": query,
        "candidates": options,
    }

    max_retries = max(0, int(cfg.interactive_max_retries))
    base_delay = float(cfg.interactive_base_delay)
    max_delay = float(cfg.interactive_max_delay)
    timeout = float(cfg.judgment_timeout)

    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            async with get_http_client(timeout=timeout) as client:
                resp = await client.post(url, json=payload, headers=headers, timeout=timeout)

            if resp.status_code in _NON_RETRYABLE_JEV_STATUS:
                last_err = f"HTTP {resp.status_code}"
                break

            if resp.status_code in _RETRYABLE_JEV_STATUS:
                last_err = f"HTTP {resp.status_code}"
                if attempt < max_retries:
                    delay = _parse_retry_after(resp, max_delay)
                    if delay is None:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                    await asyncio.sleep(delay)
                    continue
                break

            resp.raise_for_status()
            data = resp.json()
            raw_choice = str(data.get("choice") or "").strip()
            try:
                conf = float(data.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            conf = max(0.0, min(1.0, conf))
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

            # 第一道门（选项即边界 + 兜底项）与第二道门（置信度硬闸门）
            valid_real = set(candidate_labels) - {fallback_label}
            if raw_choice not in valid_real or conf < threshold:
                return JudgmentChoiceResult(
                    choice=fallback_label,
                    raw_choice=raw_choice or fallback_label,
                    confidence=round(conf, 4),
                    accepted=False,
                    abstained=True,
                    source="jev_api",
                    latency_ms=elapsed_ms,
                    reason=f"Jev 双门控未通过 (raw={raw_choice!r}, conf={conf:.3f}, threshold={threshold:.2f})",
                )

            return JudgmentChoiceResult(
                choice=raw_choice,
                raw_choice=raw_choice,
                confidence=round(conf, 4),
                accepted=True,
                abstained=False,
                source="jev_api",
                latency_ms=elapsed_ms,
                reason="",
            )
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                await asyncio.sleep(min(base_delay * (2 ** attempt), max_delay))
                continue
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            break

    return None if not last_err else JudgmentChoiceResult(
        choice=fallback_label,
        raw_choice=fallback_label,
        confidence=None,
        accepted=False,
        abstained=True,
        source="jev_api_error",
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        reason=last_err,
    )


def choose_sync(
    query: str,
    candidates: dict[str, list[str]],
    *,
    fallback_label: str = "uncertain",
    threshold: float = 0.60,
    min_sim: float = 0.42,
    min_margin: float = 0.04,
    temperature: Optional[float] = None,
    heuristic_fallback: Optional[Callable[[str], str]] = None,
) -> JudgmentChoiceResult:
    """同步本地判断层选择（BGE-M3 原型判别 → 启发式/兜底）。"""
    local = _choose_local_bge(
        query,
        candidates,
        fallback_label=fallback_label,
        threshold=threshold,
        min_sim=min_sim,
        min_margin=min_margin,
        temperature=temperature,
    )
    if local is not None and local.accepted:
        return local

    if heuristic_fallback is not None:
        t0 = time.perf_counter()
        picked = heuristic_fallback(query)
        valid_real = set(candidates.keys()) - {fallback_label}
        accepted = picked in valid_real
        return JudgmentChoiceResult(
            choice=picked if accepted else fallback_label,
            raw_choice=picked,
            confidence=None,
            accepted=accepted,
            abstained=not accepted,
            source="heuristic",
            scores=local.scores if local else {},
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            reason=local.reason if local else "bge_unavailable",
        )

    if local is not None:
        return local

    return JudgmentChoiceResult(
        choice=fallback_label,
        raw_choice=fallback_label,
        confidence=None,
        accepted=False,
        abstained=True,
        source="fallback",
        reason="judgment_unavailable",
    )


async def _choose_local_bge_async(
    query: str,
    candidates: dict[str, list[str]],
    *,
    fallback_label: str,
    threshold: float,
    min_sim: float,
    min_margin: float,
    temperature: Optional[float] = None,
) -> Optional[JudgmentChoiceResult]:
    """将本地 BGE-M3 同步推理隔离到工作线程，避免阻塞主异步事件循环。"""
    return await asyncio.to_thread(
        _choose_local_bge,
        query,
        candidates,
        fallback_label=fallback_label,
        threshold=threshold,
        min_sim=min_sim,
        min_margin=min_margin,
        temperature=temperature,
    )


async def choose(
    query: str,
    candidates: dict[str, list[str]],
    *,
    fallback_label: str = "uncertain",
    threshold: float = 0.60,
    min_sim: float = 0.42,
    min_margin: float = 0.04,
    temperature: Optional[float] = None,
    llm_fallback: Optional[Callable[[str], Awaitable[tuple[str, str]]]] = None,
    heuristic_fallback: Optional[Callable[[str], str]] = None,
) -> JudgmentChoiceResult:
    """
    异步判断层选择（三级回落）：
    1. 判断层优先：私有化 Jev API（若开启）或本地共享 BGE-M3 原型判别；
    2. LLM 回落：仅当判断层不可用或弃权时触发，严格白名单校验且绝不伪造置信度；
    3. 启发式/安全兜底：返回 fallback_label，不强行锁死错误选项。
    """
    valid_real = set(candidates.keys()) - {fallback_label}

    jev_res = await _call_jev_choice_api(
        query,
        list(candidates.keys()),
        fallback_label=fallback_label,
        threshold=threshold,
    )
    if jev_res is not None and jev_res.accepted:
        return jev_res

    local_res = await _choose_local_bge_async(
        query,
        candidates,
        fallback_label=fallback_label,
        threshold=threshold,
        min_sim=min_sim,
        min_margin=min_margin,
        temperature=temperature,
    )
    if local_res is not None and local_res.accepted:
        return local_res

    if llm_fallback is not None:
        t0 = time.perf_counter()
        try:
            raw_choice, llm_source = await llm_fallback(query)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            if raw_choice in valid_real:
                return JudgmentChoiceResult(
                    choice=raw_choice,
                    raw_choice=raw_choice,
                    confidence=None,  # 回落 LLM 不携带可靠置信度，绝不伪造
                    accepted=True,
                    abstained=False,
                    source=llm_source or "llm_fallback",
                    scores=local_res.scores if local_res else {},
                    latency_ms=elapsed_ms,
                    reason=local_res.reason if local_res else (jev_res.reason if jev_res else ""),
                )
        except Exception as exc:
            pass

    if heuristic_fallback is not None:
        picked = heuristic_fallback(query)
        accepted = picked in valid_real
        return JudgmentChoiceResult(
            choice=picked if accepted else fallback_label,
            raw_choice=picked,
            confidence=None,
            accepted=accepted,
            abstained=not accepted,
            source="heuristic",
            scores=local_res.scores if local_res else {},
            reason=local_res.reason if local_res else "fallback",
        )

    if local_res is not None:
        return local_res
    if jev_res is not None:
        return jev_res

    return JudgmentChoiceResult(
        choice=fallback_label,
        raw_choice=fallback_label,
        confidence=None,
        accepted=False,
        abstained=True,
        source="fallback",
        reason="all_tiers_abstained",
    )


def _lexical_overlap(a: str, b: str) -> float:
    ta = set(_CN_TERM_RE.findall((a or "").lower()))
    tb = set(_CN_TERM_RE.findall((b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta)


def score_text(query: str, text: str, max_level: int = 5) -> JudgmentScoreResult:
    """分档打分原语 (score)：评估文本与查询的支撑相关性。"""
    t0 = time.perf_counter()
    q = (query or "").strip()
    t = (text or "").strip()
    if not q or not t:
        return JudgmentScoreResult(score=0.0, level=1, confidence=0.0, source="empty", latency_ms=0.0)

    vecs = encode_texts([q, t], normalize=True)
    if vecs and len(vecs) == 2:
        sim = max(0.0, min(1.0, _dot(vecs[0], vecs[1])))
        src = "bge_score"
    else:
        sim = max(0.0, min(1.0, _lexical_overlap(q, t)))
        src = "lexical_score"

    lvl = max(1, min(max_level, int(round(sim * (max_level - 1))) + 1))
    return JudgmentScoreResult(
        score=round(sim, 4),
        level=lvl,
        confidence=round(sim, 4),
        source=src,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


def _normalize_period_token(raw: str) -> str:
    s = (raw or "").strip()
    if not s or s == "未披露":
        return ""
    m = _PERIOD_NORM_RE.search(s)
    if not m:
        return ""
    year = m.group(1)
    q = m.group(2)
    if not q and m.group(3):
        cn_map = {"一": "1", "二": "2", "三": "3", "四": "4"}
        q = cn_map.get(m.group(3), "")
    if q:
        return f"{year}Q{q}"
    if "中报" in s or "半年度" in s:
        return f"{year}H1"
    if "年报" in s or "年" in s:
        return year
    return year


def verify_truth(
    claim: str,
    evidence: str,
    *,
    claim_period: str = "",
    evidence_period: str = "",
    threshold: float = 0.56,
    unsupported_threshold: float = 0.30,
) -> JudgmentTruthResult:
    """
    陈述核验原语 (noul)：判断草稿陈述是否被给定证据原文支撑。
    返回三态 verdict: "supported" | "unsupported" | "uncertain"。
    """
    t0 = time.perf_counter()
    c = (claim or "").strip()
    ev = (evidence or "").strip()
    if not c or not ev:
        return JudgmentTruthResult(
            verdict="uncertain",
            probability=0.0,
            accepted=False,
            source="empty_input",
            latency_ms=0.0,
            reason="陈述或证据为空",
        )

    # 确定性报告期冲突检查（如草稿 2025Q3 vs 证据 2024Q3）
    cp = _normalize_period_token(claim_period)
    ep = _normalize_period_token(evidence_period)
    if cp and ep and cp != ep:
        # 若草稿只写年份(2025)而证据为 2025Q3 可兼容；年份或同级别季度不同则明确冲突
        same_year_superset = (len(cp) == 4 and ep.startswith(cp)) or (len(ep) == 4 and cp.startswith(ep))
        if not same_year_superset:
            return JudgmentTruthResult(
                verdict="unsupported",
                probability=0.10,
                accepted=True,
                source="period_conflict",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                reason=f"报告期不一致：草稿={cp} vs 证据={ep}",
            )

    # 数字与词面重合
    ev_clean = ev.replace(",", "").replace("，", "")
    claim_nums = _NUMBER_TOKEN_RE.findall(c.replace(",", "").replace("，", ""))
    num_score = 1.0
    if claim_nums:
        matched_nums = sum(1 for n in claim_nums if n.split()[0] in ev_clean)
        num_score = matched_nums / len(claim_nums)
        if matched_nums == 0:
            return JudgmentTruthResult(
                verdict="unsupported",
                probability=0.18,
                accepted=True,
                source="numeric_mismatch",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                reason="陈述关键数字未在证据原文中出现",
            )

    lex_sim = _lexical_overlap(c, ev)
    vecs = encode_texts([c, ev], normalize=True)
    if vecs and len(vecs) == 2:
        sem_sim = max(0.0, min(1.0, _dot(vecs[0], vecs[1])))
        prob = 0.65 * sem_sim + 0.20 * num_score + 0.15 * lex_sim
        src = "bge_noul"
    else:
        prob = 0.55 * num_score + 0.45 * lex_sim
        src = "lexical_noul"

    prob = round(max(0.0, min(1.0, prob)), 4)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    if prob >= threshold:
        return JudgmentTruthResult(
            verdict="supported",
            probability=prob,
            accepted=True,
            source=src,
            latency_ms=elapsed_ms,
        )
    if prob <= unsupported_threshold:
        return JudgmentTruthResult(
            verdict="unsupported",
            probability=prob,
            accepted=True,
            source=src,
            latency_ms=elapsed_ms,
            reason=f"语义支撑度过低 ({prob:.3f})",
        )
    return JudgmentTruthResult(
        verdict="uncertain",
        probability=prob,
        accepted=False,
        source=src,
        latency_ms=elapsed_ms,
        reason=f"处于灰区 ({prob:.3f})，建议人工复核",
    )
