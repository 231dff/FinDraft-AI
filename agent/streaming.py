"""
智能搜索助手 — SSE 流式传输编排器 (支持自动降级 + 空回复强行兜底)
"""
from __future__ import annotations

import json
import sys
import traceback
import time
import asyncio
import re
from typing import AsyncGenerator, Optional

from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from agent.models import GeneratedAnswer, Source
from agent.tools import get_status_bar
from config import (
    get_agent_config,
    get_tdai_config,
    resolve_llm_connection,
    get_api_config,
)
from memory.user_store import get_user_store
from memory.memory_manager import get_memory_manager
from memory.tdai_adapter import get_tdai_adapter
from utils.audit_chain import get_audit_chain
from utils.evidence_validator import (
    advance_stage,
    get_calc_notes,
    get_evidence_pool,
    get_stage_sequence,
    get_tool_trace,
    detect_red_lines,
    validate_draft,
)
from utils.guardrails import check_input_guardrails, check_tool_abuse_input
from utils.semantic_guard import acheck_semantic_input_guard, check_preflight_gate
from utils.helpers import count_tokens, generate_session_id
from utils.llm_factory import build_llm
from utils.metrics import record_prompt_cache
from utils.trace import RunTrace, get_trace_store, new_run_id


# ============================================================
# Unicode 安全层
# ============================================================
def _safe_str(value) -> str:
    """确保字符串可以被 UTF-8 编码，孤立 surrogate 替换为 '?'。"""
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:
            return ""
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-8", errors="replace").decode("utf-8")


def _sse_event(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    payload = _safe_str(payload)
    event = _safe_str(event)
    return f"event: {event}\ndata: {payload}\n\n"


_STREAM_SENT_END_RE = re.compile(r"[。！？\n；;]")


class SentenceStreamGuard:
    """
    流式句级滑动缓冲护栏：
    攒够完整句子（或达到 max_buffer_chars）后再过轻量红线检查，
    命中越权红线的句子直接扣留不推向前端 token 流。
    """

    def __init__(self, max_buffer_chars: int = 48):
        self.max_buffer_chars = max(16, int(max_buffer_chars))
        self._buf = ""
        self.blocked_segments: list[str] = []
        self.red_line_reasons: list[str] = []

    def _inspect_and_emit(self, segment: str) -> list[str]:
        if not segment:
            return []
        hit, reasons = detect_red_lines(segment)
        if hit:
            self.blocked_segments.append(segment)
            for r in reasons:
                if r not in self.red_line_reasons:
                    self.red_line_reasons.append(r)
            return []
        return [segment]

    def feed(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            m = _STREAM_SENT_END_RE.search(self._buf)
            if m:
                end = m.end()
                seg = self._buf[:end]
                self._buf = self._buf[end:]
                out.extend(self._inspect_and_emit(seg))
            elif len(self._buf) >= self.max_buffer_chars:
                seg = self._buf
                self._buf = ""
                out.extend(self._inspect_and_emit(seg))
            else:
                break
        return out

    def flush(self) -> list[str]:
        if not self._buf:
            return []
        seg = self._buf
        self._buf = ""
        return self._inspect_and_emit(seg)


def _extract_prompt_cache_usage(output_msg) -> tuple[int, int]:
    """从 LangChain AIMessage 的 usage_metadata / response_metadata 中提取 (prompt_tokens, cached_tokens)。"""
    if output_msg is None:
        return 0, 0
    prompt_tokens = 0
    cached_tokens = 0

    um = getattr(output_msg, "usage_metadata", None)
    if isinstance(um, dict):
        prompt_tokens = int(um.get("input_tokens") or 0)
        details = um.get("input_token_details") or {}
        if isinstance(details, dict):
            cached_tokens = int(details.get("cache_read") or details.get("cached_tokens") or 0)

    if prompt_tokens == 0:
        rm = getattr(output_msg, "response_metadata", None)
        if isinstance(rm, dict):
            tu = rm.get("token_usage") or rm.get("usage") or {}
            if isinstance(tu, dict):
                prompt_tokens = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
                ptd = tu.get("prompt_tokens_details") or {}
                if isinstance(ptd, dict):
                    cached_tokens = int(ptd.get("cached_tokens") or 0)
                if cached_tokens == 0:
                    cached_tokens = int(tu.get("prompt_cache_hit_tokens") or 0)

    return prompt_tokens, cached_tokens


def _extract_sources_from_tool_output(output) -> list[Source]:
    sources: list[Source] = []
    seen: set[str] = set()

    def _consume(payload: dict):
        for item in payload.get("sources", []):
            url = item.get("url", "")
            if url and url not in seen:
                seen.add(url)
                sources.append(
                    Source(
                        url=url,
                        title=_safe_str(item.get("title", "")),
                        snippet=_safe_str(item.get("snippet", "")),
                        evidence_id=_safe_str(item.get("evidence_id", "")),
                        period=_safe_str(item.get("period", "")),
                    )
                )

    content = output.content if isinstance(output, ToolMessage) else output
    if isinstance(content, str):
        try:
            payload = json.loads(content)
            if isinstance(payload, dict):
                _consume(payload)
        except (json.JSONDecodeError, TypeError):
            pass
    elif isinstance(content, dict):
        _consume(content)
    return sources


async def run_stream_sse(
    agent,
    user_query: str,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    model_override: Optional[str] = None,
    llm_provider: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    mcp_config: Optional[dict] = None,
    enable_deep_think: Optional[bool] = True,
    enable_search: Optional[bool] = True,
    # ★ Day 3.1: 意图分类轻量模型（可选）
    router_model: Optional[str] = None,
    router_api_base: Optional[str] = None,
    router_api_key: Optional[str] = None,
    fallback_model: Optional[str] = None,
    fallback_api_base: Optional[str] = None,
    fallback_api_key: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    agent_cfg = get_agent_config()
    tdai_cfg = get_tdai_config()

    if session_id is None:
        session_id = generate_session_id()
    if session_id not in agent._sessions:
        restored = get_user_store().get_history(user_id, session_id) if user_id else []
        agent._sessions[session_id] = restored
    history = agent._sessions[session_id]

    history.append({"role": "user", "content": _safe_str(user_query)})
    agent._sessions[session_id] = history

    start = time.perf_counter()
    answer_text = ""
    sources: list[Source] = []
    saved_to_history = False
    in_reasoning_mode = False
    tag_buffer = ""

    is_fallback_mode = False
    last_tool_output = ""
    run_id = new_run_id()

    try:
        # 输入护栏 + 工具滥用检测（Day 18）+ 语义/多轮护栏
        guard = check_input_guardrails(user_query)
        if not guard.blocked:
            guard = check_tool_abuse_input(user_query)
        if not guard.blocked:
            guard = await acheck_semantic_input_guard(user_query, history=history[:-1])
        if guard.blocked:
            refusal = f"抱歉，{guard.reason or '该请求不符合安全与合规边界'}，已拒绝处理。"
            try:
                blocked_trace = RunTrace(
                    run_id=run_id,
                    session_id=session_id,
                    user_id=user_id or "",
                    query=_safe_str(user_query),
                    intent="compliance",
                    skill_version=agent_cfg.skill_version,
                    prompt_version=agent_cfg.prompt_version,
                    model=model_override or "",
                    stage_sequence=["blocked"],
                    warnings=[guard.reason] if guard.reason else [],
                    red_line_triggered=True,
                    red_line_reasons=[guard.reason] if guard.reason else ["input_guard_blocked"],
                    traceability_rate=1.0,
                    confidence_level="low",
                    deferred=True,
                    latency_ms=0.0,
                    tokens_used=count_tokens(refusal),
                )
                get_trace_store().save(blocked_trace)
                get_audit_chain().append_step(
                    trace_id=run_id,
                    step_type="input_guard_blocked",
                    input_text=_safe_str(user_query),
                    output_text=refusal,
                    metadata={"session_id": session_id, "reason": guard.reason or ""},
                )
            except Exception as exc:
                print(f"[Trace/Audit] guard_blocked 保存失败: {exc}", file=sys.stderr, flush=True)
            yield _sse_event(
                "meta_update",
                {
                    "run_id": run_id,
                    "analysis_stage": "blocked",
                    "evidence_coverage": "0/5 required dimensions",
                    "tool_budget_remaining": 10,
                    "red_line_triggered": True,
                    "confidence_level": "low",
                    "warnings": [guard.reason],
                    "evidence_items": [],
                },
            )
            yield _sse_event("token", {"text": refusal})
            yield _sse_event("sources", {"sources": []})
            yield _sse_event(
                "done",
                {
                    "confidence": 0.0,
                    "confidence_level": "low",
                    "latency_ms": 0.0,
                    "tokens_used": count_tokens(refusal),
                    "is_fallback": True,
                    "red_line_triggered": True,
                    "deferred": True,
                    "run_id": run_id,
                },
            )
            saved_to_history = True
            return

        preflight = check_preflight_gate(user_query)
        if preflight.action == "short_circuit":
            reply = _safe_str(preflight.response_text)
            try:
                pf_trace = RunTrace(
                    run_id=run_id,
                    session_id=session_id,
                    user_id=user_id or "",
                    query=_safe_str(user_query),
                    intent="general",
                    skill_version=agent_cfg.skill_version,
                    prompt_version=agent_cfg.prompt_version,
                    model=model_override or "",
                    stage_sequence=["preflight_short_circuit"],
                    warnings=[preflight.reason] if preflight.reason else [],
                    red_line_triggered=False,
                    traceability_rate=1.0,
                    confidence_level="high",
                    confidence_score=preflight.confidence,
                    calibrated_confidence=preflight.confidence,
                    deferred=False,
                    latency_ms=0.0,
                    tokens_used=count_tokens(reply),
                )
                get_trace_store().save(pf_trace)
                get_audit_chain().append_step(
                    trace_id=run_id,
                    step_type="preflight_short_circuit",
                    input_text=_safe_str(user_query),
                    output_text=reply,
                    metadata={"session_id": session_id, "category": preflight.category},
                )
            except Exception as exc:
                print(f"[Trace/Audit] preflight 保存失败: {exc}", file=sys.stderr, flush=True)
            yield _sse_event(
                "meta_update",
                {
                    "run_id": run_id,
                    "analysis_stage": "preflight_short_circuit",
                    "evidence_coverage": "0/5 required dimensions",
                    "tool_budget_remaining": 10,
                    "red_line_triggered": False,
                    "confidence_level": "high",
                    "warnings": [preflight.reason] if preflight.reason else [],
                    "evidence_items": [],
                },
            )
            yield _sse_event("token", {"text": reply})
            yield _sse_event("sources", {"sources": []})
            yield _sse_event(
                "done",
                {
                    "confidence": preflight.confidence,
                    "confidence_level": "high",
                    "latency_ms": 0.0,
                    "tokens_used": count_tokens(reply),
                    "is_fallback": False,
                    "red_line_triggered": False,
                    "deferred": False,
                    "run_id": run_id,
                },
            )
            saved_to_history = True
            return

        yield _sse_event("progress", {"node": "generate", "message": "正在思考如何回答..."})
        yield _sse_event(
            "meta_update",
            {
                "run_id": run_id,
                "analysis_stage": "retrieval",
                "evidence_coverage": "0/5 required dimensions",
                "tool_budget_remaining": 10,
                "skill_version": agent_cfg.skill_version,
                "prompt_version": agent_cfg.prompt_version,
                "evidence_items": [],
            },
        )

        dynamic_episodes = ""
        if tdai_cfg.tdai_enabled:
            memory_context = await get_tdai_adapter().recall(user_id, session_id, user_query)
        else:
            mm = get_memory_manager()
            memory_context = mm.recall_session_snapshot(user_id, session_id) if user_id else ""
            dynamic_episodes = mm.render_episodes_block(user_id, user_query) if user_id else ""

        stream = agent._react.astream_events(
            user_query,
            history,
            memory_context=memory_context,
            user_id=user_id,
            model_override=model_override,
            api_base=api_base,
            api_key=api_key,
            mcp_config=mcp_config,
            enable_deep_think=enable_deep_think,
            enable_search=enable_search,
            # ★ Day 3.1: 意图分类轻量模型透传
            router_model=router_model,
            router_api_base=router_api_base,
            router_api_key=router_api_key,
            dynamic_episodes=dynamic_episodes,
        )
        aiter = stream.__aiter__()

        first_chunk_received = False
        stream_guard = SentenceStreamGuard() if agent_cfg.stream_sentence_guard_enabled else None
        emitted_any_token = False

        def _is_compliance_buffered() -> bool:
            if not agent_cfg.compliance_buffer_before_flush:
                return False
            cur_intent = (get_status_bar() or {}).get("intent", "general")
            return cur_intent in ("compliance", "uncertain_compliance")

        while True:
            try:
                timeout = 20.0 if first_chunk_received else 60.0
                event = await asyncio.wait_for(aiter.__anext__(), timeout=timeout)
            except asyncio.TimeoutError:
                if not first_chunk_received and not is_fallback_mode:
                    print("[SSE] 主模型响应超时，触发降级策略...")
                    sys.stdout.flush()
                    is_fallback_mode = True
                    yield _sse_event(
                        "progress",
                        {"node": "fallback", "message": "网络延迟过高，已为您切换极速直出模式..."},
                    )

                    try:
                        conn = resolve_llm_connection()
                        api_cfg = get_api_config()

                        f_model = fallback_model or conn["model"]
                        f_base = fallback_api_base or conn["base"]
                        f_key = fallback_api_key or api_key or api_cfg.llm_api_key.get_secret_value()

                        fast_llm = build_llm(
                            model=f_model, base_url=f_base, api_key=f_key, streaming=True
                        )

                        fast_msgs = [
                            SystemMessage(content="你是一个极速助手，请直接、简短地回答用户。不要使用任何工具。")
                        ]
                        if memory_context:
                            fast_msgs.append(SystemMessage(content=memory_context))
                        fast_msgs.append(HumanMessage(content=user_query))

                        fallback_stream = fast_llm.astream(fast_msgs)
                        aiter = fallback_stream.__aiter__()
                        continue
                    except Exception as e:
                        print(f"[SSE] 降级模型请求失败: {e}")
                        sys.stdout.flush()
                        yield _sse_event("error", {"message": "降级模型请求失败", "code": "FallbackError"})
                        break
                else:
                    yield _sse_event("heartbeat", {"status": "thinking"})
                    continue
            except StopAsyncIteration:
                break

            if is_fallback_mode:
                text = getattr(event, "content", "") or ""
                if not isinstance(text, str):
                    text = str(text)
                text = _safe_str(text)
                if text:
                    first_chunk_received = True
                    answer_text += text
                    yield _sse_event("token", {"text": text})
                continue

            kind = event.get("event", "")
            data = event.get("data", {})

            if kind == "on_chat_model_stream":
                chunk = data.get("chunk")
                if getattr(chunk, "tool_call_chunks", None):
                    continue

                text = getattr(chunk, "content", "") or ""
                if not isinstance(text, str):
                    text = str(text)
                text = _safe_str(text)

                reasoning = ""
                if hasattr(chunk, "additional_kwargs"):
                    reasoning = (
                        chunk.additional_kwargs.get("reasoning_content", "")
                        or chunk.additional_kwargs.get("reasoning", "")
                    )
                if not reasoning and hasattr(chunk, "response_metadata"):
                    reasoning = chunk.response_metadata.get("reasoning_content", "")
                reasoning = _safe_str(reasoning) if reasoning else ""

                if reasoning:
                    yield _sse_event("reasoning", {"text": reasoning})

                if not text:
                    continue

                first_chunk_received = True

                text = tag_buffer + text
                tag_buffer = ""
                compliance_buffered = _is_compliance_buffered()
                while text:
                    if not in_reasoning_mode:
                        if "<thought>" in text:
                            before, after = text.split("<thought>", 1)
                            if before:
                                answer_text += before
                                if not compliance_buffered:
                                    segs = stream_guard.feed(before) if stream_guard else [before]
                                    for seg in segs:
                                        emitted_any_token = True
                                        yield _sse_event("token", {"text": seg})
                            in_reasoning_mode = True
                            text = after
                        elif text.endswith("<") or text.endswith("<t") or text.endswith("<th"):
                            tag_buffer = text
                            break
                        else:
                            answer_text += text
                            if not compliance_buffered:
                                segs = stream_guard.feed(text) if stream_guard else [text]
                                for seg in segs:
                                    emitted_any_token = True
                                    yield _sse_event("token", {"text": seg})
                            break
                    else:
                        if "</thought>" in text:
                            before, after = text.split("</thought>", 1)
                            if before:
                                yield _sse_event("reasoning", {"text": before})
                            in_reasoning_mode = False
                            text = after
                        elif text.endswith("<") or text.endswith("</t") or text.endswith("</th"):
                            tag_buffer = text
                            break
                        else:
                            yield _sse_event("reasoning", {"text": text})
                            break

            elif kind == "on_chat_model_end":
                p_toks, c_toks = _extract_prompt_cache_usage(data.get("output"))
                if p_toks > 0:
                    record_prompt_cache(p_toks, c_toks)

            elif kind == "on_tool_start":
                name = event.get("name", "")
                if "search" in name:
                    tool_input = data.get("input", {}) or {}
                    q = _safe_str(tool_input.get("query", "") or "")
                    yield _sse_event(
                        "progress",
                        {"node": "search", "message": f"正在深度检索并精读网页: {q[:30]}..."},
                    )
                elif "spawn_search_worker" in name:
                    yield _sse_event(
                        "progress",
                        {"node": "search", "message": "正在委派子 Agent 进行多维度检索..."},
                    )
                elif "load_skill" in name:  # ★ Day 2: 前端可见 Skill 加载
                    tool_input = data.get("input", {}) or {}
                    sname = _safe_str(tool_input.get("name", "") or "")
                    yield _sse_event(
                        "progress",
                        {"node": "skill", "message": f"正在加载 Skill: {sname}"},
                    )

            elif kind == "on_tool_end":
                name = event.get("name", "")
                if "search" in name or "spawn_search_worker" in name:
                    yield _sse_event(
                        "progress",
                        {"node": "generate", "message": "网页精读完毕，正在提炼核心事实并生成回答..."},
                    )

                raw_out = data.get("output")
                if isinstance(raw_out, ToolMessage):
                    last_tool_output = _safe_str(raw_out.content) if isinstance(raw_out.content, str) else str(raw_out.content)
                elif isinstance(raw_out, str):
                    last_tool_output = _safe_str(raw_out)

                for s in _extract_sources_from_tool_output(raw_out):
                    if not any(x.url == s.url for x in sources):
                        sources.append(s)

                sb = get_status_bar()
                ev_pool = get_evidence_pool()
                if sb or ev_pool:
                    yield _sse_event(
                        "meta_update",
                        {
                            "run_id": run_id,
                            "analysis_stage": sb.get("analysis_stage", "retrieval"),
                            "evidence_coverage": sb.get("evidence_coverage", "0/5 required dimensions"),
                            "tool_budget_remaining": sb.get("tool_budget_remaining", 10),
                            "report_period": sb.get("report_period", "unknown"),
                            "intent": sb.get("intent", "general"),
                            "evidence_items": [e.to_dict() for e in ev_pool],
                        },
                    )

        # 刷新句级流式缓冲末尾残留片段
        if stream_guard and not is_fallback_mode and not _is_compliance_buffered():
            for seg in stream_guard.flush():
                emitted_any_token = True
                yield _sse_event("token", {"text": seg})

        # 空回复兜底机制
        if not answer_text.strip() and not is_fallback_mode:
            print("[SSE] 检测到模型空回复，启动强制收尾机制...")
            sys.stdout.flush()
            yield _sse_event("progress", {"node": "generate", "message": "正在进行最后的答案整理..."})

            try:
                conn = resolve_llm_connection()
                api_cfg = get_api_config()
                f_model = model_override or conn["model"]
                f_base = api_base or conn["base"]
                f_key = api_key or api_cfg.llm_api_key.get_secret_value()

                rescue_llm = build_llm(model=f_model, base_url=f_base, api_key=f_key, streaming=True)

                rescue_msgs = [
                    SystemMessage(content="你是一个总结助手。请直接基于提供的搜索结果回答用户问题。严禁输出任何工具调用代码或废话。"),
                    HumanMessage(content=f"用户问题：{user_query}\n\n搜索结果：\n{last_tool_output[:5000]}"),
                ]

                rescue_stream = rescue_llm.astream(rescue_msgs)
                async for chunk in rescue_stream:
                    text = getattr(chunk, "content", "") or ""
                    if not isinstance(text, str):
                        text = str(text)
                    text = _safe_str(text)
                    if text:
                        answer_text += text
                        yield _sse_event("token", {"text": text})
            except Exception as e:
                print(f"[SSE] 强制收尾失败: {e}")
                sys.stdout.flush()
                answer_text = "（系统提示：由于网络波动，生成最终总结时失败。请尝试重新提问。）"
                yield _sse_event("token", {"text": answer_text})

        # 最终出口二次 sanitize，防止 answer_text 里遗留的坏字符被写进 history / DB
        answer_text = _safe_str(answer_text)

        # Day 4 / Day 16 / Day 17: 独立证据校验 + 红线检查 + 风险校准延迟策略
        sb = get_status_bar()
        ev_pool = get_evidence_pool()
        intent = sb.get("intent", "general")
        intent_source = sb.get("intent_source", "")
        intent_confidence = sb.get("intent_confidence")
        advance_stage("cross_check")
        cov_str = sb.get("evidence_coverage", "0/5")
        try:
            cov_count = int(str(cov_str).split("/")[0])
        except Exception:
            cov_count = len(ev_pool)

        validation = validate_draft(
            answer_text,
            evidence_pool=ev_pool,
            calc_notes=get_calc_notes(),
            intent=intent,
            evidence_coverage_count=cov_count,
            deferral_min_dimensions=agent_cfg.deferral_min_dimensions,
            deferral_confidence_threshold=agent_cfg.deferral_confidence_threshold,
        )
        final_stage = "deferred" if validation.deferred else "completed"
        advance_stage(final_stage)

        if validation.warnings or validation.deferred or validation.red_line_triggered:
            answer_text = _safe_str(validation.annotated_text)
            if not emitted_any_token:
                yield _sse_event("token", {"text": answer_text})
            else:
                yield _sse_event("revise", {"text": answer_text})
        elif not emitted_any_token and answer_text.strip():
            yield _sse_event("token", {"text": answer_text})

        elapsed_ms = (time.perf_counter() - start) * 1000
        tokens_used = count_tokens(answer_text)

        try:
            trace_obj = RunTrace(
                run_id=run_id,
                session_id=session_id,
                user_id=user_id or "",
                query=_safe_str(user_query),
                intent=intent,
                skill_version=agent_cfg.skill_version,
                prompt_version=agent_cfg.prompt_version,
                model=model_override or "",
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
            get_trace_store().save(trace_obj)
            if intent != "general" or ev_pool:
                from memory.review_queue import get_blind_review_queue
                get_blind_review_queue().enqueue_from_trace(trace_obj.to_dict(), draft_text=answer_text)
            get_audit_chain().append_step(
                trace_id=run_id,
                step_type="sse_draft_completed",
                input_text=_safe_str(user_query),
                output_text=answer_text,
                metadata={
                    "session_id": session_id,
                    "intent": intent,
                    "intent_source": intent_source,
                    "intent_confidence": intent_confidence,
                    "red_line_triggered": validation.red_line_triggered,
                    "traceability_rate": validation.traceability_rate,
                    "confidence_score": validation.confidence_score,
                    "calibrated_confidence": validation.calibrated_confidence,
                    "deferred": validation.deferred,
                },
            )
        except Exception as exc:
            print(f"[Trace/Audit] 保存失败: {exc}", file=sys.stderr, flush=True)

        answer = GeneratedAnswer(
            query=_safe_str(user_query),
            answer=answer_text,
            sources=sources,
            confidence=validation.calibrated_confidence,
            is_fallback=is_fallback_mode,
            tokens_used=tokens_used,
            latency_ms=elapsed_ms,
            run_id=run_id,
            intent=intent,
            confidence_level=validation.confidence_level,
            red_line_triggered=validation.red_line_triggered,
            deferred=validation.deferred,
            warnings=validation.warnings,
            traceability_rate=validation.traceability_rate,
            evidence_items=[e.to_dict() for e in ev_pool],
        )

        yield _sse_event(
            "meta_update",
            {
                "run_id": run_id,
                "analysis_stage": final_stage,
                "evidence_coverage": sb.get("evidence_coverage", "0/5 required dimensions"),
                "tool_budget_remaining": sb.get("tool_budget_remaining", 10),
                "report_period": sb.get("report_period", "unknown"),
                "intent": intent,
                "confidence_level": validation.confidence_level,
                "traceability_rate": validation.traceability_rate,
                "warnings": validation.warnings,
                "red_line_triggered": validation.red_line_triggered,
                "deferred": validation.deferred,
                "evidence_items": [e.to_dict() for e in ev_pool],
            },
        )
        yield _sse_event(
            "sources",
            {
                "sources": [
                    {
                        "url": s.url,
                        "title": s.title,
                        "snippet": s.snippet,
                        "evidence_id": s.evidence_id,
                        "period": s.period,
                    }
                    for s in answer.sources
                ]
            },
        )
        yield _sse_event(
            "done",
            {
                "confidence": answer.confidence,
                "confidence_level": validation.confidence_level,
                "latency_ms": answer.latency_ms,
                "tokens_used": answer.tokens_used,
                "is_fallback": answer.is_fallback,
                "run_id": run_id,
                "red_line_triggered": validation.red_line_triggered,
                "deferred": validation.deferred,
                "traceability_rate": validation.traceability_rate,
            },
        )

        history.append({"role": "assistant", "content": answer.answer})
        if len(history) > agent_cfg.max_history_turns * 2:
            agent._sessions[session_id] = history[-(agent_cfg.max_history_turns * 2):]
        else:
            agent._sessions[session_id] = history
        if user_id:
            get_user_store().set_history(user_id, session_id, agent._sessions[session_id])
            try:
                mm = get_memory_manager()
                mm.remember(user_id, session_id, "user", _safe_str(user_query))
                mm.remember(user_id, session_id, "assistant", answer.answer)
            except Exception:
                pass
            saved_to_history = True

    except Exception as exc:
        # 强化日志：确保 traceback 一定打到 stderr 且立即 flush
        try:
            traceback.print_exc(file=sys.stderr)
        except Exception as exc:
            print(f"[Trace/Audit] 保存失败: {exc}", file=sys.stderr, flush=True)
        try:
            sys.stderr.flush()
            sys.stdout.flush()
        except Exception as exc:
            print(f"[Trace/Audit] 保存失败: {exc}", file=sys.stderr, flush=True)
        yield _sse_event(
            "error",
            {"message": "服务发生内部错误，请稍后重试", "code": type(exc).__name__},
        )
    finally:
        if not saved_to_history:
            content = answer_text + "\n\n*(异常中断)*" if answer_text else "*(生成异常中断)*"
            history.append({"role": "assistant", "content": _safe_str(content)})
            agent._sessions[session_id] = history
            if user_id:
                get_user_store().set_history(user_id, session_id, history)