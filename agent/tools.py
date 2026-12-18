"""
智能搜索助手 — ReAct 工具集 (极速版)
"""
from __future__ import annotations

import os
os.environ["LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S"] = "0"

import json
import re  # ★ Day 1: frontmatter 解析
import time  # ★ 新增：用于计算耗时
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path  # ★ Day 1: Skill 目录扫描
from typing import Optional

from langchain_core.tools import tool
from tools.registry import search_and_filter_pipeline
from tools.web_extractor import fetch_and_extract
from utils.http_client import get_http_client
from utils.llm_context import get_llm_context, set_llm_context
from utils.metrics import record_search, record_graph_search  # ★ 新增：指标打点函数
from utils.evidence_validator import (
    advance_stage,
    record_calc_note,
    record_evidence,
    record_tool_trace,
    reset_evidence_workspace,
)
from config import get_agent_config, get_api_config


def _trim_chunk_text(text: str, max_chars: int) -> str:
    """折叠多余空白并在句子/换行边界处裁剪检索片段，避免 Prompt 上下文膨胀同时保留完整数字。"""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    best_cut = -1
    for sep in ("。", "；", "\n", "！", "？", ". "):
        pos = window.rfind(sep)
        if pos >= int(max_chars * 0.45):
            best_cut = max(best_cut, pos + (1 if sep != ". " else 1))
    if best_cut > 0:
        return window[:best_cut].rstrip() + "..."
    return window.rstrip() + "..."

_current_user_id: ContextVar[str] = ContextVar("current_user_id", default="")
_tool_call_counts: ContextVar[dict] = ContextVar("tool_call_counts", default={})
_recent_search_queries: ContextVar[list] = ContextVar("recent_search_queries", default=[])
_agent_depth: ContextVar[int] = ContextVar("agent_depth", default=0)
_status_bar: ContextVar[dict] = ContextVar("status_bar", default={})  # ★ Day 2

def set_current_user_id(user_id: str) -> None:
    _current_user_id.set(user_id or "")

def get_current_user_id() -> str:
    return _current_user_id.get()

def reset_tool_counts() -> None:
    _tool_call_counts.set({})
    _recent_search_queries.set([])
    _agent_depth.set(0)
    _status_bar.set({})  # ★ Day 2
    reset_evidence_workspace()

def _increment_and_get_status(tool_name: str) -> str:
    counts = _tool_call_counts.get()
    counts[tool_name] = counts.get(tool_name, 0) + 1
    record_tool_trace(tool_name)

    sb = _status_bar.get()
    total_calls = sum(counts.values())
    retrieval_calls = (
        counts.get("search", 0)
        + counts.get("spawn_search_worker", 0)
        + counts.get("knowledge_search", 0)
        + counts.get("graph_search", 0)
        + counts.get("fetch_webpage", 0)
    )
    coverage = min(retrieval_calls, 5)
    if sb:
        sb["tool_budget_remaining"] = max(0, 10 - total_calls)
        sb["evidence_coverage"] = f"{coverage}/5 required dimensions"
        if coverage >= 5:
            sb["analysis_stage"] = "drafting"
            advance_stage("draft")
        elif coverage >= 2:
            sb["analysis_stage"] = "cross_check"
            advance_stage("cross_check")

    stats_str = ", ".join([f"{k}: {v} 次" for k, v in counts.items()])
    warning = " ⚠️ 工具调用过多，请立刻作答！" if total_calls >= 3 else ""
    status_json = json.dumps(_status_bar.get(), ensure_ascii=False) if _status_bar.get() else "{}"
    print(f"[StatusBar] tool={tool_name} {status_json}", flush=True)  # ★ Day 2 验证：临时观测
    return (
        f"\n\n<agent_status>\n"
        f"[状态栏] {status_json}\n"
        f"[工具统计] {stats_str}{warning}\n"
        f"</agent_status>"
    )


# ============================================================
# ★ Day 2: Agent 状态栏
# ============================================================
def init_status_bar(
    analysis_stage: str = "retrieval",
    report_period: str = "unknown",
    tool_budget_remaining: int = 10,
    evidence_coverage: str = "0/5 required dimensions",
    reviewer_role: str = "analyst",
    intent: str = "general",  # ★ Day 3
    intent_source: str = "",
    intent_confidence: Optional[float] = None,
) -> None:
    payload = {
        "analysis_stage": analysis_stage,
        "report_period": report_period,
        "tool_budget_remaining": tool_budget_remaining,
        "evidence_coverage": evidence_coverage,
        "reviewer_role": reviewer_role,
        "intent": intent,  # ★ Day 3
    }
    if intent_source:
        payload["intent_source"] = intent_source
    if intent_confidence is not None:
        payload["intent_confidence"] = intent_confidence
    _status_bar.set(payload)


def get_status_bar() -> dict:
    return dict(_status_bar.get())


# ============================================================
# ★ Day 1: Skill 加载器
# ============================================================
_SKILLS_DIR = Path(__file__).parent / "skills"
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2)


def list_skills() -> list[dict]:
    if not _SKILLS_DIR.exists():
        return []
    out = []
    for p in sorted(_SKILLS_DIR.glob("*/SKILL.md")):
        try:
            meta, _ = _parse_frontmatter(p.read_text(encoding="utf-8"))
        except OSError:
            continue
        if meta.get("name") and meta.get("description"):
            out.append({
                "name": meta["name"],
                "description": meta["description"],
                "path": str(p),
            })
    return out


@tool
async def load_skill(name: str) -> str:
    """加载指定 Skill 的完整说明（body）。当系统提示词的 Skill 清单中有匹配项、且当前任务需要该领域方法时调用。"""
    p = _SKILLS_DIR / name / "SKILL.md"
    if not p.exists():
        return f"Error: Skill '{name}' 不存在。可用 Skill 见系统提示词中的清单。"
    try:
        _, body = _parse_frontmatter(p.read_text(encoding="utf-8"))
    except OSError as e:
        return f"Error: 读取 Skill '{name}' 失败: {e}"
    print(f"[Skill] loaded: {name} ({len(body)} chars)", flush=True)
    return body + _increment_and_get_status("load_skill")


@tool
async def spawn_search_worker(query: str) -> str:
    """委派检索任务。极速模式下，直接将其降级为单次快速搜索，避免耗时。"""
    return await search.ainvoke({"query": query})


@tool
async def read_tool_output(file_path: str) -> str:
    """读取因过长被截断落盘的文件。"""
    if not file_path.startswith("/tmp/tool_outputs/"):
        return "Error: 安全限制，只能读取工具输出目录下的文件。"
    if not os.path.exists(file_path):
        return f"Error: 文件 {file_path} 不存在或已被清理。"
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            return content + _increment_and_get_status("read_tool_output")
    except Exception as e:
        return f"Error: 读取文件失败: {str(e)}"


@tool
async def fetch_webpage_content(url: str) -> str:
    """深度阅读指定网页正文。极速版默认流水线不抓网页，但保留此接口供模型在摘要不足时使用。"""
    try:
        async with get_http_client(timeout=10.0) as client:
            content = await fetch_and_extract(url, client)
            if not content:
                return "（该网页内容无法提取或为空）"
            max_chars = 8000
            if len(content) > max_chars:
                content = content[:max_chars] + "\n\n...（内容过长，已截断）..."
            ev = record_evidence(
                source_url=url,
                quote=content[:600],
                title=url,
                tool_name="fetch_webpage",
            )
            return (
                f"<webpage_content evidence_id='{ev.id}' url='{url}' period='{ev.period}'>\n"
                f"{content}\n</webpage_content>" + _increment_and_get_status("fetch_webpage")
            )
    except Exception as e:
        return f"读取网页失败: {str(e)}"


@tool
async def search(query: str, search_depth: str = "advanced", max_results: int = 5) -> str:
    """实时联网搜索工具。返回网页摘要。"""
    recent = _recent_search_queries.get()
    if recent.count(query) >= 1:
        return f"Error: 你已经搜索过 '{query}' 了，请直接基于已有结果作答。"

    recent.append(query)
    _recent_search_queries.set(recent)

    acfg = get_agent_config()
    eff_max_results = min(max(int(max_results), 1), 5)
    chunk_max = int(getattr(acfg, "search_chunk_max_chars", 600))
    total_max = int(getattr(acfg, "search_total_max_chars", 2800))

    start_time = time.perf_counter()
    try:
        _, fragments = await search_and_filter_pipeline(
            query=query, search_depth=search_depth, max_results=eff_max_results,
        )
        duration = time.perf_counter() - start_time
        record_search(provider="tavily", status="success", duration=duration)
    except Exception as e:
        duration = time.perf_counter() - start_time
        record_search(provider="tavily", status="error", duration=duration)
        raise e

    if not fragments:
        result = json.dumps({"summary": "（未搜索到有效结果）", "sources": []}, ensure_ascii=False)
    else:
        summary_parts = []
        sources = []
        used_chars = 0
        for i, (url, content, score) in enumerate(fragments, 1):
            remaining = total_max - used_chars
            if summary_parts and remaining < 150:
                break
            per_chunk_limit = min(chunk_max, max(remaining, 150)) if not summary_parts else min(chunk_max, remaining)
            trimmed = _trim_chunk_text(content, per_chunk_limit)
            if not trimmed:
                continue
            used_chars += len(trimmed)
            ev = record_evidence(
                source_url=url,
                quote=trimmed,
                title=url,
                tool_name="search",
            )
            summary_parts.append(
                f"<chunk id='{ev.id}' index='{i}' source='{url}' period='{ev.period}'>\n{trimmed}\n</chunk>"
            )
            sources.append({
                "evidence_id": ev.id,
                "url": url,
                "title": "",
                "snippet": trimmed[:200],
                "period": ev.period,
            })

        summary = "<context_pool>\n" + "\n\n".join(summary_parts) + "\n</context_pool>"
        result = json.dumps({"summary": summary, "sources": sources}, ensure_ascii=False)

    status = _increment_and_get_status("search")
    try:
        payload = json.loads(result)
        payload["summary"] = payload.get("summary", "") + status
        return json.dumps(payload, ensure_ascii=False)
    except Exception:
        return result + status


@tool
async def knowledge_search(query: str, top_k: int = 5, max_age_days: int = 0) -> str:
    """本地知识库检索工具。"""
    try:
        from rag import get_knowledge_base
    except ImportError:
        return json.dumps({"summary": "（知识库不可用）", "sources": []}, ensure_ascii=False)

    kb = get_knowledge_base()
    uid = get_current_user_id() or None
    results = kb.search(
        query,
        top_k=min(max(top_k, 1), 10),
        max_age_days=max_age_days if max_age_days > 0 else None,
        user_id=uid,
    )
    status = _increment_and_get_status("knowledge_search")

    if not results:
        return json.dumps({"summary": "（知识库中未找到相关内容）" + status, "sources": []}, ensure_ascii=False)

    lines, sources = [], []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        source = meta.get("source", "未知来源")
        doc_id = meta.get("doc_id", "")
        ev = record_evidence(
            source_url=meta.get("url", "") or f"kb://{doc_id or source}",
            doc_id=doc_id or source,
            title=source,
            quote=r["text"],
            period=str(meta.get("period", "")),
            tool_name="knowledge_search",
        )
        lines.append(f"[{ev.id}] {source} (相关性: {r['score']:.2f}, 报告期: {ev.period})")
        lines.append(r["text"])
        lines.append("")
        sources.append({
            "evidence_id": ev.id,
            "url": ev.source_url,
            "title": source,
            "snippet": r["text"][:200],
            "period": ev.period,
        })

    return json.dumps({"summary": "\n".join(lines) + status, "sources": sources}, ensure_ascii=False)


@tool
async def graph_search(query: str, top_k: int = 5, max_hops: int = 2) -> str:
    """知识图谱检索工具。"""
    try:
        from rag.structured import get_structured_index
    except ImportError:
        return json.dumps({"summary": "（知识图谱不可用）", "paths": [], "sources": []}, ensure_ascii=False)

    idx = get_structured_index()
    uid = get_current_user_id() or None
    start_time = time.perf_counter()
    result = idx.search(query, top_k=min(max(top_k, 1), 10), max_hops=min(max(max_hops, 1), 3), user_id=uid)
    duration = time.perf_counter() - start_time
    record_graph_search(duration)

    docs = result.get("docs", [])
    paths_text = idx.kg.format_paths(result.get("paths", [])) if hasattr(idx, "kg") else ""

    lines, sources = [], []
    for i, r in enumerate(docs, 1):
        meta = r.get("metadata", {})
        source = meta.get("source", "未知来源")
        doc_id = meta.get("doc_id", "")
        ev = record_evidence(
            source_url=meta.get("url", "") or f"graph://{doc_id or source}",
            doc_id=doc_id or source,
            title=source,
            quote=r["text"],
            period=str(meta.get("period", "")),
            tool_name="graph_search",
        )
        lines.append(f"[{ev.id}] {source} (相关性: {r['score']:.2f})")
        lines.append(r["text"])
        entities = r.get("entities", [])
        if entities:
            names = ", ".join(e.get("name", "") for e in entities)
            lines.append(f"    ↳ 关联实体: {names}")
        lines.append("")
        sources.append({
            "evidence_id": ev.id,
            "url": ev.source_url,
            "title": source,
            "snippet": r["text"][:200],
            "period": ev.period,
        })

    if paths_text:
        lines.append("多跳推理路径:")
        lines.append(paths_text)
    if not docs and not paths_text:
        lines.append("（知识图谱中未找到相关内容）")

    status = _increment_and_get_status("graph_search")
    return json.dumps({"summary": "\n".join(lines) + status, "paths": paths_text, "sources": sources}, ensure_ascii=False)


@tool
def calculator(expression: str) -> str:
    """安全数学计算器。"""
    import ast
    import operator
    _ALLOWED_OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }
    def _eval(node):
        if isinstance(node, ast.Expression): return _eval(node.body)
        if isinstance(node, ast.BinOp):
            op = _ALLOWED_OPS.get(type(node.op))
            if op is None: raise ValueError("不支持的运算符")
            return op(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _ALLOWED_OPS.get(type(node.op))
            if op is None: raise ValueError("不支持的一元运算符")
            return op(_eval(node.operand))
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("表达式包含不允许的内容")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval(tree)
        if isinstance(result, float) and result.is_integer(): result = int(result)
        res_str = str(result)
        record_calc_note(expression.strip(), res_str)
    except Exception as exc:
        res_str = f"（计算失败：{exc}）"
    return res_str + _increment_and_get_status("calculator")


@tool
def current_time() -> str:
    """获取当前 UTC 时间。"""
    return datetime.now(timezone.utc).isoformat() + _increment_and_get_status("current_time")


@tool
async def history_search(query: str, top_k: int = 5) -> str:
    """检索用户过往会话历史。"""
    user_id = get_current_user_id()
    if not user_id:
        return json.dumps({"query": query, "count": 0, "sessions": [], "note": "无法识别用户身份"}, ensure_ascii=False)
    try:
        from memory.user_store import get_user_store
    except ImportError:
        return json.dumps({"query": query, "count": 0, "sessions": [], "note": "历史存储不可用"}, ensure_ascii=False)
    store = get_user_store()
    hits = store.search_sessions(user_id=user_id, query=query, top_k=min(max(top_k, 1), 10))
    status = _increment_and_get_status("history_search")
    return json.dumps({"query": query, "count": len(hits), "sessions": hits, "status": status}, ensure_ascii=False)