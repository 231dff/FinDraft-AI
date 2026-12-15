"""
轻量研究轨迹工件 (Day 9 / Day 26 HITL)

参考 virattt/dexter 的 .dexter/scratchpad JSONL 模式与华为金融 Agent 轨迹规范：
每次运行持久化一份结构化 JSON 工件，记录阶段序列、工具调用、证据 ID 列表、
独立校验告警、红线触发状态、置信度档位以及人工复核决定。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from config import PROJECT_ROOT

TRACES_DIR = PROJECT_ROOT / "data" / "traces"


@dataclass
class RunTrace:
    run_id: str
    session_id: str
    user_id: str
    query: str
    intent: str = "general"
    skill_version: str = "v1"
    prompt_version: str = "v1"
    model: str = ""
    stage_sequence: list[str] = field(default_factory=lambda: ["retrieval"])
    tools_called: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    evidence_items: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    red_line_triggered: bool = False
    red_line_reasons: list[str] = field(default_factory=list)
    traceability_rate: float = 1.0
    confidence_level: str = "medium"
    deferred: bool = False
    latency_ms: float = 0.0
    tokens_used: int = 0
    created_at: float = field(default_factory=time.time)
    review_decision: Optional[dict] = None
    intent_source: str = ""
    intent_confidence: Optional[float] = None
    confidence_score: Optional[float] = None
    calibrated_confidence: Optional[float] = None
    claim_verifications: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class TraceStore:
    """线程安全的运行轨迹工件存储（JSON 文件持久化 + 内存索引）。"""

    def __init__(self, traces_dir: Optional[Path] = None):
        self._dir = traces_dir or TRACES_DIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, RunTrace] = {}

    def _path_for(self, run_id: str) -> Path:
        safe_id = "".join(c for c in run_id if c.isalnum() or c in ("-", "_")) or "unknown"
        return self._dir / f"{safe_id}.json"

    def save(self, trace: RunTrace) -> Path:
        path = self._path_for(trace.run_id)
        with self._lock:
            self._cache[trace.run_id] = trace
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(trace.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(path)
        return path

    def get(self, run_id: str) -> Optional[RunTrace]:
        with self._lock:
            if run_id in self._cache:
                return self._cache[run_id]
        path = self._path_for(run_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            rt = RunTrace(**data)
            with self._lock:
                self._cache[run_id] = rt
            return rt
        except Exception:
            return None

    def update_review(
        self,
        run_id: str,
        decision: str,
        reviewer: str = "analyst",
        comment: str = "",
    ) -> Optional[RunTrace]:
        """Day 26: 记录人工复核决定（approved | needs_revision）。"""
        trace = self.get(run_id)
        if trace is None:
            return None
        trace.review_decision = {
            "decision": decision,
            "reviewer": reviewer,
            "comment": comment,
            "reviewed_at": time.time(),
        }
        self.save(trace)
        return trace

    def list_recent(self, limit: int = 50) -> list[dict]:
        files = sorted(self._dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out: list[dict] = []
        for f in files[:limit]:
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out


_trace_store: Optional[TraceStore] = None


def get_trace_store() -> TraceStore:
    global _trace_store
    if _trace_store is None:
        _trace_store = TraceStore()
    return _trace_store


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:16]}"
