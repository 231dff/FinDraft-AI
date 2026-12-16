"""
智能搜索助手 — 记忆编排层（MemoryManager）

把两块地基串成一条 user_id 贯穿的完整链路：

    语义记忆（FactStore）   —— 长期事实（受人工准入/删除闸门约束 M），按 user_id 隔离
    情景记忆（EpisodicStore）—— 跨会话相关历史对话，按 user_id 隔离

核心不变式支持：
- INV-1 / INV-3：require_human_approval=True 时，remember/aremember 抽出的事实
  只写入候选池 C（propose_candidates），绝不未经确认写入正式记忆 M。
- INV-4：recall_session_snapshot 对同一 (user_id, session_id) 在整个会话内返回
  字节恒定的快照，保障推理引擎 Prefix Cache 稳定命中；本轮写入仅对下一个新会话生效。
- INV-7：所有渲染输出统一包裹 <untrusted_memory_data> 隔离边界与不可覆盖声明。
"""
from __future__ import annotations

from collections import OrderedDict
import threading
import warnings
from dataclasses import dataclass, field
from typing import Optional

from config import get_agent_config
from memory.episodic_store import EpisodicStore, get_episodic_store
from memory.fact_extractor import extract_facts
from memory.fact_store import FactStore, get_fact_store
from memory.sanitize import wrap_untrusted_memory

LOW_RISK_PREFERENCE_KEYS = frozenset({"偏好", "输出格式偏好", "语言偏好"})


@dataclass
class MemoryContext:
    """一次召回的完整记忆上下文。"""
    user_id: str = ""
    facts_text: str = ""
    episodes_text: str = ""
    facts: list[dict] = field(default_factory=list)
    episodes: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.facts_text and not self.episodes_text

    def render(self) -> str:
        blocks: list[str] = []
        if self.facts_text:
            blocks.append(f"## 关于该用户的长期记忆\n{self.facts_text}")
        if self.episodes_text:
            blocks.append(f"## 相关历史对话片段\n{self.episodes_text}")
        if not blocks:
            return ""
        return wrap_untrusted_memory("\n\n".join(blocks))


class MemoryManager:
    """
    记忆编排层：user_id 贯穿语义 + 情景记忆的召回、快照冻结与候选写回。
    """

    def __init__(
        self,
        fact_store: Optional[FactStore] = None,
        episodic_store: Optional[EpisodicStore] = None,
        require_human_approval: bool = False,
        auto_approve_low_risk: bool = False,
        max_snapshot_sessions: int = 512,
    ):
        self.facts = fact_store or get_fact_store()
        self.episodes = episodic_store or get_episodic_store()
        self.require_human_approval = bool(require_human_approval)
        self.auto_approve_low_risk = bool(auto_approve_low_risk)
        self._max_snapshot_sessions = max(16, int(max_snapshot_sessions))
        self._session_snapshots: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._lock = threading.Lock()

    def _split_tiered_facts(self, facts: list[dict]) -> tuple[list[dict], list[dict]]:
        """按风险分层拆分事实：(直接写入低风险偏好, 需人工审批的高风险事实)。"""
        if not self.require_human_approval:
            return facts, []
        if not self.auto_approve_low_risk:
            return [], facts
        direct: list[dict] = []
        gated: list[dict] = []
        for f in facts:
            if (f.get("key") or "").strip() in LOW_RISK_PREFERENCE_KEYS:
                direct.append(f)
            else:
                gated.append(f)
        return direct, gated

    # ── 召回 ──
    def recall(
        self,
        user_id: Optional[str],
        query: str,
        max_facts: int = 20,
        max_episodes: int = 5,
    ) -> MemoryContext:
        if not user_id:
            return MemoryContext()

        facts_text = self.facts.render(user_id, max_facts=max_facts)
        episodes_text = self.episodes.render(user_id, query, top_k=max_episodes)

        return MemoryContext(
            user_id=user_id,
            facts_text=facts_text,
            episodes_text=episodes_text,
            facts=self.facts.get_facts(user_id),
            episodes=self.episodes.recall(user_id, query, top_k=max_episodes),
        )

    def recall_session_snapshot(
        self,
        user_id: Optional[str],
        session_id: Optional[str],
        max_facts: int = 20,
        max_bytes: Optional[int] = None,
    ) -> str:
        """
        INV-4: 会话内长期记忆快照字节恒定，保住 LLM Prefix Cache。
        同一 (user_id, session_id) 首次渲染后冻结，后续轮次即使 M 变更也不改变本会话前缀；
        新状态只在下一个新会话生效。
        """
        if not user_id:
            return ""
        if session_id:
            cache_key = (user_id, session_id)
            with self._lock:
                if cache_key in self._session_snapshots:
                    self._session_snapshots.move_to_end(cache_key)
                    return self._session_snapshots[cache_key]

        byte_limit = max_bytes if max_bytes is not None else get_agent_config().memory_index_max_bytes
        facts_text = self.facts.render(user_id, max_facts=max_facts, max_bytes=byte_limit)
        rendered = (
            wrap_untrusted_memory(f"## 关于该用户的长期记忆\n{facts_text}")
            if facts_text
            else ""
        )

        if session_id:
            cache_key = (user_id, session_id)
            with self._lock:
                self._session_snapshots[cache_key] = rendered
                self._session_snapshots.move_to_end(cache_key)
                while len(self._session_snapshots) > self._max_snapshot_sessions:
                    self._session_snapshots.popitem(last=False)
        return rendered

    def clear_session_snapshot(self, session_id: str) -> None:
        if not session_id:
            return
        with self._lock:
            keys = [k for k in self._session_snapshots if k[1] == session_id]
            for k in keys:
                del self._session_snapshots[k]

    def render_episodes_block(
        self,
        user_id: Optional[str],
        query: str,
        top_k: int = 5,
    ) -> str:
        """渲染当轮动态检索的情景片段（放消息尾部，不污染稳定前缀）。"""
        if not user_id:
            return ""
        ep_text = self.episodes.render(user_id, query, top_k=top_k)
        if not ep_text:
            return ""
        return wrap_untrusted_memory(f"## 相关历史对话片段\n{ep_text}")

    # ── 同步写回（仅规则抽取） ──
    def remember(
        self,
        user_id: Optional[str],
        session_id: str,
        role: str,
        content: str,
        extract_llm: bool = False,
    ) -> dict:
        """
        写回记忆：情景记忆直接落盘；用户发言抽取长期事实。
        当 require_human_approval=True 时，抽取结果仅落入候选池 C（propose_candidates），
        严禁绕过人工批准进入正式记忆 M。
        """
        if not user_id:
            return {"episodes": 0, "facts_added": 0}

        with self._lock:
            self.episodes.append(user_id, session_id, role, content)

            facts_added = 0
            candidates_proposed = 0
            if role == "user":
                facts = extract_facts_sync(content, use_llm=extract_llm)
                if facts:
                    direct_facts, gated_facts = self._split_tiered_facts(facts)
                    if direct_facts:
                        self.facts.upsert(user_id, direct_facts)
                        facts_added = len(direct_facts)
                    if gated_facts:
                        proposed = self.facts.propose_candidates(
                            user_id, gated_facts, source_session_id=session_id
                        )
                        candidates_proposed = len(proposed)

            res = {
                "episodes": self.episodes.count(user_id),
                "facts_added": facts_added,
            }
            if self.require_human_approval:
                res["candidates_proposed"] = candidates_proposed
            return res

    # ── 异步写回（支持 LLM 抽取） ──
    async def aremember(
        self,
        user_id: Optional[str],
        session_id: str,
        role: str,
        content: str,
        extract_llm: bool = False,
    ) -> dict:
        """
        remember 的异步版本：支持 LLM 兜底抽取。
        await 全部放在锁外，锁区内零 await。
        """
        if not user_id:
            return {"episodes": 0, "facts_added": 0}

        facts: list[dict] = []
        if role == "user":
            try:
                facts = await extract_facts(content, use_llm=extract_llm)
            except Exception as exc:
                warnings.warn(f"[MemoryManager] aremember 事实抽取失败: {exc}")
                facts = []

        facts_added = 0
        candidates_proposed = 0
        with self._lock:
            self.episodes.append(user_id, session_id, role, content)
            if facts:
                direct_facts, gated_facts = self._split_tiered_facts(facts)
                if direct_facts:
                    self.facts.upsert(user_id, direct_facts)
                    facts_added = len(direct_facts)
                if gated_facts:
                    proposed = self.facts.propose_candidates(
                        user_id, gated_facts, source_session_id=session_id
                    )
                    candidates_proposed = len(proposed)

        res = {
            "episodes": self.episodes.count(user_id),
            "facts_added": facts_added,
        }
        if self.require_human_approval:
            res["candidates_proposed"] = candidates_proposed
        return res


# ============================================================
# 同步事实抽取封装（供非异步上下文使用）
# ============================================================
def extract_facts_sync(text: str, use_llm: bool = False) -> list[dict]:
    from memory.fact_extractor import extract_facts_rules

    if use_llm:
        warnings.warn(
            "[MemoryManager] extract_facts_sync 不支持 use_llm=True，已降级为规则抽取。"
            "如需 LLM 抽取，请改用 aremember（异步）。",
            RuntimeWarning,
            stacklevel=2,
        )

    return extract_facts_rules(text)


# 全局单例
_memory_manager: Optional[MemoryManager] = None


def get_memory_manager() -> MemoryManager:
    global _memory_manager
    if _memory_manager is None:
        cfg = get_agent_config()
        _memory_manager = MemoryManager(
            require_human_approval=cfg.memory_require_human_approval,
            auto_approve_low_risk=cfg.memory_auto_approve_low_risk,
        )
    return _memory_manager
