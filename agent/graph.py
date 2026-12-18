"""
智能搜索助手 — Agent 主类（薄封装）

SearchAgent 对外保持原有接口不变，内部委托 ReactAgent（基于 LangGraph
create_react_agent 的自主决策循环）。会话历史由本类维护与裁剪。

保留方法：
- run(user_query, session_id) → GeneratedAnswer
- run_stream(user_query, session_id) → AsyncGenerator（Streamlit 用）
- get_history(session_id) / clear_session(session_id)
"""
from __future__ import annotations

from typing import Optional

from agent.models import GeneratedAnswer
from agent.react import ReactAgent
from config import get_agent_config
from memory.session_store import get_session_store      # ← 新增
from memory.user_store import get_user_store
from memory.memory_manager import get_memory_manager
from utils.guardrails import check_input_guardrails, check_tool_abuse_input
from utils.semantic_guard import acheck_semantic_input_guard, check_preflight_gate
from utils.helpers import URLDeduplicator, generate_session_id


class SearchAgent:
    """
    智能搜索 Agent（ReAct 范式）

    用法:
        agent = SearchAgent()
        answer = await agent.run("今天有什么重大新闻？")
        print(answer.answer)
    """

    def __init__(self, verbose: bool = False):
        if verbose:
            get_agent_config().verbose = True

        self.deduplicator = URLDeduplicator(
            window_size=get_agent_config().dedup_window
        )
        self._sessions = get_session_store()            # ← 改这里
        self._user_store = get_user_store()
        self._memory = get_memory_manager()
        self._react = ReactAgent(verbose=verbose)

    async def run(
        self,
        user_query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        model_override: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        router_model: Optional[str] = None,
        router_api_base: Optional[str] = None,
        router_api_key: Optional[str] = None,
    ) -> GeneratedAnswer:
        """执行完整的 ReAct 问答流水线"""
        agent_cfg = get_agent_config()

        # 输入护栏：提示注入检测 + 金融/合规工具滥用检测 + 语义/多轮护栏
        guard = check_input_guardrails(user_query)
        if not guard.blocked:
            guard = check_tool_abuse_input(user_query)
        if not guard.blocked:
            pre_history = self._sessions[session_id] if (session_id and session_id in self._sessions) else []
            guard = await acheck_semantic_input_guard(user_query, history=pre_history)
        if guard.blocked:
            return GeneratedAnswer(
                query=user_query,
                answer=f"抱歉，{guard.reason or '该请求可能包含不安全的指令'}，已拒绝处理。",
                sources=[],
                confidence=0.0,
                confidence_level="low",
                red_line_triggered=True,
                is_fallback=True,
                tokens_used=0,
                latency_ms=0.0,
            )

        preflight = check_preflight_gate(user_query)
        if preflight.action == "short_circuit":
            return GeneratedAnswer(
                query=user_query,
                answer=preflight.response_text,
                sources=[],
                confidence=preflight.confidence,
                confidence_level="high",
                red_line_triggered=False,
                is_fallback=False,
                warnings=[preflight.reason] if preflight.reason else [],
                tokens_used=0,
                latency_ms=0.0,
            )

        # 会话管理
        if session_id is None:
            session_id = generate_session_id()
        if session_id not in self._sessions:
            # 先尝试从持久化存储恢复该用户的会话
            restored = (
                self._user_store.get_history(user_id, session_id)
                if user_id
                else []
            )
            self._sessions[session_id] = restored
        history = self._sessions[session_id]

        # 记忆召回：长期事实采用会话内字节恒定快照（INV-4），情景片段放消息尾部
        memory_context = self._memory.recall_session_snapshot(user_id, session_id) if user_id else ""
        dynamic_episodes = self._memory.render_episodes_block(user_id, user_query) if user_id else ""

        if agent_cfg.verbose:
            print(f"\n{'='*60}")
            print(f"[Agent] user={user_id}, session={session_id}, query={user_query[:80]}...")
            print(f"[Agent] 历史轮次: {len(history)//2}")
            if memory_context or dynamic_episodes:
                print(f"[Agent] 记忆注入: snapshot={len(memory_context)}B / episodes={len(dynamic_episodes)}B")

        # 委托 ReactAgent 执行单轮（★ 传入 user_id 与尾部动态情景）
        final_answer = await self._react.run(
            user_query,
            history,
            memory_context=memory_context,
            user_id=user_id,
            model_override=model_override,
            api_base=api_base,
            api_key=api_key,
            router_model=router_model,
            router_api_base=router_api_base,
            router_api_key=router_api_key,
            dynamic_episodes=dynamic_episodes,
        )

        # 更新对话历史
        history.append({"role": "user", "content": user_query})
        history.append({"role": "assistant", "content": final_answer.answer})

        # 裁剪历史
        max_turns = agent_cfg.max_history_turns
        if len(history) > max_turns * 2:
            self._sessions[session_id] = history[-(max_turns * 2):]
        else:
            self._sessions[session_id] = history

        # 持久化到用户存储（跨进程/重启恢复）+ 记忆写回（情景 + 语义事实）
        if user_id:
            self._user_store.set_history(user_id, session_id, self._sessions[session_id])
            self._memory.remember(user_id, session_id, "user", user_query)
            self._memory.remember(user_id, session_id, "assistant", final_answer.answer)

        if agent_cfg.verbose:
            status = "⚠️ 降级" if final_answer.is_fallback else "✅ 正常"
            print(f"[Agent] 完成 {status} | 置信度:{final_answer.confidence:.0%} "
                  f"| 耗时:{final_answer.latency_ms:.0f}ms "
                  f"| Token:{final_answer.tokens_used}")
            print(f"{'='*60}\n")

        return final_answer

    async def run_stream(self, user_query: str, session_id: str = "default", user_id: Optional[str] = None):
        """流式运行（用于 Streamlit 前端），yield 分步输出状态"""
        yield {"type": "status", "message": "🔄 正在处理..."}
        result = await self.run(user_query, session_id, user_id=user_id)
        yield {"type": "status", "message": "✅ 完成"}
        yield {"type": "answer", "data": result}

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """获取会话历史"""
        return self._sessions.get(session_id, [])

    def clear_session(self, session_id: str) -> None:
        """清除会话及关联的记忆前缀快照"""
        self._sessions.pop(session_id, None)
        self._memory.clear_session_snapshot(session_id)
        self.deduplicator.clear()