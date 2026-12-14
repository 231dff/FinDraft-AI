"use client";

import { useRef, useEffect, useState, useMemo } from "react";
import MessageBubble from "./MessageBubble";
import ChatInput from "./ChatInput";
import EvidenceDrawer from "./EvidenceDrawer";
import { useChat } from "../providers/ChatProvider";
import type { ChatMessage, ReviewDecision } from "../lib/types";

const STARTER_CARDS = [
  {
    tag: "个股快照",
    title: "宁德时代 2025Q3 财务与风险快照",
    desc: "覆盖公司概况、近况要点、3-5 项关键指标与信源绑定的风险提示",
    query: "分析一下宁德时代2025Q3的营收、毛利率与主要风险",
  },
  {
    tag: "同口径对比",
    title: "宁德时代 vs 比亚迪盈利口径对齐",
    desc: "同一报告期并列对比，口径不同自动标注“不可直接比较”",
    query: "对比一下宁德时代和比亚迪2025Q3的毛利率与经营情况",
  },
  {
    tag: "风险扫描",
    title: "绑定信源的经营与信用异常扫描",
    desc: "按经营/财务/合规/市场分类列示，无信源支撑绝不列项",
    query: "扫描一下万科近期有哪些财务与债务风险点",
  },
  {
    tag: "合规初筛",
    title: "私募宣传“保本保收益”条款核查",
    desc: "仅输出疑似条款标注与原文引用，交由合规官复核，不做定性",
    query: "私募基金宣传材料中写“保本保收益”是否合规？",
  },
];

export default function ChatArea({
  sidebarOpen,
  onOpenSidebar,
}: {
  sidebarOpen: boolean;
  onOpenSidebar: () => void;
}) {
  const { messages, sendMessage, sse, sessionId, sessions, stopGeneration, theme, toggleTheme } = useChat();
  const bottomRef = useRef<HTMLDivElement>(null);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [inspectedMsgId, setInspectedMsgId] = useState<string | null>(null);
  const [focusedEvidenceId, setFocusedEvidenceId] = useState<string | null>(null);
  const [reviewMap, setReviewMap] = useState<Record<string, ReviewDecision>>({});

  const isCurrentSessionBusy =
    (sse.status === "connecting" || sse.status === "streaming") &&
    sse.streamSessionId === sessionId;

  useEffect(() => {
    const timer = setTimeout(() => {
      bottomRef.current?.scrollIntoView({ behavior: "auto", block: "end" });
    }, 100);
    return () => clearTimeout(timer);
  }, [messages, sse.tokens, sse.status, sessionId]);

  const streamingMsg: ChatMessage | null = useMemo(
    () =>
      isCurrentSessionBusy
        ? {
            id: "streaming",
            role: "assistant" as const,
            content: sse.tokens,
            sources: sse.sources.length > 0 ? sse.sources : undefined,
            meta: sse.meta ?? undefined,
            metaUpdate: sse.metaUpdate,
            evidenceItems: sse.evidenceItems,
            runId: sse.metaUpdate?.run_id,
            reasoningText: sse.reasoningText,
            reasoningDuration: sse.reasoningDuration,
            isThinking: sse.isThinking,
            progressMessage: sse.progressMessage,
            actions: sse.actions,
          }
        : null,
    [isCurrentSessionBusy, sse]
  );

  const displayMessages = useMemo(
    () => (streamingMsg ? [...messages, streamingMsg] : messages),
    [messages, streamingMsg]
  );

  const latestAssistantMsg = useMemo(() => {
    for (let i = displayMessages.length - 1; i >= 0; i--) {
      if (displayMessages[i].role === "assistant") return displayMessages[i];
    }
    return null;
  }, [displayMessages]);

  const inspectedMessage = useMemo(() => {
    if (!drawerOpen) return null;
    if (inspectedMsgId) {
      const found = displayMessages.find((m) => m.id === inspectedMsgId);
      if (found) return found;
    }
    return latestAssistantMsg;
  }, [drawerOpen, inspectedMsgId, displayMessages, latestAssistantMsg]);

  const activeSessionTitle =
    sessions.find((s) => s.session_id === sessionId)?.title || "新研究草稿";

  const latestEvidenceCount =
    (inspectedMessage?.evidenceItems ||
      inspectedMessage?.metaUpdate?.evidence_items ||
      latestAssistantMsg?.evidenceItems ||
      latestAssistantMsg?.metaUpdate?.evidence_items ||
      []).length;

  const handleInspectEvidence = (msg: ChatMessage, evidenceId?: string) => {
    setInspectedMsgId(msg.id);
    setFocusedEvidenceId(evidenceId ?? null);
    setDrawerOpen(true);
  };

  const handleReviewUpdated = (msgId: string, decision: ReviewDecision) => {
    setReviewMap((prev) => ({ ...prev, [msgId]: decision }));
  };

  const handleReviseRequest = (msg: ChatMessage, comment?: string) => {
    const baseQuery = msg.query || "上一份研究草稿";
    const note = (comment || "").trim();
    const prompt = note
      ? `针对上一轮问询「${baseQuery}」，人工复核批注为：「${note}」。请严格依据可溯源证据池补全并重新生成研究草稿。`
      : `针对上一轮问询「${baseQuery}」，人工复核要求修订，请强化证据绑定与口径对齐后重新生成研究草稿。`;
    sendMessage(prompt, { deepThink: false, webSearch: true });
  };

  return (
    <div className="flex-1 flex h-screen overflow-hidden bg-[#F8FAFC] dark:bg-[#0B0F17] transition-colors">
      {/* 中央工作区 */}
      <div className="flex-1 flex flex-col min-w-0 h-screen">
        {/* 48px 吸顶顶栏 */}
        <header className="h-12 px-4 border-b border-slate-200/80 dark:border-white/[0.08] bg-white/80 dark:bg-[#0B0F17]/80 backdrop-blur-md flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={onOpenSidebar}
                className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-white/[0.06] transition"
                title="展开侧边栏"
              >
                <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                  <line x1="9" y1="3" x2="9" y2="21" />
                </svg>
              </button>
            )}
            <span className="text-[13.5px] font-medium text-slate-800 dark:text-slate-100 truncate">
              {activeSessionTitle}
            </span>
            <span className="hidden sm:inline-flex items-center px-2 py-0.5 rounded-full text-[10.5px] font-medium bg-blue-500/10 text-blue-600 dark:text-blue-400 border border-blue-500/20 shrink-0">
              研究草稿 · 需复核
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                if (!drawerOpen && latestAssistantMsg) {
                  setInspectedMsgId(latestAssistantMsg.id);
                }
                setDrawerOpen(!drawerOpen);
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium border transition ${
                drawerOpen
                  ? "bg-blue-600 text-white border-blue-600"
                  : "bg-white dark:bg-[#131926] text-slate-600 dark:text-slate-300 border-slate-200 dark:border-white/[0.1] hover:border-blue-500/40"
              }`}
              title="切换右侧证据与审计核查面板"
            >
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
                <line x1="16" y1="13" x2="8" y2="13" />
                <line x1="16" y1="17" x2="8" y2="17" />
              </svg>
              证据核查
              {latestEvidenceCount > 0 && (
                <span className="px-1 py-0.2 rounded bg-black/10 dark:bg-white/10 font-mono text-[10.5px] tabular-nums">
                  {latestEvidenceCount}
                </span>
              )}
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-white/[0.06] transition"
              title={theme === "light" ? "切换到深色模式" : "切换到浅色模式"}
            >
              {theme === "light" ? (
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                </svg>
              ) : (
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="12" cy="12" r="5" />
                  <line x1="12" y1="1" x2="12" y2="3" />
                  <line x1="12" y1="21" x2="12" y2="23" />
                  <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
                  <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
                  <line x1="1" y1="12" x2="3" y2="12" />
                  <line x1="21" y1="12" x2="23" y2="12" />
                  <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
                  <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
                </svg>
              )}
            </button>
          </div>
        </header>

        {/* 消息流 / 空状态欢迎页 */}
        <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-6 flex flex-col">
          <div className="max-w-[880px] mx-auto w-full flex-1 flex flex-col">
            {displayMessages.length === 0 && !isCurrentSessionBusy ? (
              <div className="flex flex-col items-center justify-center flex-1 py-8">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-600 dark:text-blue-400 text-xs font-medium mb-4">
                  <span className="w-1.5 h-1.5 rounded-full bg-blue-500" />
                  投研与合规初筛专用研究工作台
                </div>

                <h2 className="text-2xl sm:text-[28px] font-semibold tracking-tight text-slate-900 dark:text-slate-100 text-center">
                  可溯源、守红线的研究草稿生成
                </h2>
                <p className="mt-2 text-sm text-slate-500 dark:text-slate-400 text-center max-w-xl leading-relaxed">
                  每项财务数据自动绑定 <code className="px-1 py-0.5 rounded bg-slate-200/70 dark:bg-white/[0.08] text-xs">[En]</code> 信源与报告期；不输出买卖建议或合规定性，由独立校验层护航。
                </p>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-[740px] mt-7">
                  {STARTER_CARDS.map((card) => (
                    <button
                      key={card.tag}
                      type="button"
                      onClick={() => sendMessage(card.query, { deepThink: false, webSearch: true })}
                      className="text-left p-4 rounded-2xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#131926] hover:border-blue-500/50 dark:hover:border-blue-400/40 hover:shadow-sm transition group"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold px-2 py-0.5 rounded-md bg-blue-500/10 text-blue-600 dark:text-blue-400">
                          {card.tag}
                        </span>
                        <span className="text-xs text-slate-300 dark:text-slate-600 group-hover:text-blue-500 transition">
                          →
                        </span>
                      </div>
                      <div className="mt-2.5 text-[14px] font-semibold text-slate-800 dark:text-slate-100">
                        {card.title}
                      </div>
                      <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                        {card.desc}
                      </p>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <>
                {displayMessages.map((msg) => (
                  <MessageBubble
                    key={msg.id}
                    msg={msg}
                    isStreaming={msg.id === "streaming" && isCurrentSessionBusy}
                    sessionId={sessionId}
                    externalReview={reviewMap[msg.id] ?? null}
                    onInspectEvidence={handleInspectEvidence}
                    onReviewUpdated={handleReviewUpdated}
                    onReviseRequest={handleReviseRequest}
                  />
                ))}
                <div ref={bottomRef} className="h-4" />
              </>
            )}
          </div>
        </div>

        {/* 底部输入框 */}
        <div className="shrink-0 bg-gradient-to-t from-[#F8FAFC] via-[#F8FAFC] dark:from-[#0B0F17] dark:via-[#0B0F17] to-transparent pt-2 pb-4 px-4 sm:px-6">
          <div className="max-w-[880px] mx-auto w-full">
            <ChatInput
              onSubmit={sendMessage}
              onStop={stopGeneration}
              disabled={isCurrentSessionBusy}
            />
            <div className="text-center mt-2 text-[11.5px] text-slate-400 dark:text-slate-500">
              本内容为研究草稿，需分析师/合规官复核，不构成投资建议或合规定性。
            </div>
          </div>
        </div>
      </div>

      {/* 右侧证据链与审计核查抽屉 */}
      <EvidenceDrawer
        key={inspectedMessage?.id ?? "empty"}
        open={drawerOpen}
        message={inspectedMessage}
        focusedEvidenceId={focusedEvidenceId}
        onClose={() => setDrawerOpen(false)}
        onReviewUpdated={handleReviewUpdated}
        onReviseRequest={handleReviseRequest}
      />
    </div>
  );
}
