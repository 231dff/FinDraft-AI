"use client";

import React, { useState, useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMessage, ReviewDecision } from "../lib/types";
import ReactECharts from "echarts-for-react";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism";
import { submitFeedback, submitReview } from "../lib/api";
import MetaBar from "./MetaBar";

function CodeBlock({ language, code, ...props }: { language: string; code: string; [key: string]: unknown }) {
  const [isCopied, setIsCopied] = useState(false);
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setIsCopied(true);
      setTimeout(() => setIsCopied(false), 2000);
    } catch {
      // ignore
    }
  };
  const handleDownload = () => {
    const blob = new Blob([code], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "snippet.txt";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };
  return (
    <div className="my-4 rounded-xl overflow-hidden border border-slate-200 dark:border-white/[0.1] shadow-xs bg-[#1e2430]">
      <div className="flex justify-between items-center px-4 py-1.5 bg-[#161b24] text-xs text-slate-400 border-b border-white/[0.06]">
        <span className="font-mono uppercase">{language || "text"}</span>
        <div className="flex items-center gap-3">
          <button type="button" onClick={handleCopy} className="hover:text-white transition-colors">
            {isCopied ? <span className="text-emerald-400">已复制</span> : <span>复制</span>}
          </button>
          <button type="button" onClick={handleDownload} className="hover:text-white transition-colors">下载</button>
        </div>
      </div>
      <SyntaxHighlighter
        style={oneDark as unknown as Record<string, React.CSSProperties>}
        language={language}
        PreTag="div"
        customStyle={{ margin: 0, padding: "1rem", background: "#1e2430", fontSize: "13.5px" }}
        {...props}
      >
        {code}
      </SyntaxHighlighter>
    </div>
  );
}

function getDomain(url: string): string {
  try {
    if (url.startsWith("kb://")) return "本地知识库";
    if (url.startsWith("graph://")) return "知识图谱";
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "参考来源";
  }
}

export default function MessageBubble({
  msg,
  isStreaming,
  sessionId,
  externalReview,
  onInspectEvidence,
  onReviewUpdated,
  onReviseRequest,
}: {
  msg: ChatMessage;
  isStreaming: boolean;
  sessionId?: string;
  externalReview?: ReviewDecision | null;
  onInspectEvidence?: (msg: ChatMessage, evidenceId?: string) => void;
  onReviewUpdated?: (msgId: string, decision: ReviewDecision) => void;
  onReviseRequest?: (msg: ChatMessage, comment?: string) => void;
}) {
  const isUser = msg.role === "user";
  const [isExpanded, setIsExpanded] = useState<boolean>(msg.isThinking || false);
  const reasoningRef = useRef<HTMLDivElement>(null);
  const hasAutoFolded = useRef(false);

  const [fallbackId] = useState(() => {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return crypto.randomUUID();
    }
    return `m_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
  });

  const messageId: string = msg.message_id || msg.id || fallbackId;
  const [feedback, setFeedback] = useState<"up" | "down" | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [copiedDraft, setCopiedDraft] = useState(false);
  const [reviewDecision, setReviewDecision] = useState<ReviewDecision | null>(
    externalReview ?? msg.reviewDecision ?? null
  );
  const [reviewSubmitting, setReviewSubmitting] = useState(false);
  const [reviewFeedback, setReviewFeedback] = useState<{ type: "success" | "error"; text: string } | null>(null);

  useEffect(() => {
    if (msg.feedback) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setFeedback(msg.feedback);
    }
  }, [msg.feedback]);

  useEffect(() => {
    if (externalReview) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setReviewDecision(externalReview);
    }
  }, [externalReview]);

  useEffect(() => {
    if (msg.isThinking) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setIsExpanded(true);
      hasAutoFolded.current = false;
    } else if (!msg.isThinking && !hasAutoFolded.current) {
      setIsExpanded(false);
      hasAutoFolded.current = true;
    }
  }, [msg.isThinking]);

  useEffect(() => {
    if (msg.isThinking && isExpanded && reasoningRef.current) {
      reasoningRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [msg.reasoningText, msg.actions, msg.isThinking, isExpanded]);

  const handleFeedback = async (kind: "up" | "down") => {
    if (submitting || !sessionId) return;
    const previous = feedback;
    setFeedback(kind);
    setSubmitting(true);
    try {
      const res = await submitFeedback({
        session_id: sessionId,
        message_id: messageId,
        feedback: kind,
        query: msg.query || "",
        answer_preview: (msg.content || "").slice(0, 200),
        trace_id: msg.meta?.trace_id || "",
        user_id: (() => {
          try {
            return window.localStorage.getItem("search_agent_user_id") || "";
          } catch {
            return "";
          }
        })(),
      });
      if (!res?.ok) throw new Error("提交失败");
    } catch (e) {
      console.error("[feedback] 提交失败", e);
      setFeedback(previous);
    } finally {
      setSubmitting(false);
    }
  };

  const handleReview = async (decision: "approved" | "needs_revision") => {
    const runId = msg.runId || msg.meta?.run_id || msg.metaUpdate?.run_id;
    if (!runId || reviewSubmitting) return;
    setReviewSubmitting(true);
    setReviewFeedback(null);
    try {
      const res = await submitReview({
        run_id: runId,
        decision,
        reviewer: msg.metaUpdate?.intent === "compliance" ? "compliance_officer" : "analyst",
      });
      if (res?.ok && res.review_decision) {
        setReviewDecision(res.review_decision);
        onReviewUpdated?.(msg.id, res.review_decision);
        setReviewFeedback({
          type: "success",
          text: decision === "approved" ? "已批准 · 已写入 SHA-256 审计链" : "已标为需修改 · 已写入审计链",
        });
        window.dispatchEvent(new Event("audit-chain-updated"));
      } else {
        setReviewFeedback({ type: "error", text: "签批未生效，请重试" });
      }
    } catch (e) {
      console.error("[review] 提交失败", e);
      setReviewFeedback({
        type: "error",
        text: "签批失败：轨迹已过期或后端重启，请重新提问后再试",
      });
    } finally {
      setReviewSubmitting(false);
    }
  };

  const handleCopyDraft = async () => {
    try {
      await navigator.clipboard.writeText(msg.content || "");
      setCopiedDraft(true);
      setTimeout(() => setCopiedDraft(false), 1800);
    } catch {
      // ignore
    }
  };

  const parseContent = (text: string) => {
    let cleanText = text;
    const charts: Record<string, unknown>[] = [];
    const artifactRegex = /<artifact>([\s\S]*?)<\/artifact>/g;
    const matches = [...text.matchAll(artifactRegex)];

    matches.forEach((match) => {
      try {
        const chartConfig = JSON.parse(match[1].trim());
        charts.push(chartConfig);
        cleanText = cleanText.replace(match[0], "");
      } catch {
        cleanText = cleanText.replace(match[0], "\n*(图表配置解析失败)*\n");
      }
    });

    const unclosedIndex = cleanText.indexOf("<artifact>");
    if (unclosedIndex !== -1) {
      cleanText = cleanText.slice(0, unclosedIndex) + "\n\n> 正在生成可视化图表...";
    }

    cleanText = cleanText.replace(/\[低置信度\]/g, " **[低置信度]** ");
    return { cleanText, charts };
  };

  const { cleanText, charts } = parseContent(msg.content);
  const showThinking = !isUser && (msg.isThinking || msg.reasoningText || msg.actions?.length || msg.progressMessage);
  const evidenceItems = msg.evidenceItems || msg.metaUpdate?.evidence_items || [];
  const runId = msg.runId || msg.meta?.run_id || msg.metaUpdate?.run_id;
  const intent = msg.metaUpdate?.intent || "general";
  const redLineTriggered = Boolean(msg.meta?.red_line_triggered || msg.metaUpdate?.red_line_triggered);
  const deferred = Boolean(msg.meta?.deferred || msg.metaUpdate?.deferred);
  const showResearchControls = Boolean(
    runId && (intent !== "general" || evidenceItems.length > 0 || redLineTriggered || deferred)
  );

  // 克制的左竖条强调，不再整块染成棕色
  const leftStripeClass = redLineTriggered
    ? "border-l-[3px] border-l-red-500"
    : deferred
    ? "border-l-[3px] border-l-amber-500"
    : "";

  if (isUser) {
    return (
      <div className="flex w-full justify-end mb-5">
        <div className="max-w-[82%] bg-slate-900 text-white dark:bg-blue-600/20 dark:text-blue-50 dark:border dark:border-blue-500/25 px-4 py-2.5 rounded-2xl rounded-tr-sm text-[14.5px] leading-relaxed shadow-xs">
          {msg.content}
        </div>
      </div>
    );
  }

  return (
    <div className="flex w-full justify-start mb-6">
      <div
        className={`w-full rounded-2xl bg-white dark:bg-[#131926] border border-slate-200/90 dark:border-white/[0.08] px-5 sm:px-6 py-4 sm:py-5 shadow-xs transition-colors ${leftStripeClass}`}
      >
        {/* 边界或拒答极简提示条 */}
        {(redLineTriggered || deferred) && (
          <div
            className={`mb-3 px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-2 ${
              redLineTriggered
                ? "bg-red-500/10 text-red-700 dark:text-red-300"
                : "bg-amber-500/10 text-amber-700 dark:text-amber-300"
            }`}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${redLineTriggered ? "bg-red-500" : "bg-amber-500"}`} />
            {redLineTriggered ? "已触发投研/合规边界保护：越权定性表述已拦截" : "上下文证据不足：已触发风险校准延迟拒答"}
          </div>
        )}

        {/* 1. 思考与研究执行轨迹 */}
        {showThinking && (
          <div className="mb-4">
            <button
              type="button"
              onClick={() => setIsExpanded(!isExpanded)}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-100/80 dark:bg-white/[0.04] hover:bg-slate-200/70 dark:hover:bg-white/[0.08] text-xs font-medium text-slate-600 dark:text-slate-300 transition select-none"
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  msg.isThinking ? "bg-blue-500 animate-pulse" : "bg-emerald-500"
                }`}
              />
              <span>
                {msg.isThinking
                  ? msg.progressMessage || "正在检索并交叉核验..."
                  : `研究执行轨迹 · 用时 ${msg.reasoningDuration || 0} 秒${
                      msg.actions?.length ? ` · ${msg.actions.length} 步` : ""
                    }`}
              </span>
              <svg
                className={`w-3.5 h-3.5 text-slate-400 transition-transform duration-200 ${isExpanded ? "rotate-180" : ""}`}
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M19 9l-7 7-7-7" />
              </svg>
            </button>

            {isExpanded && (
              <div
                ref={reasoningRef}
                className="mt-2.5 pl-3.5 border-l-2 border-slate-200 dark:border-white/[0.1] text-xs text-slate-500 dark:text-slate-400 space-y-2 max-h-[300px] overflow-y-auto"
              >
                {msg.actions && msg.actions.length > 0 && (
                  <div className="space-y-1.5">
                    {msg.actions.map((action, idx) => (
                      <div key={idx} className="flex items-start gap-2">
                        <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-blue-500/80 shrink-0" />
                        <span>{action}</span>
                      </div>
                    ))}
                  </div>
                )}
                {msg.reasoningText && (
                  <div className="prose prose-sm dark:prose-invert max-w-none text-xs leading-relaxed opacity-85">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.reasoningText}</ReactMarkdown>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* 2. Perplexica / Morphic 风格：正文上方横向信源卡片带 */}
        {evidenceItems.length > 0 && (
          <div className="mb-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500">
                可溯源信源 ({evidenceItems.length})
              </span>
              {onInspectEvidence && (
                <button
                  type="button"
                  onClick={() => onInspectEvidence(msg, evidenceItems[0]?.id)}
                  className="text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:underline"
                >
                  展开核查全部 ↗
                </button>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
              {evidenceItems.slice(0, 6).map((ev) => (
                <button
                  key={ev.id}
                  type="button"
                  onClick={() => onInspectEvidence?.(msg, ev.id)}
                  className="text-left p-2.5 rounded-xl border border-slate-200/80 dark:border-white/[0.08] bg-slate-50/70 dark:bg-[#0F141E]/80 hover:border-blue-500/40 dark:hover:border-blue-400/40 transition group"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-[10.5px] font-mono font-semibold text-blue-600 dark:text-blue-400">
                      [{ev.id}]
                    </span>
                    <span className="text-[10px] text-slate-400 dark:text-slate-500 truncate tabular-nums">
                      {ev.period && ev.period !== "未披露" ? ev.period : getDomain(ev.source_url)}
                    </span>
                  </div>
                  <p className="mt-1 text-[12px] font-medium text-slate-700 dark:text-slate-200 group-hover:text-blue-600 dark:group-hover:text-blue-300 truncate">
                    {ev.title && ev.title !== ev.source_url ? ev.title : getDomain(ev.source_url)}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-400 dark:text-slate-500 line-clamp-1">
                    {ev.quote}
                  </p>
                </button>
              ))}
            </div>
            {reviewFeedback && (
              <div
                className={`w-full mt-1 text-[11.5px] px-2.5 py-1 rounded-lg border ${
                  reviewFeedback.type === "success"
                    ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-700 dark:text-emerald-300"
                    : "bg-red-500/10 border-red-500/25 text-red-700 dark:text-red-300"
                }`}
              >
                {reviewFeedback.text}
              </div>
            )}
          </div>
        )}

        {/* 3. 研究草稿 Markdown 正文 */}
        {cleanText && (
          <div
            className="prose prose-sm dark:prose-invert max-w-none
              prose-p:text-[15px] prose-p:my-2.5 prose-p:leading-[1.8]
              prose-h1:text-xl prose-h1:mt-2 prose-h1:mb-3 prose-h1:font-semibold
              prose-h2:text-[17px] prose-h2:mt-5 prose-h2:mb-2.5 prose-h2:font-semibold prose-h2:pb-1.5 prose-h2:border-b prose-h2:border-slate-200/70 dark:prose-h2:border-white/[0.06]
              prose-h3:text-[15.5px] prose-h3:mt-4 prose-h3:mb-1.5 prose-h3:font-semibold
              prose-ul:text-[15px] prose-ul:my-2 prose-ul:pl-5
              prose-ol:text-[15px] prose-ol:my-2 prose-ol:pl-5
              prose-li:my-1
              prose-pre:p-0 prose-pre:bg-transparent"
          >
            {isStreaming ? (
              <div className="whitespace-pre-wrap font-sans text-[15px] leading-[1.8]">{cleanText}</div>
            ) : (
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  code({ inline, className, children, ...props }: React.HTMLAttributes<HTMLElement> & { inline?: boolean }) {
                    const match = /language-(\w+)/.exec(className || "");
                    const codeString = String(children).replace(/\n$/, "");
                    return !inline && match ? (
                      <CodeBlock language={match[1]} code={codeString} {...props} />
                    ) : (
                      <code
                        className="bg-slate-100 dark:bg-white/[0.07] text-blue-700 dark:text-blue-300 px-1.5 py-0.5 rounded text-[13.5px] font-mono"
                        {...props}
                      >
                        {children}
                      </code>
                    );
                  },
                }}
              >
                {cleanText}
              </ReactMarkdown>
            )}
          </div>
        )}

        {/* 4. ECharts 图表 */}
        {charts.length > 0 && !isStreaming && (
          <div className="mt-4 flex flex-col gap-4 w-full">
            {charts.map((config, idx) => (
              <div
                key={idx}
                className="bg-slate-50 dark:bg-[#0F141E] p-4 rounded-xl border border-slate-200 dark:border-white/[0.08] w-full"
              >
                <ReactECharts option={config} style={{ height: "340px", width: "100%" }} notMerge={true} />
              </div>
            ))}
          </div>
        )}

        {isStreaming && !msg.isThinking && (
          <span className="inline-block w-1.5 h-4 bg-blue-500 animate-pulse ml-1 align-middle rounded-xs" />
        )}

        {/* 5. 底部信息与操作栏 */}
        {isStreaming && (msg.metaUpdate || msg.meta) && (
          <div className="mt-4 pt-3 border-t border-slate-100 dark:border-white/[0.06]">
            <MetaBar meta={msg.meta} metaUpdate={msg.metaUpdate} />
          </div>
        )}

        {!isStreaming && (
          <div className="mt-4 pt-3 border-t border-slate-100 dark:border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
            <MetaBar meta={msg.meta} metaUpdate={msg.metaUpdate} />

            <div className="flex flex-wrap items-center gap-1.5 ml-auto">
              {/* 打开右侧证据面板 */}
              {onInspectEvidence && (evidenceItems.length > 0 || showResearchControls) && (
                <button
                  type="button"
                  onClick={() => onInspectEvidence(msg)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11.5px] font-medium text-slate-600 dark:text-slate-300 bg-slate-100 dark:bg-white/[0.05] hover:bg-slate-200/70 dark:hover:bg-white/[0.1] transition"
                >
                  证据面板{evidenceItems.length > 0 ? ` (${evidenceItems.length})` : ""}
                </button>
              )}

              {/* 克制的分段式 HITL 复核控件（仅真实研究草稿显示） */}
              {showResearchControls && (
                <div className="inline-flex items-center rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0F141E] p-0.5">
                  <button
                    type="button"
                    disabled={reviewSubmitting}
                    onClick={() => handleReview("approved")}
                    className={`px-2 py-0.5 rounded-md text-[11.5px] font-medium transition ${
                      reviewDecision?.decision === "approved"
                        ? "bg-emerald-600 text-white"
                        : "text-slate-600 dark:text-slate-300 hover:text-emerald-600 dark:hover:text-emerald-400"
                    }`}
                  >
                    {reviewDecision?.decision === "approved" ? "✓ 已批准" : "批准"}
                  </button>
                  <button
                    type="button"
                    disabled={reviewSubmitting}
                    onClick={() => handleReview("needs_revision")}
                    className={`px-2 py-0.5 rounded-md text-[11.5px] font-medium transition ${
                      reviewDecision?.decision === "needs_revision"
                        ? "bg-amber-600 text-white"
                        : "text-slate-600 dark:text-slate-300 hover:text-amber-600 dark:hover:text-amber-400"
                    }`}
                  >
                    {reviewDecision?.decision === "needs_revision" ? "✎ 需修改" : "需修改"}
                  </button>
                  {reviewDecision?.decision === "needs_revision" && onReviseRequest && (
                    <button
                      type="button"
                      onClick={() => onReviseRequest(msg, reviewDecision.comment)}
                      className="ml-0.5 px-2 py-0.5 rounded-md text-[11.5px] font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-500/10 transition"
                      title="基于人工复核意见重新生成研究草稿"
                    >
                      重新生成
                    </button>
                  )}
                </div>
              )}

              {/* 复制草稿 */}
              <button
                type="button"
                onClick={handleCopyDraft}
                title="复制研究草稿"
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06] transition text-[11px]"
              >
                {copiedDraft ? (
                  <span className="text-emerald-500 font-medium px-1">已复制</span>
                ) : (
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                  </svg>
                )}
              </button>

              {/* 👍 / 👎 反馈 */}
              <button
                type="button"
                onClick={() => handleFeedback("up")}
                disabled={submitting}
                title="有帮助"
                aria-label="有帮助"
                className={`p-1.5 rounded-lg transition-colors ${
                  feedback === "up"
                    ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                    : "text-slate-400 hover:text-emerald-600 dark:hover:text-emerald-400 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                }`}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill={feedback === "up" ? "currentColor" : "none"} stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M7 10v12" />
                  <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2h0a3.13 3.13 0 0 1 3 3.88Z" />
                </svg>
              </button>
              <button
                type="button"
                onClick={() => handleFeedback("down")}
                disabled={submitting}
                title="待改进"
                aria-label="待改进"
                className={`p-1.5 rounded-lg transition-colors ${
                  feedback === "down"
                    ? "bg-red-500/15 text-red-600 dark:text-red-400"
                    : "text-slate-400 hover:text-red-600 dark:hover:text-red-400 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                }`}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill={feedback === "down" ? "currentColor" : "none"} stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M17 14V2" />
                  <path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22h0a3.13 3.13 0 0 1-3-3.88Z" />
                </svg>
              </button>
            </div>
            {reviewFeedback && (
              <div
                className={`w-full mt-1 text-[11.5px] px-2.5 py-1 rounded-lg border ${
                  reviewFeedback.type === "success"
                    ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-700 dark:text-emerald-300"
                    : "bg-red-500/10 border-red-500/25 text-red-700 dark:text-red-300"
                }`}
              >
                {reviewFeedback.text}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
