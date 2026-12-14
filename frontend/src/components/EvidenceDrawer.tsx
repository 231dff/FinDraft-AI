"use client";

import { useEffect, useRef, useState } from "react";
import type { ChatMessage, ReviewDecision } from "../lib/types";
import { submitReview } from "../lib/api";

const INTENT_LABELS: Record<string, string> = {
  equity_snapshot: "个股快照",
  comparison: "同口径对比",
  risk_scan: "风险扫描",
  compliance: "合规初筛",
  general: "通用问答",
};

const STAGE_LABELS: Record<string, string> = {
  retrieval: "证据检索中",
  cross_check: "独立交叉校验中",
  drafting: "草稿合成中",
  completed: "草稿已生成",
  deferred: "延迟拒答（需人工介入）",
  blocked: "边界已拦截",
};

const CONF_LABELS: Record<string, { label: string; cls: string }> = {
  high: {
    label: "高置信",
    cls: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  medium: {
    label: "中置信",
    cls: "bg-sky-500/10 text-sky-700 dark:text-sky-300 border-sky-500/25",
  },
  low: {
    label: "低置信",
    cls: "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25",
  },
};

function parseCoverage(raw?: string): { covered: number; total: number; pct: number } {
  if (!raw) return { covered: 0, total: 5, pct: 0 };
  const m = raw.match(/(\d+)\s*\/\s*(\d+)/);
  if (!m) return { covered: 0, total: 5, pct: 0 };
  const covered = Number(m[1]) || 0;
  const total = Math.max(Number(m[2]) || 5, 1);
  return { covered, total, pct: Math.min(100, Math.round((covered / total) * 100)) };
}

function getDomain(url: string): string {
  try {
    if (url.startsWith("kb://")) return "本地知识库";
    if (url.startsWith("graph://")) return "知识图谱";
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "外部信源";
  }
}

export default function EvidenceDrawer({
  open,
  message,
  focusedEvidenceId,
  onClose,
  onReviewUpdated,
  onReviseRequest,
}: {
  open: boolean;
  message: ChatMessage | null;
  focusedEvidenceId?: string | null;
  onClose: () => void;
  onReviewUpdated?: (msgId: string, decision: ReviewDecision) => void;
  onReviseRequest?: (msg: ChatMessage, comment?: string) => void;
}) {
  const [comment, setComment] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [localReview, setLocalReview] = useState<ReviewDecision | null>(
    message?.reviewDecision ?? null
  );
  const [reviewFeedback, setReviewFeedback] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const cardRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    if (open && focusedEvidenceId && cardRefs.current[focusedEvidenceId]) {
      cardRefs.current[focusedEvidenceId]?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    }
  }, [open, focusedEvidenceId]);

  if (!open) return null;

  const mu = message?.metaUpdate;
  const meta = message?.meta;
  const evidenceItems = message?.evidenceItems || mu?.evidence_items || [];
  const warnings = mu?.warnings || [];
  const intentKey = mu?.intent || "general";
  const stageKey = mu?.analysis_stage || (meta?.deferred ? "deferred" : meta ? "completed" : "retrieval");
  const confKey = mu?.confidence_level || meta?.confidence_level || "medium";
  const confMeta = CONF_LABELS[confKey] || CONF_LABELS.medium;
  const coverage = parseCoverage(mu?.evidence_coverage);
  const traceabilityRate = mu?.traceability_rate ?? meta?.traceability_rate;
  const runId = message?.runId || meta?.run_id || mu?.run_id;
  const redLineTriggered = Boolean(mu?.red_line_triggered || meta?.red_line_triggered);
  const activeReview = localReview ?? message?.reviewDecision ?? null;

  const handleReview = async (decision: "approved" | "needs_revision") => {
    if (!runId || !message || submitting) return;
    setSubmitting(true);
    setReviewFeedback(null);
    try {
      const res = await submitReview({
        run_id: runId,
        decision,
        reviewer: intentKey === "compliance" ? "compliance_officer" : "analyst",
        comment: comment.trim(),
      });
      if (res?.ok && res.review_decision) {
        setLocalReview(res.review_decision);
        setComment("");
        onReviewUpdated?.(message.id, res.review_decision);
        setReviewFeedback({
          type: "success",
          text: decision === "approved" ? "✓ 已批准并写入 RunTrace 与 SHA-256 审计链" : "✎ 已标为需修改并写入 RunTrace 与 SHA-256 审计链",
        });
        window.dispatchEvent(new Event("audit-chain-updated"));
      } else {
        setReviewFeedback({ type: "error", text: "签批未生效，请重试" });
      }
    } catch (e) {
      console.error("[EvidenceDrawer] review failed", e);
      setReviewFeedback({
        type: "error",
        text: e instanceof Error ? `${e.message}（若 Pod 刚重启，轨迹可能已清空，请重新提问）` : "提交复核失败，请重试",
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <aside className="fixed inset-y-0 right-0 z-40 w-full max-w-[390px] xl:static xl:z-auto xl:w-[390px] shrink-0 h-screen bg-white dark:bg-[#0F141E] border-l border-slate-200 dark:border-white/[0.08] flex flex-col shadow-2xl xl:shadow-none transition-all">
      {/* Drawer Header */}
      <div className="h-12 px-4 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-blue-500" />
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            证据链与审计核查
          </h3>
          {evidenceItems.length > 0 && (
            <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-100 dark:bg-white/[0.06] text-slate-600 dark:text-slate-300 tabular-nums">
              {evidenceItems.length}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06] transition"
          title="关闭证据面板"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="18" y1="6" x2="6" y2="18" />
            <line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {!message ? (
          <div className="h-full flex flex-col items-center justify-center text-center px-6 py-12 text-slate-400 dark:text-slate-500">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="mb-3 opacity-60">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
              <polyline points="14 2 14 8 20 8" />
              <line x1="16" y1="13" x2="8" y2="13" />
              <line x1="16" y1="17" x2="8" y2="17" />
            </svg>
            <p className="text-sm font-medium text-slate-600 dark:text-slate-300">尚未选择研究草稿</p>
            <p className="text-xs mt-1 leading-relaxed">
              点击任意研究报告中的 <code className="px-1 py-0.5 rounded bg-slate-100 dark:bg-white/[0.06]">[E1]</code> 引用或“证据面板”，即可在此逐条核对原文摘录、报告期与提交复核决定。
            </p>
          </div>
        ) : (
          <>
            {/* 1. 运行态与覆盖度卡 */}
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-slate-50/70 dark:bg-[#141B29] p-3.5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    {INTENT_LABELS[intentKey] || intentKey}
                  </span>
                  <span className="text-slate-300 dark:text-slate-700">·</span>
                  <span className="text-xs font-medium text-slate-800 dark:text-slate-200">
                    {STAGE_LABELS[stageKey] || stageKey}
                  </span>
                </div>
                <span className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${confMeta.cls}`}>
                  {confMeta.label}
                </span>
              </div>

              {/* 覆盖度进度条 */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                  <span>必查维度覆盖</span>
                  <span className="font-medium text-slate-700 dark:text-slate-200">
                    {coverage.covered} / {coverage.total} 维度
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-white/[0.08] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-blue-500 transition-all duration-300"
                    style={{ width: `${coverage.pct}%` }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2 pt-1 border-t border-slate-200/70 dark:border-white/[0.06] text-[11px] tabular-nums">
                <div>
                  <div className="text-slate-400 dark:text-slate-500">报告期</div>
                  <div className="font-medium text-slate-700 dark:text-slate-200 mt-0.5">
                    {mu?.report_period && mu.report_period !== "unknown" ? mu.report_period : "自动对齐"}
                  </div>
                </div>
                <div>
                  <div className="text-slate-400 dark:text-slate-500">溯源率</div>
                  <div className="font-medium text-slate-700 dark:text-slate-200 mt-0.5">
                    {typeof traceabilityRate === "number" ? `${Math.round(traceabilityRate * 100)}%` : "—"}
                  </div>
                </div>
                <div>
                  <div className="text-slate-400 dark:text-slate-500">预算剩余</div>
                  <div className="font-medium text-slate-700 dark:text-slate-200 mt-0.5">
                    {typeof mu?.tool_budget_remaining === "number" ? `${mu.tool_budget_remaining} / 10` : "—"}
                  </div>
                </div>
              </div>
            </div>

            {/* 2. 红线与校验告警 */}
            {(redLineTriggered || warnings.length > 0) && (
              <div
                className={`rounded-xl border p-3 text-xs space-y-1.5 border-l-[3px] ${
                  redLineTriggered
                    ? "bg-red-500/5 border-red-500/20 border-l-red-500 text-red-700 dark:text-red-300"
                    : "bg-amber-500/5 border-amber-500/20 border-l-amber-500 text-amber-700 dark:text-amber-300"
                }`}
              >
                <div className="font-semibold">
                  {redLineTriggered ? "边界保护已触发" : `独立校验提示 (${warnings.length})`}
                </div>
                {warnings.map((w, i) => (
                  <p key={i} className="leading-relaxed opacity-90">
                    · {w}
                  </p>
                ))}
              </div>
            )}

            {/* 3. 证据明细 */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  可溯源证据池
                </h4>
                {runId && (
                  <span className="text-[11px] font-mono text-slate-400 dark:text-slate-500">
                    {runId}
                  </span>
                )}
              </div>

              {evidenceItems.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-200 dark:border-white/[0.1] p-4 text-xs text-slate-400 dark:text-slate-500 text-center">
                  本轮未采集到外部或知识库引用片段。
                </div>
              ) : (
                <div className="space-y-2.5">
                  {evidenceItems.map((ev) => {
                    const isFocused = focusedEvidenceId === ev.id;
                    return (
                      <div
                        key={ev.id}
                        ref={(el) => {
                          cardRefs.current[ev.id] = el;
                        }}
                        className={`rounded-xl border p-3 transition-all text-xs space-y-2 ${
                          isFocused
                            ? "border-blue-500 bg-blue-500/[0.06] ring-2 ring-blue-500/20"
                            : "border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#131926] hover:border-slate-300 dark:hover:border-white/[0.15]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="px-1.5 py-0.5 rounded bg-blue-500/12 text-blue-600 dark:text-blue-400 font-mono font-semibold shrink-0">
                              [{ev.id}]
                            </span>
                            <span className="font-medium text-slate-800 dark:text-slate-100 truncate">
                              {ev.title && ev.title !== ev.source_url ? ev.title : getDomain(ev.source_url)}
                            </span>
                          </div>
                          <span className="shrink-0 px-1.5 py-0.5 rounded bg-slate-100 dark:bg-white/[0.06] text-[10px] text-slate-500 dark:text-slate-400 tabular-nums">
                            {ev.period || "未披露"}
                          </span>
                        </div>

                        <p className="text-slate-600 dark:text-slate-300 leading-relaxed whitespace-pre-wrap break-words">
                          {ev.quote}
                        </p>

                        <div className="flex items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
                          <span className="font-mono">{ev.tool_name}</span>
                          {ev.source_url && (
                            <a
                              href={ev.source_url}
                              target="_blank"
                              rel="noreferrer"
                              className="text-blue-600 dark:text-blue-400 hover:underline truncate max-w-[210px]"
                            >
                              查看信源 ↗
                            </a>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* 4. HITL 复核决定 */}
            {runId ? (
              <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-slate-50/70 dark:bg-[#141B29] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                    人工复核签批 (HITL)
                  </span>
                  {activeReview ? (
                    <span
                      className={`text-[11px] font-medium px-2 py-0.5 rounded-full ${
                        activeReview.decision === "approved"
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {activeReview.decision === "approved" ? "已批准" : "需修改"}
                    </span>
                  ) : (
                    <span className="text-[11px] text-slate-400">待复核</span>
                  )}
                </div>

                {activeReview && (
                  <div className="rounded-lg border border-slate-200/80 dark:border-white/[0.08] bg-white/80 dark:bg-[#0B0F17] p-2 text-[11px] text-slate-600 dark:text-slate-300 space-y-1">
                    <div className="flex items-center justify-between text-slate-400">
                      <span>复核人：{activeReview.reviewer === "compliance_officer" ? "合规审核官" : "投研分析师"}</span>
                      <span className="tabular-nums">
                        {new Date((activeReview.reviewed_at || 0) * 1000).toLocaleTimeString()}
                      </span>
                    </div>
                    {activeReview.comment && (
                      <div className="text-slate-700 dark:text-slate-200">批注：{activeReview.comment}</div>
                    )}
                  </div>
                )}

                {reviewFeedback && (
                  <div
                    className={`rounded-lg border px-2.5 py-1.5 text-[11px] ${
                      reviewFeedback.type === "success"
                        ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-700 dark:text-emerald-300"
                        : "bg-red-500/10 border-red-500/25 text-red-700 dark:text-red-300"
                    }`}
                  >
                    {reviewFeedback.text}
                  </div>
                )}

                <textarea
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="可选：填写复核批注（同步写入 RunTrace 与 SHA-256 审计链）"
                  rows={2}
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#0B0F17] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200 placeholder-slate-400 focus:outline-none focus:border-blue-500/50 resize-none"
                />

                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => handleReview("approved")}
                    className={`py-1.5 rounded-lg text-xs font-medium border transition ${
                      activeReview?.decision === "approved"
                        ? "bg-emerald-600 text-white border-emerald-600"
                        : "bg-white dark:bg-[#131926] text-emerald-700 dark:text-emerald-300 border-emerald-500/30 hover:bg-emerald-500/10"
                    }`}
                  >
                    ✓ 批准草稿
                  </button>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => handleReview("needs_revision")}
                    className={`py-1.5 rounded-lg text-xs font-medium border transition ${
                      activeReview?.decision === "needs_revision"
                        ? "bg-amber-600 text-white border-amber-600"
                        : "bg-white dark:bg-[#131926] text-amber-700 dark:text-amber-300 border-amber-500/30 hover:bg-amber-500/10"
                    }`}
                  >
                    ✎ 退回修改
                  </button>
                </div>

                {activeReview?.decision === "needs_revision" && onReviseRequest && message && (
                  <button
                    type="button"
                    onClick={() => onReviseRequest(message, activeReview.comment)}
                    className="w-full py-1.5 rounded-lg text-xs font-medium bg-blue-600 hover:bg-blue-500 text-white transition"
                  >
                    ↻ 按批注重新生成草稿
                  </button>
                )}
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-slate-200 dark:border-white/[0.08] p-3 text-[11.5px] text-slate-400 dark:text-slate-500">
                当前消息为历史或缓存记录，未绑定本次运行轨迹，发起新问询后即可在此提交 HITL 签批。
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
