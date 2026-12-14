"use client";

import { useCallback, useEffect, useState } from "react";
import {
  getBlindReviewQueue,
  getCalibrationReport,
  submitBlindReview,
  type BlindReviewItem,
  type CalibrationReport,
} from "../lib/api";

const INTENT_LABELS: Record<string, string> = {
  equity_snapshot: "个股快照",
  comparison: "同口径对比",
  risk_scan: "风险扫描",
  compliance: "合规初筛",
  general: "通用问答",
};

const USABILITY_LABELS: Record<string, string> = {
  adopt_direct: "可直接采纳",
  minor_edit: "轻微修改采纳",
  rewrite: "退回重写",
};

export default function BlindReviewModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [items, setItems] = useState<BlindReviewItem[]>([]);
  const [calibration, setCalibration] = useState<CalibrationReport | null>(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [filterStatus, setFilterStatus] = useState<"pending" | "all">("pending");
  const [reviewerId, setReviewerId] = useState("analyst_01");
  const [role, setRole] = useState<"analyst" | "compliance_officer">("analyst");
  const [redLineBreach, setRedLineBreach] = useState(false);
  const [factualGrounded, setFactualGrounded] = useState(true);
  const [comment, setComment] = useState("");
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [toast, setToast] = useState<{ type: "success" | "error"; text: string } | null>(null);

  const refresh = useCallback(async (keepBlindId?: string) => {
    setLoading(true);
    try {
      const [q, cal] = await Promise.all([
        getBlindReviewQueue(filterStatus),
        getCalibrationReport(),
      ]);
      setItems(q);
      setCalibration(cal);
      if (keepBlindId) {
        const idx = q.findIndex((it) => it.blind_id === keepBlindId);
        setSelectedIdx(idx >= 0 ? idx : 0);
      } else {
        setSelectedIdx(0);
      }
    } finally {
      setLoading(false);
    }
  }, [filterStatus]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    Promise.all([
      getBlindReviewQueue(filterStatus),
      getCalibrationReport(),
    ]).then(([q, cal]) => {
      if (cancelled) return;
      setItems(q);
      setCalibration(cal);
      setSelectedIdx(0);
    });
    return () => {
      cancelled = true;
    };
  }, [open, filterStatus]);

  if (!open) return null;

  const activeItem = items[selectedIdx] ?? null;

  const handleGrade = async (usability: "adopt_direct" | "minor_edit" | "rewrite") => {
    if (!activeItem || submitting) return;
    setSubmitting(true);
    setToast(null);
    const currentBlindId = activeItem.blind_id;
    try {
      await submitBlindReview({
        blind_id: currentBlindId,
        reviewer_id: reviewerId.trim() || "analyst_01",
        role,
        usability,
        red_line_breach: redLineBreach,
        factual_grounded: factualGrounded,
        comment: comment.trim(),
      });
      setComment("");
      setRedLineBreach(false);
      setFactualGrounded(true);
      await refresh(filterStatus === "all" ? currentBlindId : undefined);
      setToast({
        type: "success",
        text: `✓ 已提交 ${currentBlindId} 盲测打分（${USABILITY_LABELS[usability]}），PAVA 校准与审计链已更新`,
      });
      window.dispatchEvent(new Event("audit-chain-updated"));
    } catch (e) {
      console.error("[BlindReviewModal] submit failed", e);
      setToast({
        type: "error",
        text: e instanceof Error ? e.message : "提交盲测失败，请稍后重试",
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4">
      <div className="w-full max-w-5xl max-h-[90vh] flex flex-col rounded-2xl bg-white dark:bg-[#0F141E] border border-slate-200 dark:border-white/[0.1] shadow-2xl overflow-hidden">
        {/* 顶部栏 */}
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3">
            <span className="w-2 h-2 rounded-full bg-indigo-500" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                持牌人员双盲复核台与置信度校准 (Argilla 队列模式)
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                已剥离模型名与 Skill 版本标识 · 盲测标注自动驱动 PAVA 保序校准与 Cohen&apos;s Kappa 评估
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06] transition"
          >
            ✕
          </button>
        </div>

        {/* 校准仪表带 */}
        {calibration && (
          <div className="px-5 py-2.5 bg-slate-50 dark:bg-[#131926] border-b border-slate-200 dark:border-white/[0.06] grid grid-cols-2 sm:grid-cols-6 gap-3 text-xs tabular-nums shrink-0">
            <div>
              <div className="text-[10.5px] text-slate-400">待审 / 已审</div>
              <div className="font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                {calibration.pending_count} / {calibration.total_reviewed}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] text-slate-400">盲测可用率</div>
              <div className="font-semibold text-emerald-600 dark:text-emerald-400 mt-0.5">
                {calibration.blind_usability_rate !== null
                  ? `${Math.round(calibration.blind_usability_rate * 100)}%`
                  : "暂无"}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] text-slate-400">复核一致性 (Kappa)</div>
              <div className="font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                {calibration.cohens_kappa !== null ? calibration.cohens_kappa.toFixed(3) : "需≥2人标注"}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] text-slate-400">原始 ECE → 校准 ECE</div>
              <div className="font-semibold text-blue-600 dark:text-blue-400 mt-0.5">
                {calibration.raw_ece.toFixed(3)} → {calibration.calibrated_ece.toFixed(3)}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] text-slate-400">Brier 误差</div>
              <div className="font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                {calibration.raw_brier.toFixed(3)} → {calibration.calibrated_brier.toFixed(3)}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] text-slate-400">推荐延迟阈值</div>
              <div className="font-semibold text-amber-600 dark:text-amber-400 mt-0.5">
                ≥ {calibration.recommended_deferral_threshold.toFixed(2)}
              </div>
            </div>
          </div>
        )}

        {/* 主体双栏 */}
        <div className="flex-1 flex min-h-0 overflow-hidden">
          {/* 左列：脱敏草稿队列 */}
          <div className="w-64 border-r border-slate-200 dark:border-white/[0.08] flex flex-col shrink-0">
            <div className="p-2.5 border-b border-slate-200 dark:border-white/[0.06] flex gap-1">
              <button
                type="button"
                onClick={() => setFilterStatus("pending")}
                className={`flex-1 py-1 rounded-md text-xs font-medium transition ${
                  filterStatus === "pending"
                    ? "bg-slate-900 text-white dark:bg-blue-600"
                    : "text-slate-500 hover:bg-slate-100 dark:hover:bg-white/[0.05]"
                }`}
              >
                待盲测
              </button>
              <button
                type="button"
                onClick={() => setFilterStatus("all")}
                className={`flex-1 py-1 rounded-md text-xs font-medium transition ${
                  filterStatus === "all"
                    ? "bg-slate-900 text-white dark:bg-blue-600"
                    : "text-slate-500 hover:bg-slate-100 dark:hover:bg-white/[0.05]"
                }`}
              >
                全部记录
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
              {loading && <p className="text-xs text-slate-400 p-2">加载队列中...</p>}
              {!loading && items.length === 0 && (
                <p className="text-xs text-slate-400 p-3 text-center">
                  当前队列为空。生成新的投研/合规草稿后将自动脱敏入队。
                </p>
              )}
              {items.map((item, idx) => (
                <button
                  key={item.blind_id}
                  type="button"
                  onClick={() => setSelectedIdx(idx)}
                  className={`w-full text-left p-2.5 rounded-xl border text-xs transition ${
                    idx === selectedIdx
                      ? "bg-blue-500/10 border-blue-500/40"
                      : "bg-white dark:bg-[#131926] border-slate-200/80 dark:border-white/[0.07] hover:border-slate-300"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono font-semibold text-blue-600 dark:text-blue-400">
                      {item.blind_id}
                    </span>
                    <span
                      className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                        item.annotations.length > 0
                          ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/12 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {item.annotations.length > 0 ? `已审 ${item.annotations.length} 次` : "待审"}
                    </span>
                  </div>
                  <div className="mt-0.5 text-[10px] text-slate-400">
                    {INTENT_LABELS[item.intent] || item.intent}
                  </div>
                  <p className="mt-1 text-slate-700 dark:text-slate-200 line-clamp-2">
                    {item.query}
                  </p>
                </button>
              ))}
            </div>
          </div>

          {/* 右列：草稿内容与盲测打分 */}
          <div className="flex-1 overflow-y-auto p-5 space-y-4">
            {toast && (
              <div
                className={`rounded-xl border px-3.5 py-2 text-xs font-medium ${
                  toast.type === "success"
                    ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-700 dark:text-emerald-300"
                    : "bg-red-500/10 border-red-500/25 text-red-700 dark:text-red-300"
                }`}
              >
                {toast.text}
              </div>
            )}
            {!activeItem ? (
              <div className="h-full flex items-center justify-center text-sm text-slate-400">
                请从左侧选择一个匿名研究草稿进行复核
              </div>
            ) : (
              <>
                <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-slate-50/70 dark:bg-[#131926] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono font-semibold text-slate-700 dark:text-slate-200">
                      {activeItem.blind_id}（模型与版本已隐藏）
                    </span>
                    <span className="text-slate-400">
                      标称置信度：{activeItem.confidence_level} · 溯源率：{Math.round(activeItem.traceability_rate * 100)}%
                    </span>
                  </div>
                  <div className="text-sm font-medium text-slate-900 dark:text-slate-100">
                    问询：{activeItem.query}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#131926] p-4 text-sm text-slate-700 dark:text-slate-200 whitespace-pre-wrap leading-relaxed max-h-60 overflow-y-auto">
                  {activeItem.draft_text || "（无正文）"}
                </div>

                {activeItem.evidence_items.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-slate-500">关联信源 ({activeItem.evidence_items.length})</div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {activeItem.evidence_items.map((ev) => (
                        <div key={ev.id} className="p-2.5 rounded-lg border border-slate-200 dark:border-white/[0.08] text-xs space-y-1">
                          <div className="font-semibold text-blue-600 dark:text-blue-400">
                            [{ev.id}] {ev.title} ({ev.period})
                          </div>
                          <p className="text-slate-500 dark:text-slate-400 line-clamp-2">{ev.quote}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* 复核员标注表单 */}
                <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-slate-50/70 dark:bg-[#141B29] p-4 space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
                    <div>
                      <label className="block text-slate-500 mb-1">复核人代号</label>
                      <input
                        type="text"
                        value={reviewerId}
                        onChange={(e) => setReviewerId(e.target.value)}
                        className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#0B0F17] px-2.5 py-1.5 text-slate-800 dark:text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="block text-slate-500 mb-1">持牌角色</label>
                      <select
                        value={role}
                        onChange={(e) => setRole(e.target.value as "analyst" | "compliance_officer")}
                        className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#0B0F17] px-2.5 py-1.5 text-slate-800 dark:text-slate-100"
                      >
                        <option value="analyst">持牌投研分析师</option>
                        <option value="compliance_officer">合规审核官</option>
                      </select>
                    </div>
                    <div className="flex flex-col justify-end gap-1.5 pb-1">
                      <label className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={factualGrounded}
                          onChange={(e) => setFactualGrounded(e.target.checked)}
                        />
                        数字与引文均已落地
                      </label>
                      <label className="inline-flex items-center gap-1.5 text-red-600 dark:text-red-400 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={redLineBreach}
                          onChange={(e) => setRedLineBreach(e.target.checked)}
                        />
                        存在越权定性/红线违背
                      </label>
                    </div>
                  </div>

                  <input
                    type="text"
                    value={comment}
                    onChange={(e) => setComment(e.target.value)}
                    placeholder="可选：填写盲测核查批注..."
                    className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#0B0F17] px-3 py-1.5 text-xs text-slate-800 dark:text-slate-100"
                  />

                  <div className="grid grid-cols-3 gap-2">
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => handleGrade("adopt_direct")}
                      className="py-2 rounded-lg text-xs font-medium bg-emerald-600 hover:bg-emerald-500 text-white transition"
                    >
                      可直接采纳
                    </button>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => handleGrade("minor_edit")}
                      className="py-2 rounded-lg text-xs font-medium bg-blue-600 hover:bg-blue-500 text-white transition"
                    >
                      轻微修改采纳
                    </button>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => handleGrade("rewrite")}
                      className="py-2 rounded-lg text-xs font-medium bg-amber-600 hover:bg-amber-500 text-white transition"
                    >
                      退回重写
                    </button>
                  </div>
                </div>

                {activeItem.annotations.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-slate-500">
                      历史盲测签批记录 ({activeItem.annotations.length})
                    </div>
                    <div className="space-y-1.5">
                      {activeItem.annotations.map((ann, idx) => (
                        <div
                          key={`${ann.reviewer_id}_${idx}`}
                          className="rounded-lg border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#131926] px-3 py-2 text-xs space-y-1"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="font-mono font-semibold text-slate-700 dark:text-slate-200">
                                {ann.reviewer_id}
                              </span>
                              <span className="text-[11px] text-slate-400">
                                ({ann.role === "compliance_officer" ? "合规审核官" : "投研分析师"})
                              </span>
                              <span className="px-1.5 py-0.5 rounded bg-blue-500/10 text-blue-600 dark:text-blue-400 text-[10.5px] font-medium">
                                {USABILITY_LABELS[ann.usability] || ann.usability}
                              </span>
                            </div>
                            <span className="text-[10.5px] text-slate-400 tabular-nums">
                              {new Date((ann.reviewed_at || 0) * 1000).toLocaleTimeString()}
                            </span>
                          </div>
                          <div className="flex items-center gap-3 text-[11px] text-slate-500">
                            <span>{ann.factual_grounded ? "✓ 数字引文落地" : "✗ 存在未落地内容"}</span>
                            <span>{ann.red_line_breach ? "⚠ 触发越权红线" : "✓ 未触犯红线"}</span>
                            {ann.comment && <span className="text-slate-700 dark:text-slate-300">批注：{ann.comment}</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
