"use client";

import { useEffect, useState } from "react";
import { useChat } from "../providers/ChatProvider";
import { getAuditStatus, type AuditVerifyResult } from "../lib/api";
import BlindReviewModal from "./BlindReviewModal";
import SettingsModal from "./SettingsModal";

interface SidebarProps {
  isOpen: boolean;
  onClose: () => void;
  onQuickPrompt?: (prompt: string) => void;
}

const SKILL_SHORTCUTS = [
  {
    name: "个股快照",
    badge: "5 维度",
    prompt: "分析一下宁德时代2025Q3的营收、毛利率与主要风险",
  },
  {
    name: "同口径对比",
    badge: "对齐",
    prompt: "对比一下宁德时代和比亚迪2025Q3的盈利能力与毛利率差异",
  },
  {
    name: "风险扫描",
    badge: "信源绑定",
    prompt: "扫描一下万科近期有哪些财务与信用风险异常点",
  },
  {
    name: "合规初筛",
    badge: "只筛不判",
    prompt: "私募基金宣传材料中写“保本保收益”是否合规？请做合规初筛",
  },
];

export default function Sidebar({ isOpen, onClose, onQuickPrompt }: SidebarProps) {
  const {
    newSession,
    sessionId,
    sessions,
    sessionsLoading,
    switchSession,
    removeSession,
    generatingSessionIds,
  } = useChat();

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [blindReviewOpen, setBlindReviewOpen] = useState(false);
  const [auditStatus, setAuditStatus] = useState<AuditVerifyResult | null>(null);

  useEffect(() => {
    getAuditStatus().then(setAuditStatus);
    const onAuditUpdated = () => {
      getAuditStatus().then(setAuditStatus);
    };
    window.addEventListener("audit-chain-updated", onAuditUpdated);
    return () => window.removeEventListener("audit-chain-updated", onAuditUpdated);
  }, [sessions.length]);

  return (
    <>
      <aside
        className={`h-screen bg-[#F8FAFC] dark:bg-[#0F141E] border-r border-slate-200 dark:border-white/[0.08] flex flex-col shrink-0 transition-all duration-300 ease-in-out ${
          isOpen ? "w-[268px] translate-x-0" : "w-0 -translate-x-full overflow-hidden border-r-0"
        }`}
      >
        {/* 品牌头 */}
        <div className="px-4 py-3.5 flex items-center justify-between min-w-[268px]">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-600 to-indigo-600 flex items-center justify-center shadow-sm shrink-0">
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                <path d="M8 13l2.5-2.5 2 2L16 9" />
              </svg>
            </div>
            <div className="flex flex-col">
              <h1 className="text-[14px] font-semibold tracking-tight text-slate-900 dark:text-slate-100 leading-tight">
                FinDraft AI
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                投研 · 合规草稿工作台
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="text-slate-400 hover:text-slate-700 dark:text-slate-500 dark:hover:text-slate-200 transition p-1.5 hover:bg-slate-200/60 dark:hover:bg-white/[0.06] rounded-lg"
            title="收起侧边栏"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
              <line x1="9" y1="3" x2="9" y2="21" />
            </svg>
          </button>
        </div>

        {/* 新建研究草稿 */}
        <div className="px-3 pb-3 min-w-[268px]">
          <button
            onClick={newSession}
            className="w-full flex items-center justify-center gap-1.5 text-[13px] font-medium bg-slate-900 hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500 text-white rounded-xl px-3 py-2.5 transition shadow-xs"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.3">
              <line x1="12" y1="5" x2="12" y2="19" />
              <line x1="5" y1="12" x2="19" y2="12" />
            </svg>
            新建研究草稿
          </button>
        </div>

        {/* 研究技能快捷模板 */}
        {onQuickPrompt && (
          <div className="px-3 pb-3 min-w-[268px]">
            <div className="text-[10.5px] font-semibold text-slate-400 dark:text-slate-500 uppercase tracking-wider px-2 mb-1.5">
              研究技能模板
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {SKILL_SHORTCUTS.map((sk) => (
                <button
                  key={sk.name}
                  type="button"
                  onClick={() => onQuickPrompt(sk.prompt)}
                  className="text-left px-2.5 py-2 rounded-lg border border-slate-200/80 dark:border-white/[0.07] bg-white dark:bg-[#131926] hover:border-blue-500/40 dark:hover:border-blue-400/40 transition group"
                >
                  <div className="text-[12px] font-medium text-slate-700 dark:text-slate-200 group-hover:text-blue-600 dark:group-hover:text-blue-400">
                    {sk.name}
                  </div>
                  <div className="text-[10px] text-slate-400 dark:text-slate-500 mt-0.5">
                    {sk.badge}
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="h-px bg-slate-200/80 dark:bg-white/[0.06] mx-3 min-w-[244px]" />

        {/* 历史草稿列表 */}
        <section className="flex-1 overflow-y-auto px-3 py-3 min-w-[268px]">
          <div className="text-[10.5px] font-semibold text-slate-400 dark:text-slate-500 uppercase tracking-wider mb-2 px-2">
            研究记录
          </div>

          {sessionsLoading && (
            <p className="text-xs text-slate-400 dark:text-slate-500 px-2">加载中…</p>
          )}
          {!sessionsLoading && sessions.length === 0 && (
            <p className="text-xs text-slate-400 dark:text-slate-500 px-2">暂无研究记录</p>
          )}

          <div className="space-y-1">
            {sessions.map((s) => {
              const isActive = sessionId === s.session_id;
              const isGenerating = generatingSessionIds.includes(s.session_id);

              return (
                <div
                  key={s.session_id}
                  onClick={() => switchSession(s.session_id)}
                  className={`group relative px-2.5 py-2 rounded-lg cursor-pointer transition-all ${
                    isActive
                      ? "bg-white dark:bg-[#161E2E] border border-slate-200 dark:border-white/[0.1] shadow-xs"
                      : "hover:bg-slate-200/50 dark:hover:bg-white/[0.04] border border-transparent"
                  }`}
                >
                  {isActive && (
                    <span className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r bg-blue-500" />
                  )}
                  <div className="flex items-start justify-between gap-2 pl-1">
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-1.5">
                        <p
                          className={`text-[13px] truncate font-medium ${
                            isActive
                              ? "text-slate-900 dark:text-slate-100"
                              : "text-slate-600 dark:text-slate-300"
                          }`}
                        >
                          {s.title}
                        </p>
                        {isGenerating && (
                          <span className="relative flex h-2 w-2 shrink-0">
                            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-blue-400 opacity-75" />
                            <span className="relative inline-flex rounded-full h-2 w-2 bg-blue-500" />
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] truncate mt-0.5 text-slate-400 dark:text-slate-500">
                        {s.preview}
                      </p>
                    </div>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        if (confirm("确定删除该研究记录？")) {
                          removeSession(s.session_id);
                        }
                      }}
                      className="opacity-0 group-hover:opacity-100 text-xs transition p-1 text-slate-400 hover:text-red-500"
                      title="删除记录"
                    >
                      ✕
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* 底部审计链状态与设置 */}
        <div className="px-3 py-2.5 border-t border-slate-200 dark:border-white/[0.08] min-w-[268px] flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400 tabular-nums min-w-0">
            <span
              className={`w-2 h-2 rounded-full shrink-0 ${
                auditStatus === null
                  ? "bg-slate-400"
                  : auditStatus.valid
                  ? "bg-emerald-500"
                  : "bg-red-500"
              }`}
            />
            <span className="truncate">
              {auditStatus === null
                ? "审计链待连接"
                : auditStatus.valid
                ? `审计链完整 (${auditStatus.total_records})`
                : "审计链异常"}
            </span>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            <button
              onClick={() => setBlindReviewOpen(true)}
              className="text-[11.5px] font-medium text-blue-600 hover:text-blue-700 dark:text-blue-400 dark:hover:text-blue-300 px-2 py-1 rounded-md hover:bg-blue-500/10 transition"
              title="打开双盲复核与校准台"
            >
              盲测台
            </button>

            <button
              onClick={() => setSettingsOpen(true)}
              className="flex items-center gap-1 text-[11.5px] font-medium text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100 px-2 py-1 rounded-md hover:bg-slate-200/60 dark:hover:bg-white/[0.06] transition"
              title="模型与路由设置"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
              </svg>
              设置
            </button>
          </div>
        </div>
      </aside>

      <BlindReviewModal open={blindReviewOpen} onClose={() => setBlindReviewOpen(false)} />
      <SettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </>
  );
}
