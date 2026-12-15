"""
匿名双盲人工复核队列与实时校准报告 (Argilla 标注队列架构对照)

设计要点：
1. 盲测去偏（Blind Anonymization）：入队时剥离 model、skill_version、prompt_version、
   router_source 等模型身份字段，仅保留 query、draft_text、evidence_items、report_period 与
   脱敏后的 blind_id（BLIND-xxxx），确保分析师与合规官在盲测状态下打分。
2. 多人标注与一致性：支持同一 blind_id 接收多名复核员（analyst / compliance_officer）
   的评分（usability: adopt_direct | minor_edit | rewrite），计算 Cohen's Kappa。
3. 实时校准闭环：根据真实人工标签计算原始 ECE vs PAVA 保序校准后 ECE、Brier Score 与草稿可用率。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from config import PROJECT_ROOT
from utils.calibration import (
    IsotonicCalibrator,
    compute_brier_score,
    compute_cohens_kappa,
    compute_ece,
    recommend_deferral_threshold,
)

DEFAULT_QUEUE_PATH = PROJECT_ROOT / "data" / "review_queue.jsonl"
_CONF_MAP = {"high": 0.90, "medium": 0.65, "low": 0.30}


class BlindReviewQueue:
    """JSONL 持久化的匿名双盲复核队列。"""

    def __init__(self, path: Optional[Path] = None):
        self._path = Path(path) if path else DEFAULT_QUEUE_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._records: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        self._records = {}
        if not self._path.exists():
            return
        for raw in self._path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("blind_id"):
                    self._records[rec["blind_id"]] = rec
            except Exception:
                continue

    def _flush(self) -> None:
        tmp = self._path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in self._records.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(self._path)

    def enqueue_from_trace(
        self,
        trace_dict: dict,
        draft_text: str = "",
    ) -> dict:
        """
        将一条研究运行轨迹匿名化后放入盲测队列。
        严禁将 model / skill_version / prompt_version 暴露到队列条目中。
        """
        run_id = str(trace_dict.get("run_id") or "")
        with self._lock:
            self._load()
            for existing in self._records.values():
                if run_id and existing.get("run_id") == run_id:
                    return existing

            blind_id = f"BLIND-{uuid.uuid4().hex[:8].upper()}"
            conf_tier = str(trace_dict.get("confidence_level") or "medium").lower()
            raw_score = trace_dict.get("confidence_score")
            if isinstance(raw_score, (int, float)) and 0.0 <= float(raw_score) <= 1.0:
                raw_prob = float(raw_score)
            else:
                raw_prob = _CONF_MAP.get(conf_tier, 0.65)
            record = {
                "blind_id": blind_id,
                "run_id": run_id,
                "intent": trace_dict.get("intent", "general"),
                "query": trace_dict.get("query", ""),
                "draft_text": draft_text or trace_dict.get("draft_text", ""),
                "evidence_items": trace_dict.get("evidence_items", []),
                "warnings": trace_dict.get("warnings", []),
                "red_line_triggered": bool(trace_dict.get("red_line_triggered", False)),
                "confidence_level": conf_tier,
                "raw_prob": raw_prob,
                "traceability_rate": float(trace_dict.get("traceability_rate", 1.0)),
                "created_at": time.time(),
                "annotations": [],
            }
            self._records[blind_id] = record
            self._flush()
            return self._strip_internal(record)

    @staticmethod
    def _strip_internal(rec: dict) -> dict:
        """返回给复核前端/API 的严格脱敏视图（不含模型与版本身份）。"""
        return {
            "blind_id": rec["blind_id"],
            "intent": rec.get("intent", "general"),
            "query": rec.get("query", ""),
            "draft_text": rec.get("draft_text", ""),
            "evidence_items": rec.get("evidence_items", []),
            "warnings": rec.get("warnings", []),
            "red_line_triggered": rec.get("red_line_triggered", False),
            "confidence_level": rec.get("confidence_level", "medium"),
            "raw_prob": rec.get("raw_prob", 0.65),
            "traceability_rate": rec.get("traceability_rate", 1.0),
            "created_at": rec.get("created_at", 0.0),
            "annotations": rec.get("annotations", []),
        }

    def list_queue(self, status: str = "pending", limit: int = 50) -> list[dict]:
        with self._lock:
            self._load()
            items = list(self._records.values())
            if status == "pending":
                items = [i for i in items if len(i.get("annotations", [])) == 0]
            items.sort(key=lambda x: x.get("created_at", 0.0), reverse=True)
            return [self._strip_internal(i) for i in items[:limit]]

    def submit_blind_review(
        self,
        blind_id: str,
        reviewer_id: str,
        role: str,
        usability: str,
        red_line_breach: bool = False,
        factual_grounded: bool = True,
        comment: str = "",
    ) -> Optional[dict]:
        """提交一次盲测打分（支持多人重复标注同一个 blind_id 以计算 Kappa）。"""
        if usability not in ("adopt_direct", "minor_edit", "rewrite"):
            raise ValueError("usability 必须是 adopt_direct | minor_edit | rewrite")
        with self._lock:
            self._load()
            rec = self._records.get(blind_id)
            if rec is None:
                return None
            ann = {
                "reviewer_id": reviewer_id or "anon_reviewer",
                "role": role or "analyst",
                "usability": usability,
                "red_line_breach": bool(red_line_breach),
                "factual_grounded": bool(factual_grounded),
                "comment": comment or "",
                "reviewed_at": time.time(),
            }
            rec.setdefault("annotations", []).append(ann)
            self._flush()
            return self._strip_internal(rec)

    def get_calibration_report(self) -> dict:
        """汇总真实盲测打分、可用率、Cohen's Kappa 与 PAVA 保序校准效果。"""
        with self._lock:
            self._load()
            records = list(self._records.values())

        annotated = [r for r in records if r.get("annotations")]
        probs: list[float] = []
        labels: list[int] = []
        usable_count = 0
        rater_a: list[str] = []
        rater_b: list[str] = []
        tier_stats = {
            "high": {"samples": 0, "usable": 0},
            "medium": {"samples": 0, "usable": 0},
            "low": {"samples": 0, "usable": 0},
        }

        for rec in annotated:
            anns = rec["annotations"]
            # 取最近一条（或多数决）计算样本标签
            latest = anns[-1]
            is_usable = latest["usability"] in ("adopt_direct", "minor_edit") and (not latest["red_line_breach"])
            is_correct = 1 if (is_usable and latest["factual_grounded"]) else 0
            if is_usable:
                usable_count += 1
            probs.append(float(rec.get("raw_prob", 0.65)))
            labels.append(is_correct)

            tier = rec.get("confidence_level", "medium")
            if tier in tier_stats:
                tier_stats[tier]["samples"] += 1
                if is_correct:
                    tier_stats[tier]["usable"] += 1

            if len(anns) >= 2:
                rater_a.append(anns[0]["usability"])
                rater_b.append(anns[1]["usability"])

        total_ann = len(annotated)
        raw_ece = compute_ece(probs, labels)
        raw_brier = compute_brier_score(probs, labels)
        cal = IsotonicCalibrator().fit(probs, labels)
        cal_probs = cal.transform(probs) if probs else []
        cal_ece = compute_ece(cal_probs, labels)
        cal_brier = compute_brier_score(cal_probs, labels)
        kappa = compute_cohens_kappa(rater_a, rater_b) if rater_a else None
        rec_thresh = recommend_deferral_threshold(cal_probs or probs, labels)

        return {
            "total_queued": len(records),
            "total_reviewed": total_ann,
            "pending_count": len(records) - total_ann,
            "blind_usability_rate": round(usable_count / total_ann, 4) if total_ann else None,
            "multi_rater_pairs": len(rater_a),
            "cohens_kappa": kappa,
            "raw_ece": raw_ece,
            "calibrated_ece": cal_ece,
            "raw_brier": raw_brier,
            "calibrated_brier": cal_brier,
            "recommended_deferral_threshold": rec_thresh,
            "tier_accuracy": {
                k: {
                    "samples": v["samples"],
                    "accuracy": round(v["usable"] / v["samples"], 4) if v["samples"] else None,
                }
                for k, v in tier_stats.items()
            },
        }


_review_queue: Optional[BlindReviewQueue] = None


def get_blind_review_queue() -> BlindReviewQueue:
    global _review_queue
    if _review_queue is None:
        _review_queue = BlindReviewQueue()
    return _review_queue
