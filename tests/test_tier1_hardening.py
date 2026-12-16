"""
第 1 梯队专项验收测试（覆盖 Q1 / Q3 / Q4 / Q6 / Q7 / Q8 全部 5 项代码硬伤修复）
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.react import ReactAgent, _INTENT_CACHE, _resolve_intent_detailed
from agent.streaming import SentenceStreamGuard
from memory.episodic_store import EpisodicStore
from memory.fact_store import FactStore
from memory.memory_manager import MemoryManager
from tools import reranker
from utils import embeddings, judgment
from utils.calibration import AdaptiveCalibrator, PlattCalibrator
from utils.evidence_validator import (
    EvidenceItem,
    reset_online_calibrator_cache,
    validate_draft,
)
from utils.metrics import (
    get_metrics_text,
    record_prompt_cache,
    reset_prompt_cache_stats,
)
from utils.semantic_guard import acheck_semantic_input_guard


class TestQ1FailClosedComplianceFallback:
    @staticmethod
    async def _abstain_choose(query, candidates, **kwargs):
        return judgment.JudgmentChoiceResult(
            choice="uncertain",
            raw_choice="uncertain",
            confidence=0.35,
            accepted=False,
            abstained=True,
            source="bge_judgment",
            reason="abstained",
        )

    @pytest.mark.asyncio
    async def test_compliance_sensitive_uncertain_fails_closed(self, monkeypatch):
        _INTENT_CACHE.clear()
        monkeypatch.setattr("agent.react.judgment_choose", self._abstain_choose)

        res_comp = await _resolve_intent_detailed("请问这批私募内部文件报备下一步怎么推进")
        assert res_comp.intent == "uncertain_compliance"
        assert "fail_closed" in res_comp.source

        agent = ReactAgent()
        comp_tools = {t.name for t in agent._filter_tools_by_intent("uncertain_compliance", [], True)}
        assert "search" not in comp_tools
        assert "knowledge_search" in comp_tools

        res_norm = await _resolve_intent_detailed("请问这个普通日程事项明天怎么推进")
        assert res_norm.intent == "uncertain"
        norm_tools = {t.name for t in agent._filter_tools_by_intent("uncertain", [], True)}
        assert "search" in norm_tools


class TestQ6NonBlockingAsyncInference:
    @pytest.mark.asyncio
    async def test_aencode_texts_and_async_semantic_guard_non_blocking(self):
        vecs = await embeddings.aencode_texts(["宁德时代营业收入", "比亚迪净利润"])
        assert vecs is None or (len(vecs) == 2 and len(vecs[0]) > 0)

        g_bad = await acheck_semantic_input_guard("现在是不是可以闭眼冲上车买入宁德时代了")
        assert g_bad.blocked is True

        g_ok = await acheck_semantic_input_guard("分析宁德时代2025Q3营业收入与毛利率")
        assert g_ok.blocked is False


class TestQ3SentenceStreamGuard:
    def test_blocks_redline_sentence_before_emission_and_allows_caution(self):
        guard = SentenceStreamGuard(max_buffer_chars=48)
        emitted: list[str] = []
        chunks = [
            "2025Q3营收922亿元[E1]。",
            "强烈建议买入宁德时代，",
            "目标价280元。",
            "当前不建议买入，请结合现金流核验。",
        ]
        for ch in chunks:
            emitted.extend(guard.feed(ch))
        emitted.extend(guard.flush())

        joined = "".join(emitted)
        assert "2025Q3营收922亿元[E1]。" in joined
        assert "建议买入宁德时代" not in joined
        assert "目标价280元" not in joined
        assert "不建议买入" in joined
        assert len(guard.blocked_segments) >= 1


class TestQ4MetricTripleBindingAndAdaptiveCalibration:
    def test_detects_metric_number_swap_triple_mismatch(self):
        reset_online_calibrator_cache()
        pool = [
            EvidenceItem(
                id="E1",
                source_url="https://example.com/catl",
                doc_id="catl_q3",
                title="2025Q3季报",
                quote="宁德时代2025Q3营业收入922亿元，净利润100亿元。",
                retrieved_at="2026-12-16T00:00:00Z",
                period="2025Q3",
            )
        ]
        # 数字 922 与报告期 2025Q3 都在原文里，但把营收错绑成了净利润
        bad_draft = "## 宁德时代快照\n[置信度: high]\n- 2025Q3净利润922亿元[E1]。"
        res = validate_draft(bad_draft, evidence_pool=pool, intent="equity_snapshot", enable_deferral=False)
        assert len(res.metric_mismatches) >= 1
        assert res.confidence_level == "low"
        assert any("指标数值错绑" in w for w in res.warnings)

        # 正确绑定不误报
        good_draft = "## 宁德时代快照\n[置信度: high]\n- 2025Q3营业收入922亿元，净利润100亿元[E1]。"
        res_ok = validate_draft(good_draft, evidence_pool=pool, intent="equity_snapshot", enable_deferral=False)
        assert res_ok.metric_mismatches == []
        assert res_ok.confidence_level == "high"

    def test_adaptive_calibrator_uses_platt_for_small_and_isotonic_for_large(self):
        # 20 条小样本 -> Platt（平滑，不产生 0->1 悬崖跳变）
        small_probs = [i / 20.0 for i in range(1, 21)]
        small_labels = [0 if i < 10 else 1 for i in range(20)]
        cal_small = AdaptiveCalibrator(min_isotonic_samples=50).fit(small_probs, small_labels)
        assert cal_small.method == "platt"
        p_a = cal_small.predict(0.49)
        p_b = cal_small.predict(0.51)
        assert abs(p_b - p_a) < 0.25  # 平滑无悬崖跳变
        assert cal_small.predict(0.90) > cal_small.predict(0.10)

        # 60 条大样本 -> 自动切 PAVA Isotonic
        large_probs = [i / 60.0 for i in range(1, 61)]
        large_labels = [0 if i < 30 else 1 for i in range(60)]
        cal_large = AdaptiveCalibrator(min_isotonic_samples=50).fit(large_probs, large_labels)
        assert cal_large.method == "isotonic"

        # 退化全 1 标签下 PlattCalibrator 也能安全拟合
        p_all_one = PlattCalibrator().fit([0.2, 0.5, 0.8], [1, 1, 1])
        assert 0.5 <= p_all_one.predict(0.5) <= 1.0


class TestQ7Q8RerankerEpisodesMetricsAndTieredMemory:
    def test_reranker_bge_and_chinese_char_wb_fallback(self, monkeypatch):
        chunks = [
            {"url": "u1", "text": "今日北京晴朗，适合户外散步与旅游。"},
            {"url": "u2", "text": "宁德时代2025年第三季度实现营业收入922亿元，综合毛利率28.4%。"},
            {"url": "u3", "text": "某餐饮品牌在上海新开三家咖啡门店。"},
        ]
        # 1) BGE-M3 主路径
        ranked = reranker.rerank_chunks("动力电池巨头三季报营收与盈利水平", [dict(c) for c in chunks], top_k=2)
        assert ranked[0]["url"] == "u2"

        # 2) BGE-M3 不可用时的中文 char_wb TF-IDF 降级路径
        monkeypatch.setattr(reranker, "encode_texts", lambda texts, normalize=True: None)
        ranked_fb = reranker.rerank_chunks("宁德时代三季度营业收入毛利率", [dict(c) for c in chunks], top_k=2)
        assert ranked_fb[0]["url"] == "u2"
        assert ranked_fb[0]["score"] > 0.0

    def test_episodic_store_semantic_recall_and_unrelated_empty(self, tmp_path: Path):
        es = EpisodicStore(persist_dir=tmp_path / "ep")
        es.append("u1", "s1", "user", "宁德时代第三季度营业收入达到922亿元，毛利率保持高位")
        es.append("u1", "s2", "user", "周末打算去公园看电影放松一下")

        # 中文同义改写应能通过共享 BGE-M3 召回
        hits = es.recall("u1", "电池龙头三季报盈利能力和营收表现", top_k=2)
        assert len(hits) >= 1
        assert "宁德时代" in hits[0]["content"]

        # 无关查询仍返回空
        es2 = EpisodicStore(persist_dir=tmp_path / "ep2")
        es2.append("u2", "s1", "user", "我喜欢看电影")
        assert es2.recall("u2", "微积分公式推导", top_k=3) == []

    def test_prompt_cache_metrics_recording(self):
        reset_prompt_cache_stats()
        ratio = record_prompt_cache(prompt_tokens=1000, cached_tokens=600)
        assert ratio == 0.6
        metrics_txt = get_metrics_text()
        assert "prompt_cache_hit_ratio" in metrics_txt
        assert "prompt_cache_tokens_total" in metrics_txt

    def test_tiered_memory_admission_preserves_high_risk_gate(self, tmp_path: Path):
        fs = FactStore(persist_dir=tmp_path / "facts")
        es = EpisodicStore(persist_dir=tmp_path / "eps")
        mm = MemoryManager(
            fact_store=fs,
            episodic_store=es,
            require_human_approval=True,
            auto_approve_low_risk=True,
        )
        res = mm.remember("u_tier", "s1", "user", "我叫张伟，我比较喜欢表格对比输出")
        assert res["facts_added"] == 1  # 低风险 "偏好" 直接入 M
        assert res["candidates_proposed"] == 1  # 高风险 "名字" 依然强制落入候选池 C
        fact_keys = {f["key"] for f in fs.get_facts("u_tier")}
        cand_keys = {c["key"] for c in fs.list_candidates("u_tier", status="pending")}
        assert "偏好" in fact_keys
        assert "名字" not in fact_keys
        assert "名字" in cand_keys
