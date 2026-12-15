"""
P0 专项测试：独立判断层 + 意图路由改造 + 去“模型自报”置信度校准闸门与后置事实核验
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from agent.react import ReactAgent, _INTENT_CACHE, _resolve_intent_detailed
from config import get_agent_config
from utils import judgment
from utils.calibration import IsotonicCalibrator
from utils.evidence_validator import (
    EvidenceItem,
    reset_online_calibrator_cache,
    validate_draft,
)


class TestJudgmentLayer:
    def test_batch_budget_and_splitting(self):
        ok, total = judgment.check_batch_budget(10, 8, max_pairs=120)
        assert ok is True and total == 80

        over, total2 = judgment.check_batch_budget(20, 16, max_pairs=120)
        assert over is False and total2 == 320

        batches = judgment.batch_items(list(range(20)), num_candidates=16, max_pairs=120)
        assert sum(len(b) for b in batches) == 20
        assert all(len(b) * 16 <= 120 for b in batches)

    def test_choose_sync_double_gate_and_abstention(self, monkeypatch):
        # 模拟相似度过低或差距过小时，即使未报错也必须诚实退回兜底项
        cands = {"alpha": ["苹果公司财报"], "beta": ["汽车销量"]}
        monkeypatch.setattr(
            judgment,
            "encode_texts",
            lambda texts, normalize=True: [[1.0, 0.0]] * len(texts),
        )
        judgment.reset_judgment_cache()
        res = judgment.choose_sync("模糊输入", cands, fallback_label="uncertain", threshold=0.60)
        assert res.abstained is True
        assert res.accepted is False
        assert res.choice == "uncertain"

    @pytest.mark.asyncio
    async def test_llm_fallback_never_forges_confidence_and_enforces_whitelist(self, monkeypatch):
        cands = {"equity_snapshot": ["财报快照"], "comparison": ["对比分析"]}
        # 使本地 BGE 判别不可用，触发 LLM 回落
        monkeypatch.setattr(judgment, "encode_texts", lambda texts, normalize=True: None)
        judgment.reset_judgment_cache()

        async def _bad_llm(_q: str):
            return "fabricated_intent", "llm:mock"

        res_bad = await judgment.choose("随便问问", cands, fallback_label="uncertain", llm_fallback=_bad_llm)
        assert res_bad.choice == "uncertain"
        assert res_bad.accepted is False
        assert res_bad.confidence is None

        async def _good_llm(_q: str):
            return "comparison", "llm:mock"

        res_good = await judgment.choose("对比两家", cands, fallback_label="uncertain", llm_fallback=_good_llm)
        assert res_good.choice == "comparison"
        assert res_good.accepted is True
        assert res_good.confidence is None  # 绝不伪造置信度

    @pytest.mark.asyncio
    async def test_jev_api_retry_policy_and_confidence_gate(self, monkeypatch):
        cfg = get_agent_config()
        orig_enabled = cfg.judgment_enabled
        orig_url = cfg.judgment_api_url
        orig_retries = cfg.interactive_max_retries
        orig_base = cfg.interactive_base_delay
        try:
            cfg.judgment_enabled = True
            cfg.judgment_api_url = "http://jev.internal"
            cfg.interactive_max_retries = 2
            cfg.interactive_base_delay = 0.01

            calls: list[int] = []

            class _FakeResp:
                def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None):
                    self.status_code = status_code
                    self._payload = payload or {}
                    self.headers = headers or {}

                def json(self):
                    return self._payload

                def raise_for_status(self):
                    if self.status_code >= 400:
                        req = httpx.Request("POST", "http://jev.internal/v1/systemone")
                        raise httpx.HTTPStatusError("err", request=req, response=httpx.Response(self.status_code, request=req))

            # 1) 401 绝不重试，直接快速失败并回落
            calls.clear()

            class _Client401:
                async def post(self, *args, **kwargs):
                    calls.append(1)
                    assert "timeout" in kwargs
                    return _FakeResp(401)

            @asynccontextmanager
            async def _fake_ctx_401(timeout=30.0):
                yield _Client401()

            monkeypatch.setattr(judgment, "get_http_client", _fake_ctx_401)
            res_401 = await judgment._call_jev_choice_api("q", ["a", "b"], fallback_label="uncertain", threshold=0.6)
            assert len(calls) == 1
            assert res_401 is not None and res_401.abstained is True

            # 2) 429 重试后成功，且低置信度被代码硬闸门拦截
            calls.clear()

            class _Client429ThenLowConf:
                async def post(self, *args, **kwargs):
                    calls.append(1)
                    if len(calls) == 1:
                        return _FakeResp(429, headers={"Retry-After": "0.01"})
                    return _FakeResp(200, {"choice": "a", "confidence": 0.42})

            @asynccontextmanager
            async def _fake_ctx_429(timeout=30.0):
                yield _Client429ThenLowConf()

            monkeypatch.setattr(judgment, "get_http_client", _fake_ctx_429)
            res_gate = await judgment._call_jev_choice_api("q", ["a", "b"], fallback_label="uncertain", threshold=0.6)
            assert len(calls) == 2
            assert res_gate is not None
            assert res_gate.choice == "uncertain"
            assert res_gate.accepted is False
            assert res_gate.abstained is True
        finally:
            cfg.judgment_enabled = orig_enabled
            cfg.judgment_api_url = orig_url
            cfg.interactive_max_retries = orig_retries
            cfg.interactive_base_delay = orig_base


class TestIntentRouterP0:
    @pytest.mark.asyncio
    async def test_low_confidence_routes_to_uncertain_with_safe_toolset(self, monkeypatch):
        _INTENT_CACHE.clear()
        # 模拟无法匹配规则且判断层/LLM均弃权（不含任何规则关键词）
        monkeypatch.setattr("agent.react.judgment_choose", self._abstain_choose)
        res = await _resolve_intent_detailed("请问这个事项下一步该如何跟进处理")
        assert res.intent == "uncertain"
        assert res.abstained is True

        agent = ReactAgent()
        tools = {t.name for t in agent._filter_tools_by_intent("uncertain", [], True)}
        assert {"search", "knowledge_search", "calculator", "current_time", "load_skill"}.issubset(tools)

    def test_classifier_token_whitelist_parser(self):
        from agent.react import _parse_classifier_token

        assert _parse_classifier_token("类别：equity_snapshot。") == "equity_snapshot"
        assert _parse_classifier_token("  comparison\n") == "comparison"
        assert _parse_classifier_token("totally_fabricated_label") == "uncertain"
        assert _parse_classifier_token("") == "uncertain"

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


class TestValidatorCalibrationAndClaimsP0:
    def test_llm_self_reported_high_overridden_by_code_gate_and_period_mismatch(self):
        reset_online_calibrator_cache()
        pool = [
            EvidenceItem(
                id="E1",
                source_url="https://example.com/2024q3",
                doc_id="d_2024q3",
                title="2024Q3季报",
                quote="2024Q3营收922亿元。",
                retrieved_at="2026-12-11T00:00:00Z",
                period="2024Q3",
            )
        ]
        # 模型自报 [置信度: high]，但草稿把 2024Q3 偷换成了 2025Q3
        draft = (
            "## 公司快照\n[置信度: high]\n"
            "- 2025Q3营收922亿元[E1]。\n"
        )
        res = validate_draft(draft, evidence_pool=pool, intent="equity_snapshot")
        assert res.llm_self_reported_confidence == "high"
        assert len(res.period_mismatches) == 1
        assert res.confidence_level == "low"
        assert res.confidence_score < 0.65

    def test_isotonic_calibrator_drives_deferral_threshold(self):
        reset_online_calibrator_cache()
        pool = [
            EvidenceItem(
                id="E1",
                source_url="https://example.com/2024q3",
                doc_id="d1",
                title="2024Q3季报",
                quote="2024Q3营收922亿元，净利润100亿元。",
                retrieved_at="2026-12-11T00:00:00Z",
                period="2024Q3",
            )
        ]
        # 训练一个保序校准器：将中等以下原始分数校准到 0.35，触发 0.50 硬阈值拒答
        cal = IsotonicCalibrator().fit(
            [0.2, 0.3, 0.7, 0.9],
            [0, 0, 0, 1],
        )
        draft = (
            "## 公司快照\n[置信度: high]\n"
            "- 2025Q3营收922亿元[E1]。\n"
        )
        res = validate_draft(
            draft,
            evidence_pool=pool,
            intent="equity_snapshot",
            calibrator=cal,
            deferral_confidence_threshold=0.50,
            enable_deferral=True,
        )
        assert res.calibrated_confidence <= 0.35
        assert res.deferred is True
        assert "校准后置信度" in res.deferral_reason
