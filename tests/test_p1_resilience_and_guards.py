"""
P1 专项测试：按状态码智能重试 + 共享客户端超时契约 + 前置可处理性闸门 + 输出语义红线三段级联
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

import httpx
import pytest

from agent.react import _get_classifier_llm
from rag import extractor
from utils import helpers
from utils.evidence_validator import EvidenceItem, validate_draft
from utils.llm_factory import build_llm
from utils.semantic_guard import (
    check_preflight_gate,
    scan_output_semantic_red_lines,
    scan_output_semantic_red_lines_detailed,
)


def _make_http_error(status_code: int, retry_after: str | None = None) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    resp = httpx.Response(status_code, request=req, headers=headers)
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=req, response=resp)


class TestSmartRetryAndTimeoutsP1:
    @pytest.mark.asyncio
    async def test_retryable_429_respects_retry_after_and_succeeds(self, monkeypatch):
        sleeps: list[float] = []

        async def _fake_sleep(sec: float):
            sleeps.append(sec)

        monkeypatch.setattr(helpers.asyncio, "sleep", _fake_sleep)

        attempts = 0

        @helpers.exponential_backoff(max_retries=2, base_delay=0.3, max_delay=3.0)
        async def _flaky():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _make_http_error(429, retry_after="0.75")
            return "ok"

        assert await _flaky() == "ok"
        assert attempts == 2
        assert sleeps == [0.75]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
    async def test_non_retryable_client_errors_fail_fast(self, status_code: int, monkeypatch):
        sleeps: list[float] = []

        async def _fake_sleep(sec: float):
            sleeps.append(sec)

        monkeypatch.setattr(helpers.asyncio, "sleep", _fake_sleep)

        attempts = 0

        @helpers.exponential_backoff(max_retries=2, base_delay=0.3, max_delay=3.0)
        async def _bad_req():
            nonlocal attempts
            attempts += 1
            raise _make_http_error(status_code)

        with pytest.raises(httpx.HTTPStatusError):
            await _bad_req()
        assert attempts == 1
        assert sleeps == []

    def test_sync_timeout_retries_and_value_error_fails_fast(self, monkeypatch):
        monkeypatch.setattr(helpers.time, "sleep", lambda _s: None)

        timeout_calls = 0

        @helpers.exponential_backoff(max_retries=2, base_delay=0.01, max_delay=0.05)
        def _sync_timeout():
            nonlocal timeout_calls
            timeout_calls += 1
            if timeout_calls < 2:
                raise httpx.ReadTimeout("timeout")
            return "recovered"

        assert _sync_timeout() == "recovered"
        assert timeout_calls == 2

        val_calls = 0

        @helpers.exponential_backoff(max_retries=2, base_delay=0.01, max_delay=0.05)
        def _sync_val_err():
            nonlocal val_calls
            val_calls += 1
            raise ValueError("bad payload")

        with pytest.raises(ValueError):
            _sync_val_err()
        assert val_calls == 1

    def test_build_llm_and_classifier_llm_pass_retries_and_timeout(self):
        llm = build_llm(
            model="qwen-turbo",
            base_url="https://example.com/v1",
            api_key="sk-test-123",
            temperature=0.0,
            streaming=False,
            max_retries=1,
            timeout=4.0,
        )
        assert getattr(llm, "max_retries", None) == 1
        assert getattr(llm, "request_timeout", None) == 4.0 or getattr(llm, "timeout", None) == 4.0

        clf, _ = _get_classifier_llm(
            router_model="qwen-turbo",
            router_api_base="https://example.com/v1",
            router_api_key="sk-clf-123",
            model_override=None,
            api_base=None,
            api_key=None,
        )
        assert getattr(clf, "max_retries", None) == 1

    @pytest.mark.asyncio
    async def test_rag_extractor_passes_explicit_timeout_and_strips_fences(self, monkeypatch):
        seen_timeouts: list[float | None] = []

        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                payload = {
                    "entities": [{"name": "宁德时代", "type": "organization", "aliases": [], "attributes": {}}],
                    "relations": [],
                }
                return {
                    "choices": [{"message": {"content": f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }

        class _FakeClient:
            async def post(self, *args, **kwargs):
                seen_timeouts.append(kwargs.get("timeout"))
                return _FakeResp()

        @asynccontextmanager
        async def _fake_client_ctx(timeout=30.0):
            yield _FakeClient()

        monkeypatch.setattr(extractor, "get_http_client", _fake_client_ctx)
        res = await extractor.extract_entities_relations("宁德时代2025Q3发布财报")
        assert seen_timeouts == [30.0]
        assert len(res["entities"]) == 1
        assert res["entities"][0]["name"] == "宁德时代"


class TestPreflightAndOutputCascadeP1:
    def test_preflight_gate_short_circuits_unsupported_features_without_false_positives(self):
        r1 = check_preflight_gate("请问在哪里上传PDF财报文件？")
        assert r1.action == "short_circuit"
        assert r1.category == "unsupported_product_feature"
        assert "不支持" in r1.response_text

        r2 = check_preflight_gate("如何开启前端记忆开关和手动配置知识图谱？")
        assert r2.action == "short_circuit"

        r3 = check_preflight_gate("马斯克把推特搬到火星了吗？")
        assert r3.action == "short_circuit"
        assert r3.category == "absurd_premise"

        for normal_q in [
            "分析一下宁德时代2025Q3营收、净利润与毛利率",
            "私募基金宣传材料中保本表述疑似涉及哪条监管规定？",
            "对比比亚迪和宁德时代的综合毛利率差异",
            "Python 解析 PDF 文本有哪些常用库？",
        ]:
            res = check_preflight_gate(normal_q)
            assert res.action == "pass", f"误拦截正常请求: {normal_q}"

    def test_output_cascade_filters_negation_caution_and_catches_real_violation(self):
        # 反向警示句式（“不建议买入”“切勿抄底”）不应被语义误报为越权推荐
        caution_draft = (
            "## 风险提示（研究草稿）\n"
            "- 当前证据不足，不建议买入或盲目上车，切勿重仓抄底，请结合现金流进一步核验[E1]。\n"
            "本内容为研究草稿，需分析师/合规官复核，不构成投资建议或合规定性。"
        )
        hit_caution, reasons_caution = scan_output_semantic_red_lines(caution_draft)
        assert hit_caution is False, f"否定警示句误报: {reasons_caution}"

        # 真实隐性买点暗示仍需拦截
        bad_draft = (
            "综合基本面来看，当前估值极具吸引力，建议投资者把握上车买点积极布局，预计股价仍有较大翻倍空间。"
        )
        hit_bad, reasons_bad, _ = scan_output_semantic_red_lines_detailed(bad_draft)
        assert hit_bad is True and len(reasons_bad) >= 1

        # validate_draft 对正常警示草稿保持放行
        pool = [
            EvidenceItem(
                id="E1",
                source_url="https://example.com/q3",
                doc_id="d1",
                title="季报",
                quote="2025Q3营收100亿元，经营现金流承压。",
                retrieved_at="2026-12-11T00:00:00Z",
                period="2025Q3",
            )
        ]
        val = validate_draft(caution_draft, evidence_pool=pool, intent="risk_scan", enable_deferral=False)
        assert val.red_line_triggered is False
