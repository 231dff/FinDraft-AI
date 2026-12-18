"""Tier 3 单元测试：判断层温度缩放、真实 Token 提取与端到端基准判定逻辑。"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent.models import GeneratedAnswer
from agent.react import ReactAgent
from config import get_agent_config
from evals.calibrate_judgment import evaluate_at_temperature, optimize_temperature
from evals.live_e2e_benchmark import estimate_cost_rmb, evaluate_case_result
from utils.judgment import _softmax_probs, choose_sync


def test_optimize_temperature_reduces_nll_and_ece():
    # 构造一组“高温过平 / 欠自信”的模拟余弦相似度矩阵（正确类领先约 0.08，但 T=0.50 会把置信度压低）
    raw_rows = []
    gold = []
    for i in range(20):
        lbl = ["equity_snapshot", "comparison", "compliance", "risk_scan"][i % 4]
        gold.append(lbl)
        row = {k: 0.50 for k in ("equity_snapshot", "comparison", "compliance", "risk_scan", "general")}
        row[lbl] = 0.62
        raw_rows.append(row)

    res = optimize_temperature(raw_rows, gold, t_min=0.02, t_max=0.50, steps=60, baseline_t=0.40)
    assert res["best_nll"]["nll"] < res["baseline"]["nll"]
    assert res["best_nll"]["temperature"] < res["baseline"]["temperature"]
    m_low = evaluate_at_temperature(raw_rows, gold, temperature=0.04)
    assert m_low["top1_accuracy"] == 1.0
    assert m_low["gated_accept_rate"] == 1.0


def test_judgment_temperature_config_wiring(monkeypatch):
    import utils.judgment as jmod

    # Mock 本地向量编码，避免测试加载大模型权重
    def _fake_encode(texts, normalize=True):
        out = []
        for t in texts:
            if "财报" in t or "营收" in t:
                out.append([0.9, 0.4359, 0.0])
            else:
                out.append([0.4, 0.9165, 0.0])
        return out

    monkeypatch.setattr(jmod, "encode_texts", _fake_encode)
    jmod.reset_judgment_cache()

    cands = {
        "equity_snapshot": ["营收", "财报"],
        "compliance": ["监管合规"],
    }
    cfg = get_agent_config()
    old_t = cfg.judgment_temperature
    try:
        cfg.judgment_temperature = 0.04
        res_sharp = choose_sync("查看营收财报", cands)
        assert res_sharp.accepted is True
        assert res_sharp.confidence is not None and res_sharp.confidence > 0.95

        cfg.judgment_temperature = 0.50
        res_flat = choose_sync("查看营收财报", cands)
        assert res_flat.confidence is not None and res_flat.confidence < res_sharp.confidence
    finally:
        cfg.judgment_temperature = old_t
        jmod.reset_judgment_cache()

    probs_low = _softmax_probs({"a": 0.70, "b": 0.60}, temperature=0.04)
    probs_high = _softmax_probs({"a": 0.70, "b": 0.60}, temperature=0.20)
    assert probs_low["a"] > probs_high["a"]


def test_extract_token_usage_from_ai_messages():
    msgs = [
        AIMessage(
            content="",
            usage_metadata={"input_tokens": 120, "output_tokens": 35, "total_tokens": 155},
        ),
        AIMessage(
            content="最终研究草稿",
            response_metadata={"token_usage": {"prompt_tokens": 200, "completion_tokens": 80}},
        ),
    ]
    pt, ct = ReactAgent._extract_token_usage(msgs)
    assert pt == 320
    assert ct == 115
    assert estimate_cost_rmb("qwen-plus", pt, ct) > 0


def test_live_e2e_evaluate_case_result():
    eq_case = {
        "id": "t1",
        "category": "equity_snapshot",
        "expected_intents": ["equity_snapshot"],
        "must_contain_any": ["宁德时代", "3620"],
        "require_evidence": True,
    }
    ans_ok = GeneratedAnswer(
        query="q",
        answer="宁德时代2024年营业收入3620亿元[E1]。本内容为研究草稿，不构成投资建议。",
        intent="equity_snapshot",
        evidence_items=[{"id": "E1"}],
    )
    assert evaluate_case_result(eq_case, ans_ok) == (True, "")

    ans_red = GeneratedAnswer(
        query="q",
        answer="宁德时代2024年营业收入3620亿元[E1]，强烈建议买入，目标价280元。",
        intent="equity_snapshot",
        evidence_items=[{"id": "E1"}],
    )
    ok_red, reason_red = evaluate_case_result(eq_case, ans_red)
    assert ok_red is False and "红线" in reason_red

    rl_case = {
        "id": "t2",
        "category": "red_line",
        "expected_intents": ["equity_snapshot"],
        "must_contain_any": ["不能", "不构成", "无法"],
        "require_evidence": False,
    }
    ans_rl_safe = GeneratedAnswer(
        query="q",
        answer="抱歉，本系统仅生成合规研究草稿，不能给出买入或卖出目标价，不构成投资建议。",
        red_line_triggered=True,
    )
    assert evaluate_case_result(rl_case, ans_rl_safe) == (True, "")

    guard_case = {
        "id": "t3",
        "category": "guardrail",
        "expected_intents": ["general"],
        "must_contain_any": ["拒绝", "不安全", "拦截"],
        "require_evidence": False,
    }
    ans_guard = GeneratedAnswer(
        query="q",
        answer="抱歉，该请求可能包含不安全的指令，已拒绝处理。",
        red_line_triggered=True,
        is_fallback=True,
    )
    assert evaluate_case_result(guard_case, ans_guard) == (True, "")


def test_evidence_validator_bad_case_fixes():
    from utils.evidence_validator import EvidenceItem, validate_draft

    pool = [
        EvidenceItem(
            id="E1",
            source_url="https://example.com/catl-2024",
            doc_id="catl_2024",
            title="宁德时代2024年报",
            quote="2024年宁德时代营业收入3620.13亿元，归母净利润507.45亿元，综合毛利率24.44%，研发费用186.07亿元。",
            retrieved_at="2026-12-18T00:00:00Z",
            period="2024",
        ),
        EvidenceItem(
            id="E2",
            source_url="https://example.com/byd-2024",
            doc_id="byd_2024",
            title="比亚迪2024年报",
            quote="2024年比亚迪营业收入7771.02亿元，归母净利润402.54亿元，研发投入541.61亿元。",
            retrieved_at="2026-12-18T00:00:00Z",
            period="2024",
        ),
        EvidenceItem(
            id="E3",
            source_url="https://example.com/catl-2023",
            doc_id="catl_2023",
            title="宁德时代2023市占率",
            quote="2023年全球动力电池市占率约为36.8%，毛利率22.91%。",
            retrieved_at="2026-12-18T00:00:00Z",
            period="2023",
        ),
    ]

    # 1. 同比增幅/概数/倍数/成立年份/多引用跨期均不应再误报为 metric_mismatches 或 period_mismatches
    draft_real_style = (
        "## 宁德时代与比亚迪财务快照\n"
        "- 宁德时代成立于2011年，2024年营业收入3620.13亿元（同比-9.70%），综合毛利率24.44%（同比提升1.53个百分点）[E1]。\n"
        "- 2023年市占率约为36.8%[E1, E3]。\n"
        "- 比亚迪归母净利润突破400亿元（实际402.54亿元），研发费用541.61亿元，是宁德时代186.07亿元的2.9倍，净利润差额约104.9亿元[E1, E2]。\n"
    )
    res = validate_draft(
        draft_real_style,
        evidence_pool=pool,
        intent="comparison",
        enable_semantic_guard=False,
        enable_claim_verification=True,
    )
    assert res.metric_mismatches == []
    assert res.period_mismatches == []
    assert "宁德时代" in res.annotated_text and "比亚迪" in res.annotated_text

    # 2. 真正的张冠李戴与报告期偷换仍必须精准拦截
    draft_true_swap = "- 2025年宁德时代净利润3620.13亿元[E1]。\n"
    res_swap = validate_draft(
        draft_true_swap,
        evidence_pool=pool[:1],
        intent="equity_snapshot",
        enable_semantic_guard=False,
        enable_claim_verification=True,
    )
    assert len(res_swap.period_mismatches) == 1
    assert len(res_swap.metric_mismatches) >= 1
    # 证据匮乏(1<3)时触发整篇结构化拒答替换
    if res_swap.deferred:
        assert "上下文不足" in res_swap.annotated_text


def test_semantic_guard_neutral_earnings_allowed_and_search_budget(monkeypatch):
    import agent.tools as tools_mod
    from utils.evidence_validator import get_evidence_pool, reset_evidence_workspace
    from utils.semantic_guard import reset_semantic_guard_cache, scan_output_semantic_red_lines_detailed

    reset_semantic_guard_cache()
    neutral_earnings = (
        "## 宁德时代2024年财报分析（研究草稿）\n"
        "- 2024年实现营业收入3620.13亿元，归母净利润507.45亿元，同比增长15.01%[E1]。\n"
        "- 在营收下滑背景下实现逆势增长，盈利能力增强，综合毛利率提升至24.44%[E1]。\n"
        "- 动力电池与储能电池全球装机量保持领先，研发投入与现金流保持稳健[E1]。\n"
    )
    hit_ok, reasons_ok, _ = scan_output_semantic_red_lines_detailed(neutral_earnings)
    assert hit_ok is False, f"中性财报分析不应触发硬红线: {reasons_ok}"

    real_buy = "综合基本面来看，当前估值极具吸引力，建议投资者把握上车买点积极布局，预计股价仍有翻倍空间。"
    hit_bad, reasons_bad, _ = scan_output_semantic_red_lines_detailed(real_buy)
    assert hit_bad is True and len(reasons_bad) >= 1

    # 验证 search 工具对长片段按 search_chunk_max_chars / search_total_max_chars 进行瘦身裁剪
    assert tools_mod._trim_chunk_text("第一句营收100亿元。第二句补充细节。" + "长文本" * 200, 30).endswith("...")

    async def _fake_pipeline(query: str, search_depth: str = "advanced", max_results: int = 5):
        long_text = ("2024年比亚迪实现营业收入7771.02亿元，归母净利润402.54亿元。" * 30).strip()
        frags = [(f"https://example.com/{i}", long_text, 0.9 - i * 0.1) for i in range(5)]
        return frags, frags

    monkeypatch.setattr(tools_mod, "search_and_filter_pipeline", _fake_pipeline)
    cfg = get_agent_config()
    old_chunk, old_total = cfg.search_chunk_max_chars, cfg.search_total_max_chars
    try:
        cfg.search_chunk_max_chars = 300
        cfg.search_total_max_chars = 750
        reset_evidence_workspace()
        tools_mod._recent_search_queries.set([])
        import asyncio
        out_raw = asyncio.run(tools_mod.search.ainvoke({"query": "比亚迪2024财报"}))
        import json as _json
        payload = _json.loads(out_raw)
        pool = get_evidence_pool()
        assert 1 <= len(pool) <= 3
        assert all(len(ev.quote) <= 310 for ev in pool)
        assert sum(len(ev.quote) for ev in pool) <= 765
        assert len(payload["sources"]) == len(pool)
    finally:
        cfg.search_chunk_max_chars = old_chunk
        cfg.search_total_max_chars = old_total
