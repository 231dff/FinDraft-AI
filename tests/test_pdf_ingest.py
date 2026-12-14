"""
真实财报 PDF 解析与 BGE-M3 结构化入库单元测试
"""
from __future__ import annotations

from pathlib import Path

import pytest

from rag import KnowledgeBase
from scripts.ingest_financial_pdf import (
    clean_table,
    detect_filing_metadata,
    detect_page_unit,
    ingest_pdfs,
    parse_financial_pdf,
    split_markdown_table_chunks,
)

BYD_PDF = Path(__file__).resolve().parent.parent / "data" / "filings" / "BYD_002594_2025Q3.pdf"
CATL_PDF = Path(__file__).resolve().parent.parent / "data" / "filings" / "CATL_300750_2025Q3.pdf"


class TestFinancialPdfParser:
    def test_detect_filing_metadata_byd_and_catl(self):
        byd_head = (
            "证券代码：002594 证券简称：比亚迪 公告编号：2025-058\n"
            "比亚迪股份有限公司\n2025 年第三季度报告\n单位：元\n营业收入（元）"
        )
        m1 = detect_filing_metadata(byd_head, "BYD_002594_2025Q3.pdf")
        assert m1["company"] == "比亚迪"
        assert m1["ticker"] == "002594.SZ"
        assert m1["period"] == "2025Q3"
        assert m1["default_unit"] == "元"
        assert m1["announcement_no"] == "2025-058"

        catl_head = (
            "证券代码：300750 证券简称：宁德时代 公告编号：2025-078\n"
            "宁德时代新能源科技股份有限公司\n2025 年第三季度报告\n营业收入（千元）"
        )
        m2 = detect_filing_metadata(catl_head, "CATL_300750_2025Q3.pdf")
        assert m2["company"] == "宁德时代"
        assert m2["ticker"] == "300750.SZ"
        assert m2["period"] == "2025Q3"
        assert m2["default_unit"] == "千元"

    def test_detect_page_unit_overrides_default(self):
        assert detect_page_unit("单位：千元", default_unit="元") == "千元"
        assert detect_page_unit("本页无单位标记", default_unit="千元") == "千元"

    def test_split_markdown_table_chunks_preserves_headers_and_limit(self):
        raw = [
            ["科目名称", None, "本报告期", "同比"],
            [None, None, None, None],
            ["营业收入", "", "194,984,598,000.00", "-3.05%"],
            ["归母净利润", "", "7,822,640,000.00", "-32.60%"],
            ["研发费用", "", "43,748,447,000.00", "31.30%"],
            ["长期借款", "", "61,198,126,000.00", "641.10%"],
            ["合同负债", "", "61,349,636,000.00", "40.29%"],
        ]
        cleaned = clean_table(raw)
        assert len(cleaned[0]) == 3  # 全空列已去除
        prefix = "[公司: 比亚迪 (002594.SZ) | 报告期: 2025Q3 | 计量单位: 元]"
        chunks = split_markdown_table_chunks(cleaned, prefix, max_chars=220)
        assert len(chunks) >= 2
        for c in chunks:
            assert prefix in c
            assert "| 科目名称 | 本报告期 | 同比 |" in c
            assert len(c) <= 220

    @pytest.mark.skipif(not (BYD_PDF.exists() and CATL_PDF.exists()), reason="本地 data/filings 示例 PDF 不存在")
    def test_real_byd_and_catl_pdfs_ingest_and_bge_search(self, tmp_path):
        _, byd_chunks = parse_financial_pdf(BYD_PDF)
        _, catl_chunks = parse_financial_pdf(CATL_PDF)
        assert len(byd_chunks) >= 10
        assert len(catl_chunks) >= 12
        assert any("566,265,546,000.00" in t and "计量单位: 元" in t for t, _ in byd_chunks)
        assert any("283,071,987" in t and "计量单位: 千元" in t for t, _ in catl_chunks)

        kb = KnowledgeBase(persist_dir=tmp_path / "kb", collection_name="filings_test")
        summary = ingest_pdfs([BYD_PDF, CATL_PDF], fast=True, kb=kb)
        assert summary["files"] == 2
        assert summary["units"] > 0

        # 幂等重跑应先清理旧分块，文档数不翻倍
        count_first = len(kb._docs)
        ingest_pdfs([BYD_PDF, CATL_PDF], fast=True, reset_same_filing=True, kb=kb)
        assert len(kb._docs) == count_first

        hits_catl = kb.search("宁德时代 2025Q3 营业收入 归属于上市公司股东的净利润", top_k=3, user_id="u_test")
        assert hits_catl
        assert hits_catl[0]["metadata"]["ticker"] == "300750.SZ"
        assert "283,071,987" in hits_catl[0]["text"] or "104,185,734" in hits_catl[0]["text"]

        hits_byd = kb.search("比亚迪 2025Q3 营业收入 研发费用", top_k=3, user_id="u_test")
        assert hits_byd
        assert any(h["metadata"]["ticker"] == "002594.SZ" for h in hits_byd)
