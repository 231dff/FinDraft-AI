"""
真实财报 PDF（季报/半年报/年报）解析与 BGE-M3 结构化入库脚本

设计要点：
1. 双轨解析（pdfplumber）：
   - 表格轨：清洗空行/空列后转为 Markdown 表格；超长三表（资产负债表/利润表/现金流量表）按行拆分，
     并在每一块重复「公司/代码/报告期/计量单位(元 vs 千元)/页码/章节」与列头，确保 BGE-M3 不串口径。
   - 正文轨：跳过页眉页脚与已被表格覆盖的行，保留重要事项、分红方案、变动原因与附注说明。
2. 溯源与 ACL 元数据：
   - 写入 url (`kb://filings/<ticker>/<period>#p<page>`)、period、unit、company、ticker、section、acl="public"，
     与 agent/tools.py 的 knowledge_search 及前端 EvidenceDrawer 完美对接。
3. 两种入库模式：
   - --fast（默认）：直接调用 KnowledgeBase.add_documents，共享本地 BGE-M3 1024 维入库，零 LLM 成本。
   - --with-graph：调用 StructuredIndex.index_documents，额外做 LLM 实体关系抽图并回填 entity_ids。

用法：
    python scripts/ingest_financial_pdf.py data/filings --fast
    python scripts/ingest_financial_pdf.py data/filings --fast --query "宁德时代 2025Q3 营业收入"
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


_CN_QUARTER = {"一": "Q1", "二": "Q2", "三": "Q3", "四": "Q4"}

_SECTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"主要会计数据和财务指标发生变动的情况及原因"), "主要指标变动原因"),
    (re.compile(r"主要会计数据和财务指标"), "主要会计数据和财务指标"),
    (re.compile(r"非经常性损益项目和金额"), "非经常性损益"),
    (re.compile(r"合并资产负债表"), "合并资产负债表"),
    (re.compile(r"合并年初到报告期末利润表"), "合并利润表"),
    (re.compile(r"合并年初到报告期末现金流量表"), "合并现金流量表"),
    (re.compile(r"前\s*10\s*名无限售条件股东持股情况"), "前10名无限售股东持股"),
    (re.compile(r"前\s*10\s*名股东持股情况|股东信息"), "前10名股东持股情况"),
    (re.compile(r"限售股份变动情况"), "限售股份变动情况"),
    (re.compile(r"其他重要事项"), "其他重要事项"),
    (re.compile(r"重要内容提示"), "重要内容提示"),
    (re.compile(r"审计报告"), "审计报告"),
]


def _ticker_with_exchange(code: str) -> str:
    code = (code or "").strip()
    if "." in code:
        return code.upper()
    if code.startswith(("0", "3")):
        return f"{code}.SZ"
    if code.startswith("6"):
        return f"{code}.SH"
    if code.startswith(("4", "8", "9")):
        return f"{code}.BJ"
    return code


def detect_filing_metadata(text: str, filename: str = "") -> dict:
    """从公告首页与次页文本提取公司简称、证券代码、报告期与默认货币计量单位。"""
    src = text or ""

    m_code = re.search(r"证券代码[：:\s]*(\d{6})", src)
    raw_code = m_code.group(1) if m_code else ""
    if not raw_code and filename:
        m_fn = re.search(r"(\d{6})", filename)
        raw_code = m_fn.group(1) if m_fn else ""
    ticker = _ticker_with_exchange(raw_code) if raw_code else (Path(filename).stem or "UNKNOWN")

    m_name = re.search(r"证券简称[：:\s]*([^\s\n]+)", src)
    company = m_name.group(1).strip() if m_name else ""
    if not company:
        m_corp = re.search(r"([^\n]+?股份有限公司)", src)
        company = m_corp.group(1).strip() if m_corp else ticker

    m_ann = re.search(r"公告编号[：:\s]*([0-9A-Za-z\-]+)", src)
    announcement_no = m_ann.group(1).strip() if m_ann else ""

    period = "未披露"
    m_q = re.search(r"(20\d{2})\s*年\s*第([一二三四])季度报告", src)
    if m_q:
        period = f"{m_q.group(1)}{_CN_QUARTER[m_q.group(2)]}"
    else:
        m_h = re.search(r"(20\d{2})\s*年半年度报告", src)
        if m_h:
            period = f"{m_h.group(1)}H1"
        else:
            m_y = re.search(r"(20\d{2})\s*年年度报告", src)
            if m_y:
                period = f"{m_y.group(1)}FY"

    default_unit = "千元" if re.search(r"(?:单位[：:\s]*千元|[（(]\s*千元\s*[）)])", src[:4000]) else "元"

    return {
        "company": company,
        "ticker": ticker,
        "announcement_no": announcement_no,
        "period": period,
        "default_unit": default_unit,
    }


def detect_page_unit(page_text: str, default_unit: str = "元") -> str:
    """识别当前页表格的计量单位（千元 vs 元），防止跨公司混淆。"""
    src = page_text or ""
    m = re.search(r"单位[：:\s]*(千元|万元|亿元|元|股)", src)
    if m and m.group(1) in ("千元", "万元", "亿元", "元"):
        return m.group(1)
    if re.search(r"[（(]\s*千元\s*[）)]", src):
        return "千元"
    if re.search(r"[（(]\s*元\s*[）)]", src):
        return "元"
    return default_unit


def detect_page_section(page_text: str, prev_section: str = "公告正文") -> str:
    last_pos = -1
    chosen = prev_section
    text = page_text or ""
    for pattern, label in _SECTION_PATTERNS:
        for m in pattern.finditer(text):
            if m.start() > last_pos:
                last_pos = m.start()
                chosen = label
    return chosen


def _extract_heading_events(page) -> list[tuple[float, str]]:
    """提取页面中每个章节标题及其纵坐标 top，用于同一页多张表的精准章节归属。"""
    events: list[tuple[float, str]] = []
    try:
        words = page.extract_words(keep_blank_chars=False, use_text_flow=True) or []
    except Exception:
        return events
    lines_by_y: list[tuple[float, str]] = []
    cur_y: Optional[float] = None
    cur_parts: list[str] = []
    for w in words:
        top = float(w.get("top", 0.0))
        txt = str(w.get("text", "")).strip()
        if not txt:
            continue
        if cur_y is None or abs(top - cur_y) > 4.0:
            if cur_parts:
                lines_by_y.append((cur_y, "".join(cur_parts)))
            cur_y = top
            cur_parts = [txt]
        else:
            cur_parts.append(txt)
    if cur_parts and cur_y is not None:
        lines_by_y.append((cur_y, "".join(cur_parts)))

    for y, line_txt in lines_by_y:
        for pattern, label in _SECTION_PATTERNS:
            if pattern.search(line_txt):
                events.append((y, label))
                break
    events.sort(key=lambda x: x[0])
    return events


def _clean_cell(cell: object) -> str:
    if cell is None:
        return ""
    s = str(cell).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s.replace("|", "/")


def _coalesce_exclusive_columns(rows: list[list[str]]) -> list[list[str]]:
    """合并同一行永不共现的相邻稀疏列（消除 PDF 合并单元格导致的空列噪音）。"""
    if not rows or len(rows[0]) <= 1:
        return rows
    cols = len(rows[0])
    merged = [list(r) for r in rows]
    changed = True
    while changed and cols > 1:
        changed = False
        for j in range(cols - 1):
            conflict = any(bool(r[j]) and bool(r[j + 1]) for r in merged)
            if not conflict:
                for r in merged:
                    r[j] = r[j] or r[j + 1]
                    del r[j + 1]
                cols -= 1
                changed = True
                break
    return merged


def _merge_wrapped_rows(rows: list[list[str]]) -> list[list[str]]:
    """
    将 PDF 中因单元格折行而被拆成两行的表头/指标名拼回上一行（仅当当前行首个非空列对齐且其余列全空时）。
    """
    if len(rows) <= 1:
        return rows
    out: list[list[str]] = [list(rows[0])]
    for row in rows[1:]:
        non_empty_indices = [idx for idx, val in enumerate(row) if val]
        # 表头折行：第 1/2 行只有后半段列名片段且 col 0 为空（如 '期增减'）
        if len(out) == 1 and non_empty_indices and 0 not in non_empty_indices and not any(re.search(r"\d", row[idx]) for idx in non_empty_indices):
            for idx in non_empty_indices:
                out[0][idx] = (out[0][idx] + row[idx]).strip()
            continue
        # 指标名折行：仅第 0 列有短续接文字且其余数值列全空，拼接到上一行 col 0
        if non_empty_indices == [0] and len(out) >= 2 and out[-1][0] and any(out[-1][1:]):
            if not re.search(r"[：:]$", out[-1][0]):
                out[-1][0] = (out[-1][0] + row[0]).strip()
                continue
        out.append(list(row))
    return out


def clean_table(raw_table: list[list]) -> list[list[str]]:
    """清洗空行与全空列，合并 PDF 合并单元格空列与折行表头。"""
    rows: list[list[str]] = []
    for raw_row in raw_table or []:
        cleaned = [_clean_cell(c) for c in (raw_row or [])]
        if any(cleaned):
            rows.append(cleaned)
    if not rows:
        return []

    max_cols = max(len(r) for r in rows)
    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    non_empty_cols = [c for c in range(max_cols) if any(r[c] for r in padded)]
    if not non_empty_cols:
        return []
    compact = [[r[c] for c in non_empty_cols] for r in padded]
    compact = _coalesce_exclusive_columns(compact)
    return _merge_wrapped_rows(compact)


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def split_markdown_table_chunks(
    rows: list[list[str]],
    header_prefix: str,
    max_chars: int = 760,
) -> list[str]:
    """
    将清洗后的表格按行数拆分为多块，确保每一块都重复上下文头（公司/报告期/单位）与 Markdown 表头。
    """
    if not rows:
        return []

    col_header = _md_row(rows[0])
    separator = "| " + " | ".join("---" for _ in rows[0]) + " |"
    block_head = f"{header_prefix}\n{col_header}\n{separator}"

    data_rows = rows[1:]
    if not data_rows:
        return [f"{header_prefix}\n{col_header}"]

    chunks: list[str] = []
    cur_lines: list[str] = []
    head_len = len(block_head) + 1

    for row in data_rows:
        line = _md_row(row)
        projected = head_len + sum(len(x) + 1 for x in cur_lines) + len(line)
        if cur_lines and projected > max_chars:
            chunks.append(block_head + "\n" + "\n".join(cur_lines))
            cur_lines = [line]
        else:
            cur_lines.append(line)

    if cur_lines:
        chunks.append(block_head + "\n" + "\n".join(cur_lines))
    return chunks


def _extract_meaningful_prose(
    page_text: str,
    cleaned_tables: list[list[list[str]]],
    header_prefix: str,
    max_chars: int = 760,
) -> list[str]:
    """提取非表格正文段落（注记、股东关系、重要事项、审计结论），过滤页眉页码噪音。"""
    table_tokens: set[str] = set()
    for tbl in cleaned_tables:
        for row in tbl:
            joined = "".join(row).replace(" ", "")
            if len(joined) >= 4:
                table_tokens.add(joined)
            for cell in row:
                c = cell.replace(" ", "")
                if len(c) >= 6:
                    table_tokens.add(c)

    prose_lines: list[str] = []
    for raw_line in (page_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # 过滤纯页码及固定页眉
        if re.fullmatch(r"\d{1,3}", line):
            continue
        if re.fullmatch(r".{2,24}20\d{2}\s*年第?[一二三四]季度报告", line):
            continue
        compact = line.replace(" ", "")
        if compact in table_tokens:
            continue
        if any(len(tok) >= 10 and tok in compact for tok in table_tokens) and len(compact) <= 60:
            # 属于表格多行单元格，避免和 Markdown 表格重复切入
            continue
        prose_lines.append(line)

    if not prose_lines:
        return []

    full_prose = "\n".join(prose_lines).strip()
    if len(full_prose) < 25:
        return []

    chunks: list[str] = []
    buf = header_prefix
    for line in prose_lines:
        if len(buf) + len(line) + 1 > max_chars and buf != header_prefix:
            chunks.append(buf)
            buf = f"{header_prefix}\n{line}"
        else:
            buf = f"{buf}\n{line}"
    if buf != header_prefix:
        chunks.append(buf)
    return chunks


def parse_financial_pdf(
    pdf_path: Path,
    max_chunk_chars: int = 760,
) -> tuple[dict, list[tuple[str, dict]]]:
    """解析单份财报 PDF，返回 (filing_meta, [(chunk_text, chunk_metadata), ...])。"""
    import pdfplumber

    pdf_path = Path(pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        page_texts = [(p.extract_text() or "") for p in pdf.pages]
        head_text = "\n".join(page_texts[:2])
        meta = detect_filing_metadata(head_text, filename=pdf_path.name)

        results: list[tuple[str, dict]] = []
        current_section = "公告摘要"

        for page_idx, page in enumerate(pdf.pages, start=1):
            p_text = page_texts[page_idx - 1]
            heading_events = _extract_heading_events(page)
            unit = detect_page_unit(p_text, default_unit=meta["default_unit"])
            unit_hint = "数值×1000=元" if unit == "千元" else "人民币元"
            source_url = f"kb://filings/{meta['ticker']}/{meta['period']}#p{page_idx}"

            page_tables = sorted(page.find_tables() or [], key=lambda t: t.bbox[1])
            cleaned_tables: list[list[list[str]]] = []
            for table_obj in page_tables:
                y_top = float(table_obj.bbox[1])
                tbl_section = current_section
                for hy, hlabel in heading_events:
                    if hy <= y_top + 6.0:
                        tbl_section = hlabel
                raw_tbl = table_obj.extract()
                tbl = clean_table(raw_tbl)
                if not tbl:
                    continue
                cleaned_tables.append(tbl)
                source_label = (
                    f"{meta['company']}({meta['ticker']}) {meta['period']}三季报 "
                    f"P{page_idx} · {tbl_section}"
                )
                header_prefix = (
                    f"[公司: {meta['company']} ({meta['ticker']}) | 报告期: {meta['period']} | "
                    f"计量单位: {unit} ({unit_hint}) | 页码: P{page_idx} | 章节: {tbl_section} | 类型: 财务表格]"
                )
                for chunk_text in split_markdown_table_chunks(tbl, header_prefix, max_chars=max_chunk_chars):
                    chunk_meta = {
                        "source": source_label,
                        "url": source_url,
                        "company": meta["company"],
                        "ticker": meta["ticker"],
                        "period": meta["period"],
                        "unit": unit,
                        "page": page_idx,
                        "section": tbl_section,
                        "chunk_type": "table",
                        "announcement_no": meta["announcement_no"],
                        "acl": "public",
                    }
                    results.append((chunk_text, chunk_meta))

            if heading_events:
                current_section = heading_events[-1][1]
            else:
                current_section = detect_page_section(p_text, prev_section=current_section)

            prose_source_label = (
                f"{meta['company']}({meta['ticker']}) {meta['period']}三季报 "
                f"P{page_idx} · {current_section}"
            )
            prose_prefix = (
                f"[公司: {meta['company']} ({meta['ticker']}) | 报告期: {meta['period']} | "
                f"页码: P{page_idx} | 章节: {current_section} | 类型: 公告正文]"
            )
            for chunk_text in _extract_meaningful_prose(
                p_text, cleaned_tables, prose_prefix, max_chars=max_chunk_chars
            ):
                chunk_meta = {
                    "source": prose_source_label,
                    "url": source_url,
                    "company": meta["company"],
                    "ticker": meta["ticker"],
                    "period": meta["period"],
                    "unit": unit,
                    "page": page_idx,
                    "section": current_section,
                    "chunk_type": "prose",
                    "announcement_no": meta["announcement_no"],
                    "acl": "public",
                }
                results.append((chunk_text, chunk_meta))

    return meta, results


def _purge_existing_filing(kb, ticker: str, period: str) -> int:
    """移除同标的同报告期旧分块，确保重复执行脚本幂等且无旧分块残留。"""
    if getattr(kb, "_backend", "json") != "json":
        return 0
    before = len(kb._docs)
    kb._docs = [
        d
        for d in kb._docs
        if not (
            d.get("metadata", {}).get("ticker") == ticker
            and d.get("metadata", {}).get("period") == period
        )
    ]
    removed = before - len(kb._docs)
    if removed > 0:
        kb._save()
    return removed


def ingest_pdfs(
    paths: list[Path],
    fast: bool = True,
    reset_same_filing: bool = True,
    kb=None,
    structured_index=None,
) -> dict:
    """解析并批量入库财报 PDF。fast=True 仅跑 BGE-M3 向量化，fast=False 串联 LLM 图谱抽取。"""
    from rag import get_knowledge_base

    target_kb = kb or get_knowledge_base()
    summary = {"files": 0, "units": 0, "entities": 0, "relations": 0, "linked": 0, "filings": []}

    for p in paths:
        meta, chunks = parse_financial_pdf(p)
        if not chunks:
            continue
        docs = [c[0] for c in chunks]
        metas = [c[1] for c in chunks]
        filing_tag = f"{meta['company']}({meta['ticker']}) {meta['period']}"

        removed = 0
        if reset_same_filing:
            removed = _purge_existing_filing(target_kb, meta["ticker"], meta["period"])

        if fast:
            added = target_kb.add_documents(docs, metadatas=metas, source=filing_tag)
            summary["units"] += added
        else:
            from rag.structured import get_structured_index

            idx = structured_index or get_structured_index()
            res = asyncio.run(idx.index_documents(docs, metadatas=metas, source=filing_tag))
            summary["units"] += int(res.get("units", 0))
            summary["entities"] += int(res.get("entities", 0))
            summary["relations"] += int(res.get("relations", 0))
            summary["linked"] += int(res.get("linked", 0))

        summary["files"] += 1
        summary["filings"].append(
            {
                **meta,
                "path": str(p),
                "chunks": len(docs),
                "removed_old": removed,
                "table_chunks": sum(1 for m in metas if m.get("chunk_type") == "table"),
                "prose_chunks": sum(1 for m in metas if m.get("chunk_type") == "prose"),
            }
        )

    return summary


def _collect_pdf_paths(inputs: list[str]) -> list[Path]:
    targets = inputs or [str(PROJECT_ROOT / "data" / "filings")]
    pdfs: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            pdfs.extend(sorted(p.glob("*.pdf")))
        elif p.is_file() and p.suffix.lower() == ".pdf":
            pdfs.append(p)
    return pdfs


def main() -> int:
    parser = argparse.ArgumentParser(description="解析真实财报 PDF 并写入 FinDraft AI BGE-M3 结构化索引")
    parser.add_argument("inputs", nargs="*", help="PDF 文件或目录路径（默认 data/filings）")
    parser.add_argument("--with-graph", action="store_true", help="启用 LLM 实体关系抽图（较慢，需 LLM Key）")
    parser.add_argument("--fast", action="store_true", help="仅做本地 BGE-M3 稠密索引（默认模式）")
    parser.add_argument("--no-reset", action="store_true", help="不清除同标的同报告期旧分块")
    parser.add_argument("--query", type=str, default="", help="入库后立即执行一次验证检索")
    parser.add_argument("--top-k", type=int, default=4, help="验证检索返回条数")
    args = parser.parse_args()

    pdfs = _collect_pdf_paths(args.inputs)
    if not pdfs:
        print("未找到任何 PDF 文件，请传入路径或将财报放入 data/filings/。", file=sys.stderr)
        return 1

    fast_mode = not args.with_graph
    summary = ingest_pdfs(pdfs, fast=fast_mode, reset_same_filing=not args.no_reset)

    print(f"[Ingest] 完成入库: files={summary['files']}, total_units={summary['units']}, mode={'fast(BGE-M3)' if fast_mode else 'with_graph'}")
    for f in summary["filings"]:
        print(
            f"  - {f['company']} ({f['ticker']}) {f['period']} | 默认单位={f['default_unit']} "
            f"| 分块={f['chunks']} (表格={f['table_chunks']}, 正文={f['prose_chunks']}) | 清理旧块={f['removed_old']}"
        )

    if args.query.strip():
        from rag import get_knowledge_base

        kb = get_knowledge_base()
        hits = kb.search(args.query.strip(), top_k=args.top_k, user_id="public_verify")
        print(f"\n[Verify Search] query={args.query!r} -> 命中 {len(hits)} 条:")
        for i, h in enumerate(hits, 1):
            m = h.get("metadata", {})
            print(
                f"  [{i}] score={h['score']:.4f} | model={m.get('embedding_model')}({m.get('embedding_dim')}d) "
                f"| {m.get('source')} | {m.get('url')}"
            )
            preview = h["text"].splitlines()[:4]
            for line in preview:
                print(f"      {line[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
