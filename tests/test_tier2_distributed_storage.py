"""Tier 2 分布式无状态存储后端并发与一致性测试。

覆盖：
1. utils/db.py 引擎归一化、SQLite WAL 开启、配置解析与向后兼容隔离；
2. AuditChain 分布式 SQL 序列化（跨 Pod 并发追加无分叉 + 篡改检测）；
3. FactStore 无状态 CAS 乐观锁（跨 Pod 实时可见 + 并发写入零 Lost Update + 全套不变式 + 无重复审计）；
4. BlindReviewQueue 无状态 CAS 乐观锁（同 run_id 幂等入队 + 多人并发盲审双写零丢失 + Cohen's Kappa = 1.0）；
5. KnowledgeBase(backend="sql") 紧凑 float32 BLOB、跨 Pod 检索、SQL 前置 ACL/时效过滤、units_of_doc/link_entities 联动；
6. pgvector DDL（vector(1024) + HNSW）与 Payload Pre-filtering SQL 生成验证。
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from memory.fact_store import FactStore
from memory.review_queue import BlindReviewQueue
from rag import (
    KnowledgeBase,
    _pack_vector,
    _unpack_vector,
    build_pgvector_ddl_statements,
    build_pgvector_search_sql,
)
from utils.audit_chain import AuditChain, verify_chain
from utils.db import (
    dispose_db_engines,
    get_db_engine,
    normalize_db_url,
    resolve_rag_backend,
    resolve_storage_dsn,
)


@pytest.fixture()
def sqlite_dsn(tmp_path):
    db_file = tmp_path / "tier2_test.db"
    dsn = f"sqlite:///{db_file.as_posix()}"
    try:
        yield dsn
    finally:
        dispose_db_engines()


def test_db_helpers_and_backward_compatibility(tmp_path, monkeypatch):
    assert normalize_db_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert normalize_db_url("postgresql://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"

    dsn = f"sqlite:///{(tmp_path / 'wal.db').as_posix()}"
    engine = get_db_engine(dsn)
    with engine.connect() as conn:
        mode = conn.execute(text("PRAGMA journal_mode")).scalar()
    assert str(mode).lower() == "wal"
    dispose_db_engines()

    # 显式传入 tmp_path 时，即使环境配置了 STORAGE_BACKEND=sqlite，仍应保持本地文件隔离
    monkeypatch.setenv("STORAGE_BACKEND", "sqlite")
    monkeypatch.setenv("STORAGE_SQLITE_PATH", str(tmp_path / "global.db"))
    assert resolve_storage_dsn(explicit_path=tmp_path) is None
    assert resolve_storage_dsn() is not None
    assert resolve_rag_backend(explicit_persist_dir=tmp_path) == ("json", None)

    monkeypatch.setenv("RAG_BACKEND", "sql")
    rag_backend, rag_dsn = resolve_rag_backend()
    assert rag_backend == "sql"
    assert rag_dsn is not None and rag_dsn.startswith("sqlite:///")
    dispose_db_engines()


def test_audit_chain_concurrent_pods_and_tamper_detection(sqlite_dsn):
    pods = [AuditChain(dsn=sqlite_dsn, chain_id="tier2-global") for _ in range(4)]

    def _worker(i: int):
        pod = pods[i % len(pods)]
        return pod.append_step(
            trace_id=f"tr-{i}",
            step_type="tool_call",
            input_text=f"in-{i}",
            output_text=f"out-{i}",
            agent_name=f"pod-{i % len(pods)}",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(_worker, range(32)))

    steps = sorted(r["step"] for r in records)
    assert steps == list(range(1, 33))

    report = verify_chain(dsn=sqlite_dsn, chain_id="tier2-global")
    assert report == {"valid": True, "total_records": 32, "broken_index": None, "reason": "ok"}

    # 模拟数据库第 10 条被篡改
    engine = get_db_engine(sqlite_dsn)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE audit_chain_entries SET output_fp = :fp WHERE chain_id = :cid AND step = 10"),
            {"fp": "f" * 64, "cid": "tier2-global"},
        )

    broken = verify_chain(dsn=sqlite_dsn, chain_id="tier2-global")
    assert broken["valid"] is False
    assert broken["broken_index"] == 10


def test_fact_store_cross_pod_and_concurrent_cas(sqlite_dsn):
    audit = AuditChain(dsn=sqlite_dsn, chain_id="mem-audit")
    pod_a = FactStore(dsn=sqlite_dsn, audit_chain=audit)
    pod_b = FactStore(dsn=sqlite_dsn, audit_chain=audit)

    # 跨 Pod 候选写 -> 审批 -> Tombstone -> 恢复闭环
    cands = pod_a.propose_candidates(
        "user_1",
        [{"key": "risk_level", "value": "稳健型", "confidence": 0.9}],
        source_session_id="s1",
    )
    assert len(cands) == 1
    assert pod_a.count("user_1") == 0
    # Pod B 直接读取到候选，无需本地缓存
    assert len(pod_b.list_candidates("user_1", status="pending")) == 1

    approved = pod_b.approve_candidate("user_1", cands[0]["candidate_id"], human_reply="确认")
    assert approved is not None and approved["status"] == "confirmed"
    assert pod_a.count("user_1") == 1
    assert "稳健型" in pod_a.render("user_1")

    prop = pod_a.nominate_delete("user_1", "risk_level", reason="调整偏好")
    assert prop is not None
    del_res = pod_b.approve_delete("user_1", prop["proposal_id"], human_reply="同意删除")
    assert del_res is not None
    assert pod_a.count("user_1") == 0
    tombs = pod_a.list_tombstones("user_1")
    assert len(tombs) == 1

    pod_b.restore_tombstone("user_1", tombs[0]["tombstone_id"], human_reply="恢复")
    assert pod_a.count("user_1") == 1

    # 多 Pod / 多线程并发对同一用户写入不同 key，验证 CAS 重试零 Lost Update
    def _concurrent_upsert(idx: int):
        pod = FactStore(dsn=sqlite_dsn, audit_chain=audit)
        c = pod.propose_candidates(
            "cas_user",
            [{"key": f"k_{idx}", "value": f"val_{idx}", "confidence": 0.85}],
        )
        pod.approve_candidate("cas_user", c[0]["candidate_id"], human_reply="ok")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_concurrent_upsert, range(12)))

    verifier = FactStore(dsn=sqlite_dsn, audit_chain=audit)
    assert verifier.count("cas_user") == 12
    facts_map = {f["key"]: f["value"] for f in verifier.get_facts("cas_user")}
    for i in range(12):
        assert facts_map[f"k_{i}"] == f"val_{i}"

    # 3 (approve, approve_delete, restore) + 12 concurrent approves = 15 unique audit events
    audit_report = verify_chain(dsn=sqlite_dsn, chain_id="mem-audit")
    assert audit_report["valid"] is True
    assert audit_report["total_records"] == 15


def test_blind_review_queue_cas_and_idempotent_enqueue(sqlite_dsn):
    pod_1 = BlindReviewQueue(dsn=sqlite_dsn)
    pod_2 = BlindReviewQueue(dsn=sqlite_dsn)

    trace = {
        "run_id": "run-xyz-123",
        "intent": "research",
        "query": "贵州茅台毛利率趋势",
        "confidence_level": "high",
        "confidence_score": 0.91,
        "model": "secret-model-should-not-leak",
    }

    # 并发幂等入队（同 run_id 只产生 1 条）
    with ThreadPoolExecutor(max_workers=4) as pool:
        enqueued = list(pool.map(lambda _: BlindReviewQueue(dsn=sqlite_dsn).enqueue_from_trace(trace, "草稿内容"), range(4)))

    blind_ids = {item["blind_id"] for item in enqueued}
    assert len(blind_ids) == 1
    blind_id = next(iter(blind_ids))
    assert "run_id" not in enqueued[0]
    assert "model" not in enqueued[0]
    assert len(pod_2.list_queue(status="pending")) == 1

    # 多 Pod 并发提交盲审标注，验证双份标注无丢失且 Kappa == 1.0
    def _review(arg):
        reviewer_id, role = arg
        return BlindReviewQueue(dsn=sqlite_dsn).submit_blind_review(
            blind_id=blind_id,
            reviewer_id=reviewer_id,
            role=role,
            usability="adopt_direct",
            factual_grounded=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_review, [("rev_a", "analyst"), ("rev_b", "compliance_officer")]))

    assert pod_1.list_queue(status="pending") == []
    report = pod_2.get_calibration_report()
    assert report["total_queued"] == 1
    assert report["total_reviewed"] == 1
    assert report["multi_rater_pairs"] == 1
    assert report["cohens_kappa"] == 1.0


def test_knowledge_base_sql_backend_cross_pod_and_acl(sqlite_dsn, monkeypatch):
    monkeypatch.setenv("RAG_USE_TRANSFORMERS", "0")

    now = datetime.now(timezone.utc)
    recent_iso = now.isoformat()
    old_iso = (now - timedelta(days=400)).isoformat()

    pod_writer = KnowledgeBase(collection_name="fin_docs", backend="sql", dsn=sqlite_dsn)
    added = pod_writer.add_documents(
        [
            "贵州茅台2024年营业收入实现稳健增长，毛利率保持91%以上。",
            "内部合规秘钥与未公开并购备忘录，仅限合规负责人查看。",
            "2021年历史旧研报归档，已过时效窗口。",
        ],
        metadatas=[
            {"timestamp": recent_iso, "access_level": "public"},
            {"timestamp": recent_iso, "access_level": "confidential", "owner_id": "alice"},
            {"timestamp": old_iso, "access_level": "public"},
        ],
        source="annual_report",
    )
    assert added == 3

    # 验证紧凑 float32 BLOB 存储
    engine = get_db_engine(sqlite_dsn)
    with engine.connect() as conn:
        row = conn.execute(text("SELECT embedding_dim, length(embedding_blob) FROM kb_documents LIMIT 1")).first()
    assert row is not None
    dim, blob_len = int(row[0]), int(row[1])
    assert dim == 256
    assert blob_len == dim * 4

    vec = [0.25, -0.5, 0.75]
    assert pytest.approx(_unpack_vector(_pack_vector(vec)), abs=1e-6) == vec

    # Pod Reader 无任何本地缓存，直接从 SQL 检索与前置权限过滤
    pod_reader = KnowledgeBase(collection_name="fin_docs", backend="sql", dsn=sqlite_dsn)
    assert pod_reader.count() == 3

    anon_hits = pod_reader.search("未公开并购 茅台", top_k=5, max_age_days=30, user_id=None)
    assert all("未公开并购" not in h["text"] for h in anon_hits)
    assert all("2021年历史旧研报" not in h["text"] for h in anon_hits)
    assert any("贵州茅台" in h["text"] for h in anon_hits)

    alice_hits = pod_reader.search("未公开并购", top_k=5, user_id="alice")
    assert any("未公开并购" in h["text"] for h in alice_hits)

    # 验证 units_of_doc 与 link_entities 跨 Pod 回填
    with engine.connect() as conn:
        doc_id = conn.execute(text("SELECT doc_id FROM kb_documents LIMIT 1")).scalar()
    units = pod_reader.units_of_doc(doc_id)
    assert len(units) >= 1
    assert pod_reader.link_entities(units[0]["id"], ["ENT-MOUTAI-600519"]) is True
    units_after = pod_writer.units_of_doc(doc_id)
    assert "ENT-MOUTAI-600519" in units_after[0]["metadata"]["entity_ids"]

    # 验证 reindex_embeddings
    assert pod_reader.reindex_embeddings() == 3


def test_pgvector_ddl_and_payload_prefilter_sql():
    ddls = build_pgvector_ddl_statements(dim=1024)
    joined = "\n".join(ddls)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in joined
    assert "vector(1024)" in joined
    assert "USING hnsw (embedding vector_cosine_ops)" in joined
    assert "USING gin (metadata_json)" in joined

    sql, params = build_pgvector_search_sql(
        collection_name="fin_docs",
        query_vec=[0.1, 0.2, 0.3],
        candidate_k=20,
        max_age_days=90,
        user_id="analyst_01",
        now_ts=1_700_000_000.0,
    )
    assert "embedding <=> CAST(:qvec AS vector)" in sql
    assert "ORDER BY embedding <=> CAST(:qvec AS vector) LIMIT :candidate_k" in sql
    assert "doc_timestamp >= :min_ts" in sql
    assert "owner_id = :user_id" in sql
    assert "metadata_json->'allowed_users'" in sql
    assert "jsonb_typeof(metadata_json->'allowed_users') IS DISTINCT FROM 'array'" in build_pgvector_search_sql(
        collection_name="fin_docs",
        query_vec=[0.1, 0.2, 0.3],
        candidate_k=10,
        user_id=None,
    )[0]
    assert params["candidate_k"] == 20
    assert params["user_id_json"] == json.dumps(["analyst_01"])


def test_live_postgres_and_pgvector_end_to_end():
    """真实 PostgreSQL 16 + pgvector 端到端集成测试（环境不可达时优雅 skip）。"""
    pg_dsn = "postgresql+psycopg://findraft:findraft@127.0.0.1:5432/findraft"
    try:
        engine = get_db_engine(pg_dsn)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"PostgreSQL 127.0.0.1:5432 不可达，跳过真库联调测试: {exc}")

    chain_id = "pg_live_test_chain"
    user_id = "pg_live_test_user"
    run_id = "pg-live-test-run-1"
    collection = "pg_live_test_docs"

    def _cleanup() -> None:
        stmts = [
            ("DELETE FROM audit_chain_entries WHERE chain_id = :v", {"v": chain_id}),
            ("DELETE FROM memory_user_state WHERE user_id = :v", {"v": user_id}),
            ("DELETE FROM blind_review_items WHERE run_id = :v", {"v": run_id}),
            ("DELETE FROM kb_pgvector_documents WHERE collection_name = :v", {"v": collection}),
        ]
        for sql, params in stmts:
            try:
                with engine.begin() as conn:
                    conn.execute(text(sql), params)
            except Exception:
                pass

    _cleanup()
    try:
        # 1. 审计链并发追加（pg_advisory_xact_lock）+ 链验证
        def _audit_worker(i: int):
            return AuditChain(dsn=pg_dsn, chain_id=chain_id).append_step(
                trace_id=f"pg-tr-{i}",
                step_type="tool_call",
                input_text=f"in-{i}",
                output_text=f"out-{i}",
                agent_name=f"pg-pod-{i % 2}",
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            recs = list(pool.map(_audit_worker, range(8)))
        assert sorted(r["step"] for r in recs) == list(range(1, 9))
        assert verify_chain(dsn=pg_dsn, chain_id=chain_id)["valid"] is True

        # 2. FactStore 跨 Pod 并发 CAS
        def _fact_worker(i: int):
            fs = FactStore(dsn=pg_dsn, audit_chain=AuditChain(dsn=pg_dsn, chain_id=chain_id))
            c = fs.propose_candidates(user_id, [{"key": f"pg_k_{i}", "value": f"pg_v_{i}", "confidence": 0.9}])
            fs.approve_candidate(user_id, c[0]["candidate_id"], human_reply="ok")

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_fact_worker, range(6)))

        fs_check = FactStore(dsn=pg_dsn)
        assert fs_check.count(user_id) == 6
        assert verify_chain(dsn=pg_dsn, chain_id=chain_id)["valid"] is True

        # 3. BlindReviewQueue 幂等入队 + 并发双人盲审 CAS
        with ThreadPoolExecutor(max_workers=3) as pool:
            enq = list(
                pool.map(
                    lambda _: BlindReviewQueue(dsn=pg_dsn).enqueue_from_trace(
                        {"run_id": run_id, "intent": "research", "query": "PG 盲审测试", "confidence_level": "high"},
                        "PG 草稿内容",
                    ),
                    range(3),
                )
            )
        blind_ids = {item["blind_id"] for item in enq}
        assert len(blind_ids) == 1
        bid = next(iter(blind_ids))

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(
                pool.map(
                    lambda arg: BlindReviewQueue(dsn=pg_dsn).submit_blind_review(
                        blind_id=bid, reviewer_id=arg[0], role=arg[1], usability="adopt_direct"
                    ),
                    [("pg_rev_a", "analyst"), ("pg_rev_b", "compliance_officer")],
                )
            )
        # 验证两位复核员标注都在
        all_items = BlindReviewQueue(dsn=pg_dsn).list_queue(status="all", limit=50)
        matched = [it for it in all_items if it["blind_id"] == bid]
        assert len(matched) == 1
        assert len(matched[0]["annotations"]) == 2

        # 4. KnowledgeBase pgvector（使用真实 BGE-M3 1024 维 + HNSW + Payload Pre-filtering）
        now = datetime.now(timezone.utc)
        recent_iso = now.isoformat()
        old_iso = (now - timedelta(days=400)).isoformat()

        kb_writer = KnowledgeBase(collection_name=collection, backend="pgvector", dsn=pg_dsn)
        added = kb_writer.add_documents(
            [
                "贵州茅台2024年营业收入实现稳健增长，毛利率保持较高水平。",
                "内部并购保密备忘录，仅限合规负责人 alice 查阅。",
                "历史旧研报归档，已超过时效窗口。",
            ],
            metadatas=[
                {"timestamp": recent_iso, "access_level": "public"},
                {"timestamp": recent_iso, "access_level": "confidential", "owner_id": "alice"},
                {"timestamp": old_iso, "access_level": "public"},
            ],
            source="pg_live_test",
        )
        assert added == 3

        with engine.connect() as conn:
            ext = conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'")).scalar()
            hnsw_idx = conn.execute(
                text(
                    "SELECT indexname FROM pg_indexes WHERE tablename = 'kb_pgvector_documents' "
                    "AND indexname = 'ix_kb_pgv_hnsw'"
                )
            ).scalar()
        assert ext == "vector"
        assert hnsw_idx == "ix_kb_pgv_hnsw"

        kb_reader = KnowledgeBase(collection_name=collection, backend="pgvector", dsn=pg_dsn)
        anon_hits = kb_reader.search("内部并购保密 茅台", top_k=5, max_age_days=30, user_id=None)
        assert all("内部并购保密" not in h["text"] for h in anon_hits)
        assert all("历史旧研报归档" not in h["text"] for h in anon_hits)
        assert any("贵州茅台" in h["text"] for h in anon_hits)

        alice_hits = kb_reader.search("内部并购保密", top_k=5, user_id="alice")
        assert any("内部并购保密" in h["text"] for h in alice_hits)

        with engine.connect() as conn:
            doc_id = conn.execute(
                text("SELECT doc_id FROM kb_pgvector_documents WHERE collection_name = :c LIMIT 1"),
                {"c": collection},
            ).scalar()
        units = kb_reader.units_of_doc(doc_id)
        assert len(units) >= 1
        assert kb_reader.link_entities(units[0]["id"], ["ENT-PG-TEST"]) is True
        assert "ENT-PG-TEST" in kb_writer.units_of_doc(doc_id)[0]["metadata"]["entity_ids"]
    finally:
        _cleanup()
        dispose_db_engines()
