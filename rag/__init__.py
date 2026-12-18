"""
智能搜索助手 — RAG 知识库

基于《深入理解 AI Agent》第3章：
- 文档分块（Chunking，3.2.1）
- 混合检索（稠密/哈希特征 + 关键词精确匹配，3.2.4）
- 时效治理（3.3.3）：文档带 timestamp 元数据，检索时按新鲜度加权/过滤

技术选型（生产级、零原生扩展冲突）：
- 默认存储：纯 Python JSON 持久化（无二进制扩展，与 langchain 等共存无 segfault 风险）
- 向量化：默认确定性哈希特征（离线可用）；可选 sentence-transformers（需 RAG_USE_TRANSFORMERS=1 且模型已缓存）
- 可选后端：RAG_BACKEND=chroma 时启用 ChromaDB（需自行确认环境无扩展冲突）
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    and_,
    func,
    or_,
    select,
    text,
    update,
)

from config import PROJECT_ROOT
from utils.db import (
    ensure_schema,
    get_db_engine,
    is_postgres_engine,
    resolve_rag_backend,
    run_with_sqlite_retry,
)

_KB_METADATA = MetaData()
_KB_SQL_TABLE = Table(
    "kb_documents",
    _KB_METADATA,
    Column("id", String(64), primary_key=True),
    Column("collection_name", String(128), primary_key=True),
    Column("doc_id", String(64), nullable=False, default="", index=True),
    Column("access_level", String(32), nullable=False, default="public", index=True),
    Column("owner_id", String(128), nullable=False, default="", index=True),
    Column("doc_timestamp", Float, nullable=True, index=True),
    Column("embedding_dim", Integer, nullable=False),
    Column("embedding_blob", LargeBinary, nullable=False),
    Column("text", Text, nullable=False),
    Column("metadata_json", Text, nullable=False),
    Index("ix_kb_col_access", "collection_name", "access_level"),
)


def _pack_vector(vec: list[float]) -> bytes:
    """将 float 列表紧凑打包为小端 float32 BLOB（1024 维仅 4 KiB）。"""
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def _unpack_vector(blob: bytes) -> list[float]:
    if not blob:
        return []
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def _parse_iso_timestamp(ts: Any) -> Optional[float]:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except (ValueError, TypeError):
        return None


def _format_pgvector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


def build_pgvector_ddl_statements(dim: int = 1024) -> list[str]:
    """生成 PostgreSQL pgvector 扩展、表结构、Payload 索引与 HNSW 向量索引 DDL。"""
    safe_dim = max(1, int(dim))
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"""
        CREATE TABLE IF NOT EXISTS kb_pgvector_documents (
            id VARCHAR(64) NOT NULL,
            collection_name VARCHAR(128) NOT NULL,
            doc_id VARCHAR(64) NOT NULL DEFAULT '',
            access_level VARCHAR(32) NOT NULL DEFAULT 'public',
            owner_id VARCHAR(128) NOT NULL DEFAULT '',
            doc_timestamp DOUBLE PRECISION,
            embedding vector({safe_dim}) NOT NULL,
            text TEXT NOT NULL,
            metadata_json JSONB NOT NULL,
            PRIMARY KEY (id, collection_name)
        )
        """.strip(),
        "CREATE INDEX IF NOT EXISTS ix_kb_pgv_col_doc ON kb_pgvector_documents (collection_name, doc_id)",
        "CREATE INDEX IF NOT EXISTS ix_kb_pgv_col_access ON kb_pgvector_documents (collection_name, access_level)",
        "CREATE INDEX IF NOT EXISTS ix_kb_pgv_meta_gin ON kb_pgvector_documents USING gin (metadata_json)",
        "CREATE INDEX IF NOT EXISTS ix_kb_pgv_hnsw ON kb_pgvector_documents USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)",
    ]


def build_pgvector_search_sql(
    collection_name: str,
    query_vec: list[float],
    candidate_k: int,
    max_age_days: Optional[int] = None,
    user_id: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> tuple[str, dict[str, Any]]:
    """
    生成带 SQL Payload Pre-filtering（时间窗口 + ACL 下推）的 pgvector HNSW 余弦检索 SQL。
    """
    clauses = ["collection_name = :collection_name"]
    params: dict[str, Any] = {
        "collection_name": collection_name,
        "qvec": _format_pgvector_literal(query_vec),
        "candidate_k": max(1, int(candidate_k)),
    }

    if max_age_days is not None:
        ref_now = time.time() if now_ts is None else now_ts
        params["min_ts"] = ref_now - float(max_age_days) * 86400.0
        clauses.append("(doc_timestamp IS NULL OR doc_timestamp >= :min_ts)")

    if not user_id:
        clauses.append("access_level NOT IN ('restricted', 'confidential', 'private')")
        clauses.append(
            "(jsonb_typeof(metadata_json->'allowed_users') IS DISTINCT FROM 'array' "
            "OR jsonb_array_length(metadata_json->'allowed_users') = 0)"
        )
    else:
        params["user_id"] = user_id
        params["user_id_json"] = json.dumps([user_id], ensure_ascii=False)
        clauses.append(
            "(access_level NOT IN ('restricted', 'confidential', 'private') "
            "OR owner_id = :user_id "
            "OR (metadata_json->'allowed_users') @> CAST(:user_id_json AS jsonb))"
        )

    where_sql = " AND ".join(clauses)
    sql = (
        "SELECT id, text, metadata_json, 1.0 - (embedding <=> CAST(:qvec AS vector)) AS similarity "
        f"FROM kb_pgvector_documents WHERE {where_sql} "
        "ORDER BY embedding <=> CAST(:qvec AS vector) LIMIT :candidate_k"
    )
    return sql, params


def _compute_hybrid_score(
    text_body: str,
    meta: dict,
    similarity: float,
    query_terms: set[str],
    now: float,
    freshness_bias: bool,
    max_age_days: Optional[int],
) -> Optional[float]:
    keyword_bonus = 0.0
    doc_lower = text_body.lower()
    for term in query_terms:
        if term in doc_lower:
            keyword_bonus += 0.05
    keyword_bonus = min(keyword_bonus, 0.15)

    freshness = 0.0
    ts = meta.get("timestamp", "")
    if ts:
        try:
            age_days = (now - datetime.fromisoformat(ts).timestamp()) / 86400.0
            if max_age_days is not None and age_days > max_age_days:
                return None
            if freshness_bias:
                freshness = 0.1 * (0.5 ** (age_days / 30.0))
        except (ValueError, TypeError):
            pass

    return round(similarity + keyword_bonus + freshness, 4)

# 惰性导入重依赖，避免未安装时影响核心路径
_embedder = None
_embedder_unavailable = False

_DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


# ============================================================
# Embedding 封装（优先复用本地 models/bge-m3 共享单例，离线降级为哈希特征）
# ============================================================
def get_embedder():
    """
    获取 RAG 向量化模型：
    - RAG_USE_TRANSFORMERS=0/false/off：显式禁用模型，走 256 维确定性哈希特征
    - 默认 ("auto") 或 "1"/"true"：优先复用 utils.embeddings 中的本地 BGE-M3 共享单例，
      不可用时自动降级为 256 维哈希特征（绝不阻断服务）
    """
    global _embedder, _embedder_unavailable
    flag = os.environ.get("RAG_USE_TRANSFORMERS", "auto").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return None

    if _embedder is not None:
        return _embedder
    if _embedder_unavailable:
        return None

    try:
        from utils.embeddings import get_shared_embedder
        model = get_shared_embedder()
        if model is not None:
            _embedder = model
            return _embedder
    except Exception:
        pass

    if flag in ("1", "true", "on", "yes"):
        model_name = os.environ.get("EMBEDDING_MODEL", _DEFAULT_EMBEDDING_MODEL)
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(model_name, local_files_only=True)
            return _embedder
        except Exception:
            pass

    _embedder_unavailable = True
    _embedder = None
    return None


def _hash_features(text: str, dim: int = 256) -> list[float]:
    """确定性字符 n-gram 哈希特征向量（L2 归一化），语义相近文本有重叠特征。"""
    vec = [0.0] * dim
    text = text.lower()
    for gram_len in (1, 2):
        for i in range(len(text) - gram_len + 1):
            gram = text[i:i + gram_len]
            h = int(hashlib.sha256(gram.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """批量向量化；优先使用本地 BGE-M3（1024 维），不可用时降级为确定性哈希特征向量（256 维）。"""
    if not texts:
        return []
    model = get_embedder()
    if model is not None:
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
    return [_hash_features(t) for t in texts]


def _active_embedding_meta() -> tuple[str, int]:
    """返回当前生效的 embedding 标识与维度。"""
    model = get_embedder()
    if model is not None:
        try:
            dim = int(model.get_sentence_embedding_dimension() or 1024)
        except Exception:
            dim = 1024
        return ("bge-m3", dim)
    return ("hash-256", 256)


def _cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度（向量已归一化时即点积）"""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


# ============================================================
# 知识库核心（纯 Python 持久化，默认后端）
# ============================================================
class KnowledgeBase:
    """
    持久化知识库，支持：
    - add_documents: 写入文档（自动分块 + 向量化 + 元数据）
    - search: 混合检索（向量 + 关键词），按新鲜度加权
    - 时效治理：文档 timestamp 元数据，可设置新鲜度衰减 / 过期过滤

    默认纯 Python JSON 持久化；RAG_BACKEND=chroma 时启用 ChromaDB。
    """

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: str = "knowledge",
        in_memory: bool = False,
        backend: Optional[str] = None,
        dsn: Optional[str] = None,
    ):
        self.in_memory = in_memory
        self.collection_name = collection_name
        self.persist_dir = str(persist_dir or PROJECT_ROOT / "data" / "kb")
        self._store_path = Path(self.persist_dir) / f"{collection_name}.json"

        self._backend, self._dsn = resolve_rag_backend(
            explicit_backend=backend,
            explicit_dsn=dsn,
            explicit_persist_dir=persist_dir,
            in_memory=in_memory,
        )
        self._engine = None
        self._docs: list[dict] = []  # [{id, text, embedding, metadata}]

        if self._backend == "chroma":
            self._init_chroma()
        elif self._backend == "sql":
            self._init_sql()
        elif self._backend == "pgvector":
            self._init_pgvector()
        else:
            self._init_json()

    # ── 后端初始化 ──
    def _init_json(self):
        if not self.in_memory:
            self._store_path.parent.mkdir(parents=True, exist_ok=True)
        self._docs = self._load() if not self.in_memory else []

    def _init_sql(self):
        assert self._dsn
        self._engine = get_db_engine(self._dsn)
        ensure_schema(self._engine, "kb_documents", metadata=_KB_METADATA)

    def _init_pgvector(self):
        assert self._dsn
        self._engine = get_db_engine(self._dsn)
        if not is_postgres_engine(self._engine):
            raise ValueError("pgvector 后端必须连接 PostgreSQL 数据库")
        _, emb_dim = _active_embedding_meta()
        ensure_schema(
            self._engine,
            f"kb_pgvector_documents:{emb_dim}",
            extra_ddl=build_pgvector_ddl_statements(dim=emb_dim),
        )

    def _init_chroma(self):
        import chromadb
        global _chroma_client
        if self.in_memory:
            self._client = chromadb.Client()
        else:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            if _chroma_client is None:
                _chroma_client = chromadb.PersistentClient(path=self.persist_dir)
            self._client = _chroma_client
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def _load(self) -> list[dict]:
        if self._store_path.exists():
            try:
                return json.loads(self._store_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save(self):
        if not self.in_memory:
            self._store_path.write_text(
                json.dumps(self._docs, ensure_ascii=False), encoding="utf-8"
            )

    # ── 分块 ──
    _SENT_END = re.compile(r"(?<=[。！？.!?])\s*")

    @classmethod
    def _split_sentences(cls, text: str) -> list[str]:
        """按句末标点切分，保留标点（语义分块的最小单位）"""
        parts = cls._SENT_END.split(text)
        return [p for p in parts if p.strip()]

    @classmethod
    def _chunk_text_semantic(cls, text: str, max_unit_chars: int = 800) -> list[str]:
        """
        语义完整分块：按「空行段落 → 句子边界」逐级切分，绝不拦腰断句。
        保留每个单元的语义完整性；小于阈值的文档作为单一完整单元存储。
        仅在单句本身超限（超长无标点文本）时才硬切。
        """
        if not text:
            return []
        if len(text) <= max_unit_chars:
            return [text]

        # 第一优先级：按空行分段
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

        units: list[str] = []
        buf = ""
        for para in paragraphs:
            # 段落内过长时，进一步按句切分
            pieces = cls._split_sentences(para) if len(para) > max_unit_chars else [para]
            for piece in pieces:
                if not piece.strip():
                    continue
                if buf and len(buf) + len(piece) + 1 > max_unit_chars:
                    units.append(buf)
                    buf = piece
                else:
                    buf = f"{buf}\n{piece}" if buf else piece
                # 单片段本身超限（罕见）→ 硬切兜底
                while len(buf) > max_unit_chars:
                    units.append(buf[:max_unit_chars])
                    buf = buf[max_unit_chars:]
        if buf:
            units.append(buf)
        return units

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        """旧版固定字符滑动分块（保留向后兼容；生产路径已改用 _chunk_text_semantic）"""
        if not text:
            return []
        if len(text) <= chunk_size:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - overlap
        return chunks

    @staticmethod
    def _doc_id(text: str, salt: str = "") -> str:
        return hashlib.sha256((text + salt).encode("utf-8")).hexdigest()[:32]

    # ── 写入 ──
    def add_documents(
        self,
        documents: list[str],
        metadatas: Optional[list[dict]] = None,
        source: str = "manual",
    ) -> int:
        """
        批量写入文档。metadatas 可含 timestamp（ISO）用于时效治理。

        采用语义完整分块（绝不拦腰断句），每个单元附带结构化元数据：
        - unit_index: 该单元在原文中的顺序
        - doc_id: 同一文档多单元共享（便于整篇取回）
        - entity_ids: 关联的知识图谱实体（由 StructuredIndex 回填）
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        pending_units: list[tuple[str, str, dict]] = []

        for i, doc in enumerate(documents):
            meta = dict(metadatas[i]) if metadatas and i < len(metadatas) else {}
            meta.setdefault("timestamp", now_iso)
            meta.setdefault("source", source)

            doc_id = self._doc_id(doc, source)
            units = self._chunk_text_semantic(doc)
            for idx, unit in enumerate(units):
                unit_meta = dict(meta)
                unit_meta.setdefault("unit_index", idx)
                unit_meta.setdefault("doc_id", doc_id)
                unit_meta.setdefault("entity_ids", [])
                uid = self._doc_id(unit, meta.get("timestamp", ""))
                pending_units.append((uid, unit, unit_meta))

        if not pending_units:
            return 0

        # 一次性批量向量化（BGE-M3 下比逐条 encode 快数倍）
        emb_model_name, emb_dim = _active_embedding_meta()
        vectors = _embed_texts([u[1] for u in pending_units])
        entries = []
        for (uid, unit, unit_meta), vec in zip(pending_units, vectors):
            unit_meta["embedding_model"] = emb_model_name
            unit_meta["embedding_dim"] = len(vec) if vec else emb_dim
            entries.append({
                "id": uid,
                "text": unit,
                "embedding": vec,
                "metadata": unit_meta,
            })

        if self._backend == "chroma":
            self._collection.add(
                ids=[e["id"] for e in entries],
                documents=[e["text"] for e in entries],
                embeddings=[e["embedding"] for e in entries],
                metadatas=[e["metadata"] for e in entries],
            )
        elif self._backend == "sql":
            assert self._engine is not None

            def _insert_sql() -> None:
                assert self._engine is not None
                ids = [e["id"] for e in entries]
                with self._engine.begin() as conn:
                    existing_ids = set(
                        conn.execute(
                            select(_KB_SQL_TABLE.c.id).where(
                                and_(
                                    _KB_SQL_TABLE.c.collection_name == self.collection_name,
                                    _KB_SQL_TABLE.c.id.in_(ids),
                                )
                            )
                        ).scalars().all()
                    )
                    rows = []
                    for e in entries:
                        if e["id"] in existing_ids:
                            continue
                        existing_ids.add(e["id"])
                        meta = e["metadata"]
                        rows.append(
                            {
                                "id": e["id"],
                                "collection_name": self.collection_name,
                                "doc_id": str(meta.get("doc_id") or ""),
                                "access_level": str(meta.get("access_level") or "public").lower(),
                                "owner_id": str(meta.get("owner_id") or ""),
                                "doc_timestamp": _parse_iso_timestamp(meta.get("timestamp")),
                                "embedding_dim": len(e["embedding"]),
                                "embedding_blob": _pack_vector(e["embedding"]),
                                "text": e["text"],
                                "metadata_json": json.dumps(meta, ensure_ascii=False),
                            }
                        )
                    if rows:
                        conn.execute(_KB_SQL_TABLE.insert(), rows)

            run_with_sqlite_retry(_insert_sql)
        elif self._backend == "pgvector":
            assert self._engine is not None
            with self._engine.begin() as conn:
                for e in entries:
                    meta = e["metadata"]
                    conn.execute(
                        text(
                            """
                            INSERT INTO kb_pgvector_documents
                            (id, collection_name, doc_id, access_level, owner_id, doc_timestamp, embedding, text, metadata_json)
                            VALUES
                            (:id, :collection_name, :doc_id, :access_level, :owner_id, :doc_timestamp,
                             CAST(:embedding AS vector), :text, CAST(:metadata_json AS jsonb))
                            ON CONFLICT (id, collection_name) DO NOTHING
                            """
                        ),
                        {
                            "id": e["id"],
                            "collection_name": self.collection_name,
                            "doc_id": str(meta.get("doc_id") or ""),
                            "access_level": str(meta.get("access_level") or "public").lower(),
                            "owner_id": str(meta.get("owner_id") or ""),
                            "doc_timestamp": _parse_iso_timestamp(meta.get("timestamp")),
                            "embedding": _format_pgvector_literal(e["embedding"]),
                            "text": e["text"],
                            "metadata_json": json.dumps(meta, ensure_ascii=False),
                        },
                    )
        else:
            existing_ids = {d["id"] for d in self._docs}
            new_entries = [e for e in entries if e["id"] not in existing_ids]
            self._docs.extend(new_entries)
            self._save()
        return len(entries)

    # ── 访问控制过滤（Day 19: 排序前过滤，防止越权文档进入候选集） ──
    @staticmethod
    def _is_authorized(
        meta: dict,
        user_id: Optional[str] = None,
        user_roles: Optional[list[str]] = None,
    ) -> bool:
        """在打分排序前执行元数据 ACL 检查。未配置权限字段的公开文档默认放行。"""
        allowed_users = meta.get("allowed_users")
        allowed_roles = meta.get("allowed_roles")
        owner_id = meta.get("owner_id")
        access_level = str(meta.get("access_level", "public")).lower()

        if isinstance(allowed_users, list) and len(allowed_users) > 0:
            if not user_id or user_id not in allowed_users:
                return False

        if isinstance(allowed_roles, list) and len(allowed_roles) > 0:
            roles_set = set(user_roles or [])
            if "public" not in allowed_roles and not (roles_set & set(allowed_roles)):
                return False

        if access_level in ("restricted", "confidential", "private"):
            if owner_id:
                if user_id != owner_id and not (isinstance(allowed_users, list) and user_id in allowed_users):
                    return False
            elif not (isinstance(allowed_users, list) and user_id in allowed_users):
                return False

        return True

    def reindex_embeddings(self) -> int:
        """用当前生效的向量化模型（如 BGE-M3 1024 维）重建知识库中全部文档的向量。"""
        if self._backend == "chroma":
            return 0

        if self._backend == "sql":
            assert self._engine is not None

            def _reindex_sql() -> int:
                assert self._engine is not None
                with self._engine.begin() as conn:
                    rows = conn.execute(
                        select(_KB_SQL_TABLE.c.id, _KB_SQL_TABLE.c.text, _KB_SQL_TABLE.c.metadata_json).where(
                            _KB_SQL_TABLE.c.collection_name == self.collection_name
                        )
                    ).all()
                    if not rows:
                        return 0
                    emb_model_name, _ = _active_embedding_meta()
                    vectors = _embed_texts([r[1] for r in rows])
                    for (uid, _txt, meta_raw), vec in zip(rows, vectors):
                        meta = json.loads(meta_raw) if meta_raw else {}
                        meta["embedding_model"] = emb_model_name
                        meta["embedding_dim"] = len(vec)
                        conn.execute(
                            update(_KB_SQL_TABLE)
                            .where(
                                and_(
                                    _KB_SQL_TABLE.c.collection_name == self.collection_name,
                                    _KB_SQL_TABLE.c.id == uid,
                                )
                            )
                            .values(
                                embedding_dim=len(vec),
                                embedding_blob=_pack_vector(vec),
                                metadata_json=json.dumps(meta, ensure_ascii=False),
                            )
                        )
                    return len(rows)

            return run_with_sqlite_retry(_reindex_sql)

        if self._backend == "pgvector":
            assert self._engine is not None
            with self._engine.begin() as conn:
                rows = conn.execute(
                    text("SELECT id, text, metadata_json FROM kb_pgvector_documents WHERE collection_name = :c"),
                    {"c": self.collection_name},
                ).all()
                if not rows:
                    return 0
                emb_model_name, _ = _active_embedding_meta()
                vectors = _embed_texts([r[1] for r in rows])
                for (uid, _txt, meta_raw), vec in zip(rows, vectors):
                    meta = meta_raw if isinstance(meta_raw, dict) else (json.loads(meta_raw) if meta_raw else {})
                    meta["embedding_model"] = emb_model_name
                    meta["embedding_dim"] = len(vec)
                    conn.execute(
                        text(
                            "UPDATE kb_pgvector_documents SET embedding = CAST(:v AS vector), "
                            "metadata_json = CAST(:m AS jsonb) WHERE collection_name = :c AND id = :id"
                        ),
                        {
                            "v": _format_pgvector_literal(vec),
                            "m": json.dumps(meta, ensure_ascii=False),
                            "c": self.collection_name,
                            "id": uid,
                        },
                    )
                return len(rows)

        if not self._docs:
            return 0
        emb_model_name, _ = _active_embedding_meta()
        vectors = _embed_texts([d["text"] for d in self._docs])
        for d, vec in zip(self._docs, vectors):
            d["embedding"] = vec
            meta = d.setdefault("metadata", {})
            meta["embedding_model"] = emb_model_name
            meta["embedding_dim"] = len(vec)
        self._save()
        return len(self._docs)

    # ── 混合检索 ──
    def search(
        self,
        query: str,
        top_k: int = 5,
        freshness_bias: bool = True,
        max_age_days: Optional[int] = None,
        user_id: Optional[str] = None,
        user_roles: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        混合检索：权限前置过滤 → 向量相似度 + 关键词加分 + 新鲜度衰减。
        若检测到历史向量维度与当前模型不一致（如旧 256 维哈希切换到 1024 维 BGE-M3），
        自动批量重建索引并持久化，防止静默退化为 0 分。
        Returns: [{"text", "score", "metadata"}, ...]
        """
        if self._backend == "chroma":
            return self._search_chroma(
                query, top_k, freshness_bias, max_age_days,
                user_id=user_id, user_roles=user_roles,
            )
        if self._backend == "sql":
            return self._search_sql(
                query, top_k, freshness_bias, max_age_days,
                user_id=user_id, user_roles=user_roles,
            )
        if self._backend == "pgvector":
            return self._search_pgvector(
                query, top_k, freshness_bias, max_age_days,
                user_id=user_id, user_roles=user_roles,
            )

        if not self._docs:
            return []

        query_embedding = _embed_texts([query])[0]
        target_dim = len(query_embedding)
        if any(len(d.get("embedding", [])) != target_dim for d in self._docs):
            self.reindex_embeddings()
        query_terms = {t for t in query.lower().split() if len(t) >= 2}
        now = time.time()

        scored: list[dict] = []
        for d in self._docs:
            meta = d.get("metadata", {}) or {}
            # 排序前权限过滤（Lloyds 实践：防止未授权文档进入候选集）
            if not self._is_authorized(meta, user_id=user_id, user_roles=user_roles):
                continue
            similarity = _cosine(query_embedding, d.get("embedding", []))
            total = _compute_hybrid_score(
                d["text"], meta, similarity, query_terms, now, freshness_bias, max_age_days
            )
            if total is None:
                continue
            scored.append({
                "text": d["text"],
                "score": total,
                "metadata": meta,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _search_sql(
        self,
        query: str,
        top_k: int,
        freshness_bias: bool,
        max_age_days: Optional[int],
        user_id: Optional[str] = None,
        user_roles: Optional[list[str]] = None,
    ) -> list[dict]:
        assert self._engine is not None
        query_embedding = _embed_texts([query])[0]
        target_dim = len(query_embedding)
        now = time.time()

        def _fetch_rows() -> list[tuple[str, bytes, str]]:
            assert self._engine is not None
            clauses = [_KB_SQL_TABLE.c.collection_name == self.collection_name]
            if max_age_days is not None:
                cutoff = now - float(max_age_days) * 86400.0
                clauses.append(or_(_KB_SQL_TABLE.c.doc_timestamp.is_(None), _KB_SQL_TABLE.c.doc_timestamp >= cutoff))
            if not user_id:
                clauses.append(_KB_SQL_TABLE.c.access_level.notin_(("restricted", "confidential", "private")))

            with self._engine.connect() as conn:
                mismatch = conn.execute(
                    select(_KB_SQL_TABLE.c.id)
                    .where(
                        and_(
                            _KB_SQL_TABLE.c.collection_name == self.collection_name,
                            _KB_SQL_TABLE.c.embedding_dim != target_dim,
                        )
                    )
                    .limit(1)
                ).first()
                if mismatch is not None:
                    self.reindex_embeddings()
                return conn.execute(
                    select(
                        _KB_SQL_TABLE.c.text,
                        _KB_SQL_TABLE.c.embedding_blob,
                        _KB_SQL_TABLE.c.metadata_json,
                    ).where(and_(*clauses))
                ).all()

        rows = run_with_sqlite_retry(_fetch_rows)
        if not rows:
            return []

        query_terms = {t for t in query.lower().split() if len(t) >= 2}
        scored: list[dict] = []
        for text_body, blob, meta_raw in rows:
            meta = json.loads(meta_raw) if meta_raw else {}
            if not self._is_authorized(meta, user_id=user_id, user_roles=user_roles):
                continue
            vec = _unpack_vector(blob)
            similarity = _cosine(query_embedding, vec)
            total = _compute_hybrid_score(
                text_body, meta, similarity, query_terms, now, freshness_bias, max_age_days
            )
            if total is None:
                continue
            scored.append({"text": text_body, "score": total, "metadata": meta})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _search_pgvector(
        self,
        query: str,
        top_k: int,
        freshness_bias: bool,
        max_age_days: Optional[int],
        user_id: Optional[str] = None,
        user_roles: Optional[list[str]] = None,
    ) -> list[dict]:
        assert self._engine is not None
        query_embedding = _embed_texts([query])[0]
        now = time.time()
        sql, params = build_pgvector_search_sql(
            collection_name=self.collection_name,
            query_vec=query_embedding,
            candidate_k=max(top_k * 3, 15),
            max_age_days=max_age_days,
            user_id=user_id,
            now_ts=now,
        )
        with self._engine.connect() as conn:
            rows = conn.execute(text(sql), params).all()

        query_terms = {t for t in query.lower().split() if len(t) >= 2}
        scored: list[dict] = []
        for _uid, text_body, meta_raw, similarity in rows:
            meta = meta_raw if isinstance(meta_raw, dict) else (json.loads(meta_raw) if meta_raw else {})
            if not self._is_authorized(meta, user_id=user_id, user_roles=user_roles):
                continue
            total = _compute_hybrid_score(
                text_body, meta, float(similarity), query_terms, now, freshness_bias, max_age_days
            )
            if total is None:
                continue
            scored.append({"text": text_body, "score": total, "metadata": meta})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _search_chroma(
        self,
        query,
        top_k,
        freshness_bias,
        max_age_days,
        user_id: Optional[str] = None,
        user_roles: Optional[list[str]] = None,
    ) -> list[dict]:
        if self._collection.count() == 0:
            return []
        query_embedding = _embed_texts([query])[0]
        n_results = min(max(top_k * 3, 10), self._collection.count())
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        docs = result["documents"][0] if result["documents"] else []
        metas = result["metadatas"][0] if result["metadatas"] else []
        dists = result["distances"][0] if result["distances"] else []
        now = time.time()
        query_terms = {t for t in query.lower().split() if len(t) >= 2}
        scored = []
        for i, doc in enumerate(docs):
            meta = metas[i] or {}
            if not self._is_authorized(meta, user_id=user_id, user_roles=user_roles):
                continue
            similarity = 1.0 - float(dists[i])
            total = _compute_hybrid_score(
                doc, meta, similarity, query_terms, now, freshness_bias, max_age_days
            )
            if total is None:
                continue
            scored.append({"text": doc, "score": total, "metadata": meta})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    # ── 结构化索引辅助 ──
    def units_of_doc(self, doc_id: str) -> list[dict]:
        """返回同一文档（doc_id）的所有分块单元，供 StructuredIndex 回填实体 id。"""
        if self._backend == "sql":
            assert self._engine is not None

            def _q() -> list[dict]:
                assert self._engine is not None
                with self._engine.connect() as conn:
                    rows = conn.execute(
                        select(_KB_SQL_TABLE.c.id, _KB_SQL_TABLE.c.text, _KB_SQL_TABLE.c.metadata_json).where(
                            and_(
                                _KB_SQL_TABLE.c.collection_name == self.collection_name,
                                _KB_SQL_TABLE.c.doc_id == doc_id,
                            )
                        )
                    ).all()
                return [
                    {"id": uid, "text": txt, "metadata": json.loads(m) if m else {}}
                    for uid, txt, m in rows
                ]

            return run_with_sqlite_retry(_q)

        if self._backend == "pgvector":
            assert self._engine is not None
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text(
                        "SELECT id, text, metadata_json FROM kb_pgvector_documents "
                        "WHERE collection_name = :c AND doc_id = :d"
                    ),
                    {"c": self.collection_name, "d": doc_id},
                ).all()
            return [
                {"id": uid, "text": txt, "metadata": m if isinstance(m, dict) else (json.loads(m) if m else {})}
                for uid, txt, m in rows
            ]

        return [d for d in self._docs if (d.get("metadata") or {}).get("doc_id") == doc_id]

    def link_entities(self, unit_id: str, entity_ids: list[str]) -> bool:
        """
        将知识图谱实体 id 回填到指定单元（按 id 定位，跨后端兼容）。

        Returns:
            True 表示已回填；单元不存在时返回 False。
        """
        if self._backend == "chroma":
            return False  # Chroma 后端不支持原地回填（元数据不可变）

        if self._backend == "sql":
            assert self._engine is not None

            def _upd() -> bool:
                assert self._engine is not None
                with self._engine.begin() as conn:
                    row = conn.execute(
                        select(_KB_SQL_TABLE.c.metadata_json).where(
                            and_(
                                _KB_SQL_TABLE.c.collection_name == self.collection_name,
                                _KB_SQL_TABLE.c.id == unit_id,
                            )
                        )
                    ).first()
                    if row is None:
                        return False
                    meta = json.loads(row[0]) if row[0] else {}
                    meta["entity_ids"] = list(dict.fromkeys(meta.get("entity_ids", []) + list(entity_ids)))
                    conn.execute(
                        update(_KB_SQL_TABLE)
                        .where(
                            and_(
                                _KB_SQL_TABLE.c.collection_name == self.collection_name,
                                _KB_SQL_TABLE.c.id == unit_id,
                            )
                        )
                        .values(metadata_json=json.dumps(meta, ensure_ascii=False))
                    )
                    return True

            return run_with_sqlite_retry(_upd)

        if self._backend == "pgvector":
            assert self._engine is not None
            with self._engine.begin() as conn:
                row = conn.execute(
                    text(
                        "SELECT metadata_json FROM kb_pgvector_documents "
                        "WHERE collection_name = :c AND id = :id"
                    ),
                    {"c": self.collection_name, "id": unit_id},
                ).first()
                if row is None:
                    return False
                meta = row[0] if isinstance(row[0], dict) else (json.loads(row[0]) if row[0] else {})
                meta["entity_ids"] = list(dict.fromkeys(meta.get("entity_ids", []) + list(entity_ids)))
                conn.execute(
                    text(
                        "UPDATE kb_pgvector_documents SET metadata_json = CAST(:m AS jsonb) "
                        "WHERE collection_name = :c AND id = :id"
                    ),
                    {"m": json.dumps(meta, ensure_ascii=False), "c": self.collection_name, "id": unit_id},
                )
                return True

        for d in self._docs:
            if d.get("id") == unit_id:
                meta = d.setdefault("metadata", {})
                merged = list(dict.fromkeys(meta.get("entity_ids", []) + list(entity_ids)))
                meta["entity_ids"] = merged
                self._save()
                return True
        return False

    # ── 便捷：从文件导入 ──
    def add_from_file(self, path: str, source: Optional[str] = None) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        content = p.read_text(encoding="utf-8", errors="ignore")
        meta = {"source": source or p.stem}
        return self.add_documents([content], metadatas=[meta])

    def count(self) -> int:
        if self._backend == "chroma":
            return self._collection.count()
        if self._backend == "sql":
            assert self._engine is not None

            def _cnt() -> int:
                assert self._engine is not None
                with self._engine.connect() as conn:
                    return int(
                        conn.execute(
                            select(func.count()).select_from(_KB_SQL_TABLE).where(
                                _KB_SQL_TABLE.c.collection_name == self.collection_name
                            )
                        ).scalar()
                        or 0
                    )

            return run_with_sqlite_retry(_cnt)
        if self._backend == "pgvector":
            assert self._engine is not None
            with self._engine.connect() as conn:
                return int(
                    conn.execute(
                        text("SELECT COUNT(*) FROM kb_pgvector_documents WHERE collection_name = :c"),
                        {"c": self.collection_name},
                    ).scalar()
                    or 0
                )
        return len(self._docs)


# ============================================================
# 单例
# ============================================================
_kb: Optional[KnowledgeBase] = None


def get_knowledge_base() -> KnowledgeBase:
    """获取知识库单例"""
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb
