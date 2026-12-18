"""Shared SQLAlchemy 2.0 database infrastructure for FinDraft AI Tier 2 distributed storage.

Supports:
- PostgreSQL (recommended in multi-Pod production / Docker Compose, with ``pgvector``)
- SQLite WAL mode (zero-external-driver local multi-thread / multi-process fallback)
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TypeVar

from sqlalchemy import MetaData, create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

_ENGINES: dict[str, Engine] = {}
_ENGINE_LOCK = threading.Lock()
_SCHEMA_INIT_LOCK = threading.Lock()
_INITIALIZED_SCHEMAS: set[tuple[int, str]] = set()

T = TypeVar("T")


def normalize_db_url(dsn: str) -> str:
    """Normalize PostgreSQL and SQLite DSNs for SQLAlchemy 2.0."""
    cleaned = (dsn or "").strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def get_db_engine(dsn: str) -> Engine:
    """Get or create a cached SQLAlchemy Engine for ``dsn``."""
    url = normalize_db_url(dsn)
    with _ENGINE_LOCK:
        existing = _ENGINES.get(url)
        if existing is not None:
            return existing

        if url.startswith("sqlite"):
            engine = create_engine(
                url,
                future=True,
                connect_args={"check_same_thread": False, "timeout": 30},
            )

            @event.listens_for(engine, "connect")
            def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA synchronous=NORMAL")
                    cursor.execute("PRAGMA busy_timeout=5000")
                finally:
                    cursor.close()
        else:
            engine = create_engine(
                url,
                future=True,
                pool_pre_ping=True,
                pool_size=10,
                max_overflow=20,
            )

        _ENGINES[url] = engine
        return engine


def is_postgres_engine(engine: Engine) -> bool:
    """Return True if engine uses PostgreSQL dialect."""
    return engine.dialect.name == "postgresql"


def is_sqlite_engine(engine: Engine) -> bool:
    """Return True if engine uses SQLite dialect."""
    return engine.dialect.name == "sqlite"


def dispose_db_engines() -> None:
    """Dispose all cached SQLAlchemy engines and clear the cache."""
    with _SCHEMA_INIT_LOCK:
        _INITIALIZED_SCHEMAS.clear()
    with _ENGINE_LOCK:
        for engine in _ENGINES.values():
            try:
                engine.dispose()
            except Exception:
                pass
        _ENGINES.clear()


def ensure_schema(
    engine: Engine,
    schema_key: str,
    metadata: Optional[MetaData] = None,
    extra_ddl: Optional[Sequence[str]] = None,
) -> None:
    """Serialize DDL initialization across threads and distributed PostgreSQL Pods."""
    cache_key = (id(engine), schema_key)
    with _SCHEMA_INIT_LOCK:
        if cache_key in _INITIALIZED_SCHEMAS:
            return

        def _init() -> None:
            with engine.begin() as conn:
                if is_postgres_engine(engine):
                    lock_id = int.from_bytes(
                        hashlib.sha256(f"schema:{schema_key}".encode("utf-8")).digest()[:8],
                        "big",
                        signed=True,
                    )
                    conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": lock_id})
                if metadata is not None:
                    metadata.create_all(conn, checkfirst=True)
                if extra_ddl:
                    for stmt in extra_ddl:
                        conn.execute(text(stmt))

        run_with_sqlite_retry(_init)
        _INITIALIZED_SCHEMAS.add(cache_key)


def run_with_sqlite_retry(fn: Callable[[], T], max_attempts: int = 12, base_delay: float = 0.015) -> T:
    """Retry short SQLite ``database is locked`` / ``busy`` OperationalErrors."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt + 1 < max_attempts:
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
    raise RuntimeError("Unreachable sqlite retry exit")


def _sqlite_dsn_from_path(path_str: str) -> str:
    if path_str == ":memory:":
        return "sqlite:///:memory:"
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.resolve().as_posix()}"


def _env_or_cfg(env_key: str, cfg_attr: str, default: str = "") -> str:
    val = os.getenv(env_key)
    if val is not None and val.strip() != "":
        return val.strip()
    try:
        from config import get_agent_config

        cfg_val = getattr(get_agent_config(), cfg_attr, default)
        return str(cfg_val).strip() if cfg_val is not None else default
    except Exception:
        return default


def resolve_storage_dsn(
    explicit_dsn: Optional[str] = None,
    explicit_path: Optional[Any] = None,
) -> Optional[str]:
    """Resolve the relational DSN for state stores, or None for local JSON/JSONL mode.

    When ``explicit_dsn`` is provided, it always enables the SQL backend.
    When ``explicit_path`` is provided (e.g., unit tests passing ``tmp_path``)
    and ``explicit_dsn`` is None, returns None to keep local file isolation.
    """
    if explicit_dsn:
        return explicit_dsn
    if explicit_path is not None:
        return None

    backend = _env_or_cfg("STORAGE_BACKEND", "storage_backend", "json").lower()
    if backend in ("", "json", "file"):
        return None

    postgres_dsn = _env_or_cfg("POSTGRES_DSN", "postgres_dsn", "")
    if backend in ("postgres", "postgresql"):
        if not postgres_dsn:
            raise ValueError("STORAGE_BACKEND=postgres requires POSTGRES_DSN to be configured")
        return postgres_dsn

    if backend == "sqlite":
        sqlite_path = _env_or_cfg("STORAGE_SQLITE_PATH", "storage_sqlite_path", "./data/findraft.db")
        return _sqlite_dsn_from_path(sqlite_path)

    return None


def resolve_rag_backend(
    explicit_backend: Optional[str] = None,
    explicit_dsn: Optional[str] = None,
    explicit_persist_dir: Optional[Any] = None,
    in_memory: bool = False,
) -> tuple[str, Optional[str]]:
    """Resolve ``(backend_name, dsn)`` for ``KnowledgeBase``."""
    if explicit_dsn:
        inferred = explicit_backend
        if not inferred:
            norm = normalize_db_url(explicit_dsn)
            inferred = "pgvector" if norm.startswith("postgresql") else "sql"
        return inferred.lower(), explicit_dsn

    if explicit_backend:
        backend = explicit_backend.lower()
        if backend == "pgvector":
            dsn = _env_or_cfg("POSTGRES_DSN", "postgres_dsn", "")
            if not dsn:
                raise ValueError("RAG backend 'pgvector' requires dsn or POSTGRES_DSN")
            return "pgvector", dsn
        if backend == "sql":
            dsn = resolve_storage_dsn(explicit_dsn=None, explicit_path=None)
            if not dsn:
                sqlite_path = _env_or_cfg("STORAGE_SQLITE_PATH", "storage_sqlite_path", "./data/findraft.db")
                dsn = _sqlite_dsn_from_path(sqlite_path)
            return "sql", dsn
        return backend, None

    if in_memory or explicit_persist_dir is not None:
        return "json", None

    backend = _env_or_cfg("RAG_BACKEND", "rag_backend", "json").lower()
    if backend == "pgvector":
        dsn = _env_or_cfg("POSTGRES_DSN", "postgres_dsn", "")
        if not dsn:
            raise ValueError("RAG_BACKEND=pgvector requires POSTGRES_DSN")
        return "pgvector", dsn
    if backend == "sql":
        dsn = resolve_storage_dsn(explicit_dsn=None, explicit_path=None)
        if not dsn:
            sqlite_path = _env_or_cfg("STORAGE_SQLITE_PATH", "storage_sqlite_path", "./data/findraft.db")
            dsn = _sqlite_dsn_from_path(sqlite_path)
        return "sql", dsn
    return backend or "json", None
