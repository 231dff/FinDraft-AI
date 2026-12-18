"""
可审计哈希链 (Day 22)

参考金融级 Agent 防篡改审计链路设计：
每一步记录 {trace_id, step, agent_name, step_type, input_fp, output_fp, timestamp, prev_hash, curr_hash}，
其中 input_fp / output_fp 使用 SHA-256 指纹替代明文（兼顾隐私与完整性），
curr_hash = sha256(prev_hash + canonical_json(payload)) 形成单向哈希链。
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    select,
    text,
)

from config import PROJECT_ROOT
from utils.db import (
    ensure_schema,
    get_db_engine,
    is_postgres_engine,
    resolve_storage_dsn,
    run_with_sqlite_retry,
)

DEFAULT_AUDIT_LOG = PROJECT_ROOT / "data" / "audit" / "audit_chain.jsonl"
GENESIS_HASH = "0" * 64

_AUDIT_METADATA = MetaData()
_AUDIT_TABLE = Table(
    "audit_chain_entries",
    _AUDIT_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("chain_id", String(128), nullable=False),
    Column("step", Integer, nullable=False),
    Column("trace_id", String(128), nullable=False),
    Column("agent_name", String(128), nullable=False),
    Column("step_type", String(128), nullable=False),
    Column("input_fp", String(64), nullable=False),
    Column("output_fp", String(64), nullable=False),
    Column("metadata_json", Text, nullable=False),
    Column("ts", Float, nullable=False),
    Column("prev_hash", String(64), nullable=False),
    Column("curr_hash", String(64), nullable=False),
    UniqueConstraint("chain_id", "step", name="uq_audit_chain_step"),
    Index("ix_audit_chain_id_step", "chain_id", "step"),
)


def _advisory_lock_key(chain_id: str) -> int:
    digest = hashlib.sha256(f"audit:{chain_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def fingerprint(text: str) -> str:
    """对输入/输出原文生成不可逆 SHA-256 指纹。"""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _compute_curr_hash(prev_hash: str, payload: dict) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()


class AuditChain:
    """单向 SHA-256 哈希链审计日志（支持本地 JSONL 与分布式 SQL / PostgreSQL 后端）。"""

    def __init__(
        self,
        log_path: Optional[Path] = None,
        dsn: Optional[str] = None,
        chain_id: str = "global",
    ):
        self._lock = threading.Lock()
        self._chain_id = chain_id
        self._dsn = resolve_storage_dsn(explicit_dsn=dsn, explicit_path=log_path)
        self._engine = None
        if self._dsn:
            self._engine = get_db_engine(self._dsn)
            ensure_schema(self._engine, "audit_chain_entries", metadata=_AUDIT_METADATA)
            self._path = None
        else:
            self._path = Path(log_path) if log_path else DEFAULT_AUDIT_LOG
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash_and_step(self) -> tuple[str, int]:
        if not self._path or not self._path.exists():
            return GENESIS_HASH, 0
        last_line = ""
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last_line = line.strip()
        if not last_line:
            return GENESIS_HASH, 0
        rec = json.loads(last_line)
        return rec["curr_hash"], int(rec["step"])

    def _build_record(
        self,
        prev_hash: str,
        last_step: int,
        trace_id: str,
        step_type: str,
        input_text: str,
        output_text: str,
        agent_name: str,
        metadata: Optional[dict],
    ) -> dict:
        payload = {
            "trace_id": trace_id,
            "step": last_step + 1,
            "agent_name": agent_name,
            "step_type": step_type,
            "input_fp": fingerprint(input_text),
            "output_fp": fingerprint(output_text),
            "metadata": metadata or {},
            "ts": round(time.time(), 6),
        }
        curr_hash = _compute_curr_hash(prev_hash, payload)
        return {
            **payload,
            "prev_hash": prev_hash,
            "curr_hash": curr_hash,
        }

    def _append_sql(
        self,
        trace_id: str,
        step_type: str,
        input_text: str,
        output_text: str,
        agent_name: str,
        metadata: Optional[dict],
    ) -> dict:
        assert self._engine is not None
        if is_postgres_engine(self._engine):
            lock_key = _advisory_lock_key(self._chain_id)
            with self._engine.begin() as conn:
                conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": lock_key})
                row = conn.execute(
                    select(_AUDIT_TABLE.c.curr_hash, _AUDIT_TABLE.c.step)
                    .where(_AUDIT_TABLE.c.chain_id == self._chain_id)
                    .order_by(_AUDIT_TABLE.c.step.desc())
                    .limit(1)
                ).first()
                prev_hash, last_step = (row[0], int(row[1])) if row else (GENESIS_HASH, 0)
                record = self._build_record(
                    prev_hash, last_step, trace_id, step_type, input_text, output_text, agent_name, metadata
                )
                conn.execute(
                    _AUDIT_TABLE.insert().values(
                        chain_id=self._chain_id,
                        step=record["step"],
                        trace_id=record["trace_id"],
                        agent_name=record["agent_name"],
                        step_type=record["step_type"],
                        input_fp=record["input_fp"],
                        output_fp=record["output_fp"],
                        metadata_json=json.dumps(record["metadata"], ensure_ascii=False, sort_keys=True),
                        ts=record["ts"],
                        prev_hash=record["prev_hash"],
                        curr_hash=record["curr_hash"],
                    )
                )
                return record

        def _sqlite_tx() -> dict:
            raw_conn = self._engine.raw_connection()
            try:
                cur = raw_conn.cursor()
                cur.execute("BEGIN IMMEDIATE")
                cur.execute(
                    "SELECT curr_hash, step FROM audit_chain_entries WHERE chain_id = ? ORDER BY step DESC LIMIT 1",
                    (self._chain_id,),
                )
                row = cur.fetchone()
                prev_hash, last_step = (row[0], int(row[1])) if row else (GENESIS_HASH, 0)
                record = self._build_record(
                    prev_hash, last_step, trace_id, step_type, input_text, output_text, agent_name, metadata
                )
                cur.execute(
                    """
                    INSERT INTO audit_chain_entries
                    (chain_id, step, trace_id, agent_name, step_type, input_fp, output_fp, metadata_json, ts, prev_hash, curr_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self._chain_id,
                        record["step"],
                        record["trace_id"],
                        record["agent_name"],
                        record["step_type"],
                        record["input_fp"],
                        record["output_fp"],
                        json.dumps(record["metadata"], ensure_ascii=False, sort_keys=True),
                        record["ts"],
                        record["prev_hash"],
                        record["curr_hash"],
                    ),
                )
                raw_conn.commit()
                return record
            except Exception:
                raw_conn.rollback()
                raise
            finally:
                raw_conn.close()

        return run_with_sqlite_retry(_sqlite_tx)

    def append_step(
        self,
        trace_id: str,
        step_type: str,
        input_text: str,
        output_text: str,
        agent_name: str = "ReactAgent",
        metadata: Optional[dict] = None,
    ) -> dict:
        """追加一步审计记录，自动衔接 prev_hash 并计算 curr_hash。"""
        with self._lock:
            if self._engine is not None:
                return self._append_sql(trace_id, step_type, input_text, output_text, agent_name, metadata)

            prev_hash, last_step = self._last_hash_and_step()
            record = self._build_record(
                prev_hash, last_step, trace_id, step_type, input_text, output_text, agent_name, metadata
            )
            assert self._path is not None
            with self._path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record


def _verify_records(records: list[dict]) -> dict:
    if not records:
        return {"valid": True, "total_records": 0, "broken_index": None, "reason": "empty"}

    expected_prev = GENESIS_HASH
    count = 0
    for idx, rec in enumerate(records, 1):
        count += 1
        if rec.get("prev_hash") != expected_prev:
            return {
                "valid": False,
                "total_records": count,
                "broken_index": idx,
                "reason": f"第 {idx} 条 prev_hash 不匹配（链断裂）",
            }
        payload = {
            "trace_id": rec.get("trace_id"),
            "step": rec.get("step"),
            "agent_name": rec.get("agent_name"),
            "step_type": rec.get("step_type"),
            "input_fp": rec.get("input_fp"),
            "output_fp": rec.get("output_fp"),
            "metadata": rec.get("metadata", {}),
            "ts": rec.get("ts"),
        }
        recomputed = _compute_curr_hash(expected_prev, payload)
        if rec.get("curr_hash") != recomputed:
            return {
                "valid": False,
                "total_records": count,
                "broken_index": idx,
                "reason": f"第 {idx} 条 curr_hash 校验失败（内容被篡改）",
            }
        expected_prev = rec["curr_hash"]

    return {"valid": True, "total_records": count, "broken_index": None, "reason": "ok"}


def verify_chain(
    log_path: Optional[Path] = None,
    dsn: Optional[str] = None,
    chain_id: str = "global",
) -> dict:
    """
    从头到尾重算哈希链，校验是否存在篡改或断裂。
    Returns:
        {"valid": bool, "total_records": int, "broken_index": int|None, "reason": str}
    """
    resolved_dsn = resolve_storage_dsn(explicit_dsn=dsn, explicit_path=log_path)
    if resolved_dsn:
        engine = get_db_engine(resolved_dsn)
        ensure_schema(engine, "audit_chain_entries", metadata=_AUDIT_METADATA)
        with engine.connect() as conn:
            rows = conn.execute(
                select(_AUDIT_TABLE)
                .where(_AUDIT_TABLE.c.chain_id == chain_id)
                .order_by(_AUDIT_TABLE.c.step.asc(), _AUDIT_TABLE.c.id.asc())
            ).mappings().all()
        records: list[dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            except json.JSONDecodeError as e:
                return {"valid": False, "total_records": len(records) + 1, "broken_index": len(records) + 1, "reason": f"JSON损坏: {e}"}
            records.append(
                {
                    "trace_id": row["trace_id"],
                    "step": row["step"],
                    "agent_name": row["agent_name"],
                    "step_type": row["step_type"],
                    "input_fp": row["input_fp"],
                    "output_fp": row["output_fp"],
                    "metadata": meta,
                    "ts": row["ts"],
                    "prev_hash": row["prev_hash"],
                    "curr_hash": row["curr_hash"],
                }
            )
        return _verify_records(records)

    path = Path(log_path) if log_path else DEFAULT_AUDIT_LOG
    if not path.exists():
        return {"valid": True, "total_records": 0, "broken_index": None, "reason": "empty"}

    expected_prev = GENESIS_HASH
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            count += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                return {"valid": False, "total_records": count, "broken_index": idx, "reason": f"JSON损坏: {e}"}

            if rec.get("prev_hash") != expected_prev:
                return {
                    "valid": False,
                    "total_records": count,
                    "broken_index": idx,
                    "reason": f"第 {idx} 条 prev_hash 不匹配（链断裂）",
                }

            payload = {
                "trace_id": rec.get("trace_id"),
                "step": rec.get("step"),
                "agent_name": rec.get("agent_name"),
                "step_type": rec.get("step_type"),
                "input_fp": rec.get("input_fp"),
                "output_fp": rec.get("output_fp"),
                "metadata": rec.get("metadata", {}),
                "ts": rec.get("ts"),
            }
            recomputed = _compute_curr_hash(expected_prev, payload)
            if rec.get("curr_hash") != recomputed:
                return {
                    "valid": False,
                    "total_records": count,
                    "broken_index": idx,
                    "reason": f"第 {idx} 条 curr_hash 校验失败（内容被篡改）",
                }
            expected_prev = rec["curr_hash"]

    return {"valid": True, "total_records": count, "broken_index": None, "reason": "ok"}


_audit_chain: Optional[AuditChain] = None


def get_audit_chain() -> AuditChain:
    global _audit_chain
    if _audit_chain is None:
        _audit_chain = AuditChain()
    return _audit_chain


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="校验审计哈希链完整性")
    ap.add_argument("--path", default=str(DEFAULT_AUDIT_LOG))
    args = ap.parse_args()
    res = verify_chain(Path(args.path))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    raise SystemExit(0 if res["valid"] else 1)
