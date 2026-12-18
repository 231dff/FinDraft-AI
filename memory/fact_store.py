"""
智能搜索助手 — 语义记忆（长期事实存储与受控状态机）

结合工程不变式重构为受准入/退出闸门约束的跨会话持久层：
- M (`facts`): 正式记忆集合，唯一对模型注入快照可见的持久状态
- C (`candidates`): 候选集合，规则/LLM 抽取结果先落在此处，严禁绕过人工批准进入 M（INV-1 / INV-3）
- P (`delete_proposals`): 删除提案集合，与写入对称，必须人工批准才可执行删除（INV-2）
- T (`tombstones`): 删除前落盘的可恢复副本（INV-5 / INV-6）
- A (`AuditChain`): 单向 SHA-256 只追加决策审计日志（confirm / reject / delete / restore）

同时保留兼容原型的 upsert / delete / clear_user 接口以支持非门控单测与工具直接写入。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from sqlalchemy import Column, Float, Integer, MetaData, String, Table, Text, select, update
from sqlalchemy.exc import IntegrityError

from config import PROJECT_ROOT
from memory.sanitize import sanitize_memory_text
from utils.audit_chain import AuditChain, get_audit_chain
from utils.db import ensure_schema, get_db_engine, resolve_storage_dsn, run_with_sqlite_retry

DecidedBy = Literal["human"]

_FACT_METADATA = MetaData()
_FACT_STATE_TABLE = Table(
    "memory_user_state",
    _FACT_METADATA,
    Column("user_id", String(128), primary_key=True),
    Column("version", Integer, nullable=False, default=1),
    Column("state_json", Text, nullable=False),
    Column("updated_at", Float, nullable=False),
)


def _empty_user_state(now: Optional[float] = None) -> dict:
    ts = time.time() if now is None else now
    return {
        "created_at": ts,
        "updated_at": ts,
        "facts": {},
        "candidates": {},
        "delete_proposals": {},
        "tombstones": {},
    }


def _safe_user_id(user_id: str) -> str:
    """规范化 user_id：仅保留 [a-zA-Z0-9_-]，其余折叠，防路径穿越。"""
    safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in user_id)
    return safe[:64] or "anon"


def _require_human_decision(decided_by: DecidedBy, human_reply: str) -> str:
    """INV-1/2/3 类型级 + 前置校验：拒绝任何非人类或无确认回复的变更。"""
    if decided_by != "human":
        raise ValueError(f"非法的决策者 decided_by={decided_by!r}，仅允许 'human'")
    cleaned = (human_reply or "").strip()
    if not cleaned:
        raise ValueError("必须提供明确的 human_reply 才可执行准入或删除批准")
    return cleaned


def _make_candidate_id(user_id: str, key: str, value: str) -> str:
    digest = hashlib.sha256(f"{user_id}\0{key}\0{value}".encode("utf-8")).hexdigest()[:16]
    return f"cand_{digest}"


def _make_proposal_id(user_id: str, key: str) -> str:
    digest = hashlib.sha256(f"{user_id}\0{key}".encode("utf-8")).hexdigest()[:16]
    return f"del_{digest}"


def _make_tombstone_id(proposal_id: str, key: str) -> str:
    digest = hashlib.sha256(f"{proposal_id}\0{key}".encode("utf-8")).hexdigest()[:16]
    return f"tomb_{digest}"


class FactStore:
    """
    按 user_id 隔离的长期事实存储（线程安全、原子落盘 / CAS 乐观锁分布式后端、人工准入状态机 + Tombstone 可恢复）。
    """

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        audit_chain: Optional[AuditChain] = None,
        tombstone_retention_days: int = 30,
        dsn: Optional[str] = None,
    ):
        self.persist_dir = str(persist_dir or PROJECT_ROOT / "data" / "memory" / "facts")
        self._audit_chain = audit_chain
        self._tombstone_retention_days = max(1, int(tombstone_retention_days))
        self._users: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._dsn = resolve_storage_dsn(explicit_dsn=dsn, explicit_path=persist_dir)
        self._engine = None
        if self._dsn:
            self._engine = get_db_engine(self._dsn)
            ensure_schema(self._engine, "memory_user_state", metadata=_FACT_METADATA)
        else:
            self._load_all()

    # ── 持久化与审计 ──
    def _path(self, user_id: str) -> Path:
        return Path(self.persist_dir) / f"{_safe_user_id(user_id)}.json"

    def _audit(self, step_type: str, user_id: str, target_id: str, detail: dict) -> None:
        chain = self._audit_chain or get_audit_chain()
        chain.append_step(
            trace_id=f"memory:{_safe_user_id(user_id)}",
            step_type=step_type,
            input_text=f"{user_id}:{target_id}",
            output_text=json.dumps(detail, ensure_ascii=False, sort_keys=True),
            agent_name="MemoryGovernance",
            metadata={"user_id": user_id, "target_id": target_id, **detail},
        )

    def _load_all(self) -> None:
        d = Path(self.persist_dir)
        if not d.exists():
            return
        for p in d.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                uid = data.get("user_id", p.stem)
                self._users[uid] = {
                    "created_at": data.get("created_at", time.time()),
                    "updated_at": data.get("updated_at", time.time()),
                    "facts": data.get("facts", {}),
                    "candidates": data.get("candidates", {}),
                    "delete_proposals": data.get("delete_proposals", {}),
                    "tombstones": data.get("tombstones", {}),
                }
            except (json.JSONDecodeError, OSError):
                continue

    def _save(self, user_id: str) -> None:
        d = Path(self.persist_dir)
        d.mkdir(parents=True, exist_ok=True)
        rec = self._users.get(user_id, {})
        payload = {
            "user_id": user_id,
            "created_at": rec.get("created_at", time.time()),
            "updated_at": rec.get("updated_at", time.time()),
            "facts": rec.get("facts", {}),
            "candidates": rec.get("candidates", {}),
            "delete_proposals": rec.get("delete_proposals", {}),
            "tombstones": rec.get("tombstones", {}),
        }
        target = self._path(user_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)

    def _get_or_create(self, user_id: str) -> dict:
        if user_id not in self._users:
            self._users[user_id] = {
                "created_at": time.time(),
                "updated_at": time.time(),
                "facts": {},
                "candidates": {},
                "delete_proposals": {},
                "tombstones": {},
            }
        else:
            rec = self._users[user_id]
            rec.setdefault("candidates", {})
            rec.setdefault("delete_proposals", {})
            rec.setdefault("tombstones", {})
        return self._users[user_id]

    def _normalize_rec(self, data: dict) -> dict:
        now = time.time()
        return {
            "created_at": data.get("created_at", now),
            "updated_at": data.get("updated_at", now),
            "facts": dict(data.get("facts") or {}),
            "candidates": dict(data.get("candidates") or {}),
            "delete_proposals": dict(data.get("delete_proposals") or {}),
            "tombstones": dict(data.get("tombstones") or {}),
        }

    def _read_user(self, user_id: str) -> Optional[dict]:
        if self._engine is None:
            with self._lock:
                rec = self._users.get(user_id)
                return self._normalize_rec(rec) if rec is not None else None

        def _query() -> Optional[dict]:
            assert self._engine is not None
            with self._engine.connect() as conn:
                row = conn.execute(
                    select(_FACT_STATE_TABLE.c.state_json).where(_FACT_STATE_TABLE.c.user_id == user_id)
                ).first()
                if row is None:
                    return None
                return self._normalize_rec(json.loads(row[0]))

        return run_with_sqlite_retry(_query)

    def _mutate_user(
        self,
        user_id: str,
        mutator: Callable[[dict, bool], tuple[bool, Any, Optional[tuple[str, str, dict]]]],
    ) -> Any:
        """
        对单用户状态执行原子变更：
        - JSON 模式：进程内 Lock + 原子文件替换；
        - SQL 模式：基于 ``version`` 列的无锁乐观并发控制（CAS），冲突自动基于最新状态重试，
          仅当提交成功后才追加只追加审计日志。
        """
        audit_info: Optional[tuple[str, str, dict]] = None
        result: Any = None

        if self._engine is None:
            with self._lock:
                existed = user_id in self._users
                rec = self._normalize_rec(self._users[user_id]) if existed else _empty_user_state()
                changed, result, audit_info = mutator(rec, existed)
                if changed:
                    self._users[user_id] = rec
                    self._save(user_id)
            if audit_info is not None:
                self._audit(*audit_info)
            return result

        max_cas_attempts = 32
        for attempt in range(max_cas_attempts):
            cas_won = False

            def _cas_once() -> tuple[bool, Any, Optional[tuple[str, str, dict]], bool]:
                assert self._engine is not None
                try:
                    with self._engine.begin() as conn:
                        row = conn.execute(
                            select(_FACT_STATE_TABLE.c.version, _FACT_STATE_TABLE.c.state_json).where(
                                _FACT_STATE_TABLE.c.user_id == user_id
                            )
                        ).first()
                        if row is None:
                            existed = False
                            version = 0
                            rec = _empty_user_state()
                        else:
                            existed = True
                            version = int(row[0])
                            rec = self._normalize_rec(json.loads(row[1]))

                        changed, res, a_info = mutator(rec, existed)
                        if not changed:
                            return True, res, a_info, False

                        payload_str = json.dumps(
                            {
                                "user_id": user_id,
                                "created_at": rec.get("created_at", time.time()),
                                "updated_at": rec.get("updated_at", time.time()),
                                "facts": rec.get("facts", {}),
                                "candidates": rec.get("candidates", {}),
                                "delete_proposals": rec.get("delete_proposals", {}),
                                "tombstones": rec.get("tombstones", {}),
                            },
                            ensure_ascii=False,
                        )
                        now_ts = float(rec.get("updated_at", time.time()))
                        if not existed:
                            conn.execute(
                                _FACT_STATE_TABLE.insert().values(
                                    user_id=user_id,
                                    version=1,
                                    state_json=payload_str,
                                    updated_at=now_ts,
                                )
                            )
                            return True, res, a_info, True

                        upd = conn.execute(
                            update(_FACT_STATE_TABLE)
                            .where(_FACT_STATE_TABLE.c.user_id == user_id)
                            .where(_FACT_STATE_TABLE.c.version == version)
                            .values(
                                version=version + 1,
                                state_json=payload_str,
                                updated_at=now_ts,
                            )
                        )
                        if upd.rowcount == 1:
                            return True, res, a_info, True
                        return False, None, None, False
                except IntegrityError:
                    return False, None, None, False

            cas_won, result, audit_info, _did_write = run_with_sqlite_retry(_cas_once)
            if cas_won:
                if audit_info is not None:
                    self._audit(*audit_info)
                return result
            time.sleep(min(0.05, 0.002 * (attempt + 1)))

        raise RuntimeError(f"FactStore CAS 冲突重试超限: user_id={user_id}")

    # ── 候选写路径 (C -> 人工批准 -> M) ──
    def propose_candidates(
        self,
        user_id: str,
        facts: list[dict],
        source_session_id: str = "",
    ) -> list[dict]:
        """
        将自动抽取出的事实写入候选池 C（状态 pending），绝不直接进入正式记忆 M。
        由确定性 ID 保证幂等：相同 (user_id, key, value) 重复提名不产生重复实体。
        """
        if not user_id or not facts:
            return []

        def _mutator(rec: dict, _existed: bool) -> tuple[bool, list[dict], None]:
            now = time.time()
            proposed: list[dict] = []
            changed = False
            for f in facts:
                key = (f.get("key") or "").strip()
                value = (f.get("value") or "").strip()
                if not key or not value:
                    continue
                conf = float(f.get("confidence", 0.5))
                cid = _make_candidate_id(user_id, key, value)
                existing = rec["candidates"].get(cid)
                if existing is not None:
                    proposed.append(dict(existing))
                    continue
                cand = {
                    "candidate_id": cid,
                    "key": key,
                    "value": value,
                    "confidence": conf,
                    "status": "pending",
                    "decided_by": "human",
                    "source_session_id": source_session_id or "",
                    "created_at": now,
                }
                rec["candidates"][cid] = cand
                proposed.append(dict(cand))
                changed = True
            if changed:
                rec["updated_at"] = now
            return changed, proposed, None

        return self._mutate_user(user_id, _mutator)

    def list_candidates(self, user_id: str, status: Optional[str] = "pending") -> list[dict]:
        rec = self._read_user(user_id)
        if not rec:
            return []
        items = list(rec.get("candidates", {}).values())
        if status is not None:
            items = [c for c in items if c.get("status") == status]
        items.sort(key=lambda c: (-float(c.get("created_at", 0.0)), str(c.get("candidate_id", ""))))
        return [dict(c) for c in items]

    def approve_candidate(
        self,
        user_id: str,
        candidate_id: str,
        human_reply: str,
        decided_by: DecidedBy = "human",
    ) -> Optional[dict]:
        """INV-1: 仅在人工确认后才允许由 C 转入 M，并写只追加审计日志。"""
        reply = _require_human_decision(decided_by, human_reply)

        def _mutator(rec: dict, existed: bool) -> tuple[bool, Optional[dict], Optional[tuple[str, str, dict]]]:
            if not existed:
                return False, None, None
            cand = rec.get("candidates", {}).get(candidate_id)
            if cand is None:
                return False, None, None
            if cand.get("status") == "confirmed":
                return False, dict(cand), None

            now = time.time()
            rec["facts"][cand["key"]] = {
                "value": cand["value"],
                "confidence": float(cand.get("confidence", 0.5)),
                "updated_at": now,
            }
            cand["status"] = "confirmed"
            cand["decided_by"] = decided_by
            cand["human_reply"] = reply
            cand["decided_at"] = now
            rec["updated_at"] = now
            audit = (
                "memory_candidate_approved",
                user_id,
                candidate_id,
                {"key": cand["key"], "value": cand["value"], "human_reply": reply, "decided_by": decided_by},
            )
            return True, dict(cand), audit

        return self._mutate_user(user_id, _mutator)

    def reject_candidate(
        self,
        user_id: str,
        candidate_id: str,
        human_reply: str,
        decided_by: DecidedBy = "human",
    ) -> Optional[dict]:
        reply = _require_human_decision(decided_by, human_reply)

        def _mutator(rec: dict, existed: bool) -> tuple[bool, Optional[dict], Optional[tuple[str, str, dict]]]:
            if not existed:
                return False, None, None
            cand = rec.get("candidates", {}).get(candidate_id)
            if cand is None:
                return False, None, None
            if cand.get("status") == "rejected":
                return False, dict(cand), None

            now = time.time()
            cand["status"] = "rejected"
            cand["decided_by"] = decided_by
            cand["human_reply"] = reply
            cand["decided_at"] = now
            rec["updated_at"] = now
            audit = (
                "memory_candidate_rejected",
                user_id,
                candidate_id,
                {"key": cand["key"], "value": cand["value"], "human_reply": reply, "decided_by": decided_by},
            )
            return True, dict(cand), audit

        return self._mutate_user(user_id, _mutator)

    # ── 兼容直接写入（供非门控测试或人工显式写入使用） ──
    def upsert(self, user_id: str, facts: list[dict]) -> int:
        """
        合并写入一批事实。每个 dict 含 key/value/confidence(可选)。
        返回最终事实总数。

        合并规则：同一 key 若已存在，
        - 新置信度 >= 旧置信度 → 覆盖
        - 新置信度 < 旧置信度 → 保留旧值（防止低置信度漂移覆盖高置信度）
        """

        def _mutator(rec: dict, _existed: bool) -> tuple[bool, int, None]:
            changed = False
            for f in facts:
                key = (f.get("key") or "").strip()
                if not key:
                    continue
                value = (f.get("value") or "").strip()
                if not value:
                    continue
                conf = float(f.get("confidence", 0.5))
                existing = rec["facts"].get(key)
                if existing is not None and existing.get("confidence", 0.0) > conf:
                    continue
                rec["facts"][key] = {
                    "value": value,
                    "confidence": conf,
                    "updated_at": time.time(),
                }
                changed = True
            if changed:
                rec["updated_at"] = time.time()
            return changed, len(rec["facts"]), None

        return self._mutate_user(user_id, _mutator)

    # ── 读取与确定性渲染（INV-4 & INV-7） ──
    def get_facts(self, user_id: str) -> list[dict]:
        """返回该用户的全部正式记忆列表（含 key/value/confidence/updated_at）。"""
        rec = self._read_user(user_id)
        if rec is None:
            return []
        return [
            {
                "key": k,
                "value": v.get("value", ""),
                "confidence": v.get("confidence", 0.0),
                "updated_at": v.get("updated_at", 0.0),
            }
            for k, v in rec.get("facts", {}).items()
        ]

    def render(self, user_id: str, max_facts: int = 20, max_bytes: int = 25600) -> str:
        """
        确定性全序 + 字节上界 + 数据清洗渲染（INV-4 / INV-7）：
        - 按 (-confidence, key) 全序排序，不受字典插入或遍历顺序影响
        - 绝不注入秒级时间戳
        - 对 key / value 进行 XML 与控制字符转义
        - 硬上界受 max_facts 与 max_bytes（默认 25 KiB）约束
        """
        facts = self.get_facts(user_id)
        if not facts:
            return ""
        facts.sort(key=lambda f: (-float(f.get("confidence", 0.0)), str(f.get("key", ""))))

        lines: list[str] = []
        used_bytes = 0
        for item in facts[:max_facts]:
            safe_k = sanitize_memory_text(str(item.get("key", "")), max_len=80)
            safe_v = sanitize_memory_text(str(item.get("value", "")), max_len=400)
            if not safe_k or not safe_v:
                continue
            line = f"- {safe_k}: {safe_v}"
            line_bytes = len((line + "\n").encode("utf-8"))
            if lines and (used_bytes + line_bytes) > max_bytes:
                break
            if not lines and line_bytes > max_bytes:
                break
            lines.append(line)
            used_bytes += line_bytes
        return "\n".join(lines)

    def count(self, user_id: str) -> int:
        rec = self._read_user(user_id)
        return len(rec.get("facts", {})) if rec else 0

    # ── 对称删除与 Tombstone 恢复 (INV-2 / INV-5 / INV-6) ──
    def nominate_delete(self, user_id: str, key: str, reason: str = "") -> Optional[dict]:
        """创建删除提案 P（pending），绝不直接删除 M 中的事实。"""
        clean_key = (key or "").strip()
        if not user_id or not clean_key:
            return None

        def _mutator(rec: dict, existed: bool) -> tuple[bool, Optional[dict], None]:
            if not existed or clean_key not in rec.get("facts", {}):
                return False, None, None
            pid = _make_proposal_id(user_id, clean_key)
            existing = rec["delete_proposals"].get(pid)
            if existing is not None and existing.get("status") == "pending":
                return False, dict(existing), None
            now = time.time()
            prop = {
                "proposal_id": pid,
                "key": clean_key,
                "reason": (reason or "").strip(),
                "status": "pending",
                "decided_by": "human",
                "created_at": now,
            }
            rec["delete_proposals"][pid] = prop
            rec["updated_at"] = now
            return True, dict(prop), None

        return self._mutate_user(user_id, _mutator)

    def list_delete_proposals(self, user_id: str, status: Optional[str] = "pending") -> list[dict]:
        rec = self._read_user(user_id)
        if not rec:
            return []
        items = list(rec.get("delete_proposals", {}).values())
        if status is not None:
            items = [p for p in items if p.get("status") == status]
        items.sort(key=lambda p: (-float(p.get("created_at", 0.0)), str(p.get("proposal_id", ""))))
        return [dict(p) for p in items]

    def approve_delete(
        self,
        user_id: str,
        proposal_id: str,
        human_reply: str,
        decided_by: DecidedBy = "human",
    ) -> Optional[dict]:
        """INV-2/5/6: tombstone(m) -> delete(m) -> 原子落盘 -> 写审计链。"""
        reply = _require_human_decision(decided_by, human_reply)

        def _mutator(rec: dict, existed: bool) -> tuple[bool, Optional[dict], Optional[tuple[str, str, dict]]]:
            if not existed:
                return False, None, None
            prop = rec.get("delete_proposals", {}).get(proposal_id)
            if prop is None:
                return False, None, None
            if prop.get("status") == "approved":
                return False, dict(prop), None

            key = prop["key"]
            fact_rec = rec.get("facts", {}).get(key)
            if fact_rec is None:
                return False, None, None

            now = time.time()
            tid = _make_tombstone_id(proposal_id, key)
            tombstone = {
                "tombstone_id": tid,
                "proposal_id": proposal_id,
                "key": key,
                "record": {
                    "value": fact_rec.get("value", ""),
                    "confidence": float(fact_rec.get("confidence", 0.0)),
                    "updated_at": float(fact_rec.get("updated_at", now)),
                },
                "deleted_at": now,
                "expires_at": now + self._tombstone_retention_days * 86400.0,
                "restored": False,
                "decided_by": decided_by,
                "human_reply": reply,
            }
            # 严格先写 tombstone，再从 M 删除
            rec["tombstones"][tid] = tombstone
            del rec["facts"][key]
            prop["status"] = "approved"
            prop["tombstone_id"] = tid
            prop["decided_by"] = decided_by
            prop["human_reply"] = reply
            prop["decided_at"] = now
            rec["updated_at"] = now
            audit = (
                "memory_delete_approved",
                user_id,
                proposal_id,
                {"key": key, "tombstone_id": tid, "human_reply": reply, "decided_by": decided_by},
            )
            return True, dict(prop), audit

        return self._mutate_user(user_id, _mutator)

    def reject_delete(
        self,
        user_id: str,
        proposal_id: str,
        human_reply: str,
        decided_by: DecidedBy = "human",
    ) -> Optional[dict]:
        reply = _require_human_decision(decided_by, human_reply)

        def _mutator(rec: dict, existed: bool) -> tuple[bool, Optional[dict], Optional[tuple[str, str, dict]]]:
            if not existed:
                return False, None, None
            prop = rec.get("delete_proposals", {}).get(proposal_id)
            if prop is None:
                return False, None, None
            if prop.get("status") == "rejected":
                return False, dict(prop), None

            now = time.time()
            prop["status"] = "rejected"
            prop["decided_by"] = decided_by
            prop["human_reply"] = reply
            prop["decided_at"] = now
            rec["updated_at"] = now
            audit = (
                "memory_delete_rejected",
                user_id,
                proposal_id,
                {"key": prop["key"], "human_reply": reply, "decided_by": decided_by},
            )
            return True, dict(prop), audit

        return self._mutate_user(user_id, _mutator)

    def list_tombstones(self, user_id: str, include_restored: bool = False) -> list[dict]:
        rec = self._read_user(user_id)
        if not rec:
            return []
        items = list(rec.get("tombstones", {}).values())
        if not include_restored:
            items = [t for t in items if not t.get("restored", False)]
        items.sort(key=lambda t: (-float(t.get("deleted_at", 0.0)), str(t.get("tombstone_id", ""))))
        return [dict(t) for t in items]

    def restore_tombstone(
        self,
        user_id: str,
        tombstone_id: str,
        human_reply: str,
        decided_by: DecidedBy = "human",
    ) -> Optional[dict]:
        """INV-6: 留存窗口内从 Tombstone 逐字段恢复记忆，并记录审计事件。"""
        reply = _require_human_decision(decided_by, human_reply)

        def _mutator(rec: dict, existed: bool) -> tuple[bool, Optional[dict], Optional[tuple[str, str, dict]]]:
            if not existed:
                return False, None, None
            tomb = rec.get("tombstones", {}).get(tombstone_id)
            if tomb is None:
                return False, None, None
            if tomb.get("restored"):
                return False, dict(tomb), None

            now = time.time()
            if now > float(tomb.get("expires_at", 0.0)):
                raise ValueError(f"Tombstone {tombstone_id} 恢复窗口已过期")

            key = tomb["key"]
            snapshot = tomb["record"]
            rec["facts"][key] = {
                "value": snapshot["value"],
                "confidence": float(snapshot["confidence"]),
                "updated_at": float(snapshot["updated_at"]),
            }
            tomb["restored"] = True
            tomb["restored_at"] = now
            tomb["restore_decided_by"] = decided_by
            tomb["restore_human_reply"] = reply
            rec["updated_at"] = now
            audit = (
                "memory_restored",
                user_id,
                tombstone_id,
                {"key": key, "value": snapshot["value"], "human_reply": reply, "decided_by": decided_by},
            )
            return True, dict(tomb), audit

        return self._mutate_user(user_id, _mutator)

    # ── 兼容直接删除接口（内部仍留 tombstone 兜底可恢复） ──
    def delete(self, user_id: str, key: str) -> bool:
        """删除单条事实（保留 tombstone 备份），返回是否删除成功。"""

        def _mutator(rec: dict, existed: bool) -> tuple[bool, bool, None]:
            if not existed or key not in rec.get("facts", {}):
                return False, False, None
            fact_rec = rec["facts"][key]
            now = time.time()
            tid = _make_tombstone_id(f"legacy:{now}", key)
            rec.setdefault("tombstones", {})[tid] = {
                "tombstone_id": tid,
                "proposal_id": "legacy_delete",
                "key": key,
                "record": {
                    "value": fact_rec.get("value", ""),
                    "confidence": float(fact_rec.get("confidence", 0.0)),
                    "updated_at": float(fact_rec.get("updated_at", now)),
                },
                "deleted_at": now,
                "expires_at": now + self._tombstone_retention_days * 86400.0,
                "restored": False,
                "decided_by": "human",
                "human_reply": "legacy_delete_api",
            }
            del rec["facts"][key]
            rec["updated_at"] = now
            return True, True, None

        return bool(self._mutate_user(user_id, _mutator))

    def clear_user(self, user_id: str) -> None:
        """清空该用户全部正式事实（保留用户记录与历史 tombstone）。"""

        def _mutator(rec: dict, existed: bool) -> tuple[bool, None, None]:
            if not existed:
                return False, None, None
            now = time.time()
            for key, fact_rec in list(rec.get("facts", {}).items()):
                tid = _make_tombstone_id(f"clear:{now}", key)
                rec.setdefault("tombstones", {})[tid] = {
                    "tombstone_id": tid,
                    "proposal_id": "legacy_clear",
                    "key": key,
                    "record": {
                        "value": fact_rec.get("value", ""),
                        "confidence": float(fact_rec.get("confidence", 0.0)),
                        "updated_at": float(fact_rec.get("updated_at", now)),
                    },
                    "deleted_at": now,
                    "expires_at": now + self._tombstone_retention_days * 86400.0,
                    "restored": False,
                    "decided_by": "human",
                    "human_reply": "legacy_clear_api",
                }
            rec["facts"] = {}
            rec["updated_at"] = now
            return True, None, None

        self._mutate_user(user_id, _mutator)


# 全局单例
_fact_store: Optional[FactStore] = None


def get_fact_store() -> FactStore:
    global _fact_store
    if _fact_store is None:
        _fact_store = FactStore()
    return _fact_store
