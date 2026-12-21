"""Durable SQLite-backed stores for the human-review loop.

These are drop-in replacements for the in-process stores in ``review_store.py``
and ``review_resolution.py``: same method signatures, same return types, but the
state survives a process restart. That matters for the review loop — a plan held
at the review gate must still be resolvable after the service restarts, and the
audit trail (who approved what, when) must not live in memory.

Design notes:
* One SQLite file (default ``data/hitl_reviews.db``), three tables. The graph
  checkpoints already live in their own SQLite file; keeping review state
  separate means a checkpoint-store migration never touches the audit trail.
* JSON columns for the structured fields (profile summary, issues, prohibited
  actions) keep the schema stable while the artifact shape evolves.
* A single lock serializes writes; every operation opens its own connection, so
  there is no shared cursor state across threads (FastAPI runs handlers across
  a thread pool).
"""

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config import REVIEW_ARTIFACT_TTL_SECONDS
from src.hitl.review_resolution import ReviewResolution
from src.hitl.review_store import ReviewArtifact

DEFAULT_DB_PATH = "data/hitl_reviews.db"


def review_expires_at(created_at: str) -> datetime:
    """审核工件的过期时刻（UTC）。

    只依赖 ``created_at`` 计算，不改表结构：旧库里已有的工件同样受 TTL
    约束，不需要补列或迁移。``created_at`` 由本模块以 ISO8601 UTC 写入；
    兼容早期可能出现的无时区记录，按 UTC 解释。
    """
    created = datetime.fromisoformat(created_at)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return created + timedelta(seconds=REVIEW_ARTIFACT_TTL_SECONDS)


def is_review_expired(artifact, now: datetime | None = None) -> bool:
    """工件是否已超过审核有效期。

    过期只影响"还能不能解除"，不改写 ``status``——状态机与前端契约保持
    原样，避免为了清理而引入新的中间态。
    """
    if not getattr(artifact, "created_at", None):
        return False
    try:
        expires = review_expires_at(artifact.created_at)
    except (TypeError, ValueError):
        # 无法解析的时间戳不应把用户挡在门外；按未过期处理并保留原始记录。
        return False
    return (now or datetime.now(timezone.utc)) >= expires


class _SqliteBase:
    """Shared connection plumbing for the three review tables."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self._db_path = db_path
        self._lock = threading.Lock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        raise NotImplementedError


class SqliteReviewArtifactStore(_SqliteBase):
    """Durable artifact store; same interface as InMemoryReviewArtifactStore."""

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS review_artifacts (
                review_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                profile_summary TEXT NOT NULL,
                query TEXT NOT NULL,
                issues TEXT NOT NULL,
                severity TEXT NOT NULL,
                prohibited_actions TEXT NOT NULL,
                owner_key TEXT NOT NULL DEFAULT ''
            )
        """)
        # 本次改动之前建的库没有 owner_key 列，而 CREATE TABLE IF NOT EXISTS
        # 不会给已存在的表补列。项目没有迁移框架，就地加一次 ALTER 是最小代价的
        # 兼容手段；已有工件该列为空串，读取侧按"无归属"处理。
        columns = {row[1] for row in conn.execute(
            "PRAGMA table_info(review_artifacts)").fetchall()}
        if "owner_key" not in columns:
            conn.execute(
                "ALTER TABLE review_artifacts ADD COLUMN owner_key TEXT NOT NULL DEFAULT ''")

    def create(self, profile_summary: dict, query: str, issues: list,
               severity: str, prohibited_actions: list,
               owner_key: str = "") -> ReviewArtifact:
        from datetime import datetime, timezone
        from uuid import uuid4
        artifact = ReviewArtifact(
            review_id=str(uuid4()),
            status="review_pending",
            created_at=datetime.now(timezone.utc).isoformat(),
            profile_summary=dict(profile_summary or {}),
            query=query or "",
            issues=list(issues or []),
            severity=severity or "warning",
            prohibited_actions=list(prohibited_actions or []),
            owner_key=owner_key or "",
        )
        with self._lock, self._connect() as conn:
            # 显式列出列名而不是依赖位置：位置式 INSERT 在加列时会静默错位，
            # 而这次的 owner_key 就加在末尾——正是最容易踩中的那种。
            conn.execute(
                """INSERT INTO review_artifacts
                   (review_id, status, created_at, profile_summary, query,
                    issues, severity, prohibited_actions, owner_key)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (artifact.review_id, artifact.status, artifact.created_at,
                 json.dumps(artifact.profile_summary, ensure_ascii=False),
                 artifact.query,
                 json.dumps(artifact.issues, ensure_ascii=False),
                 artifact.severity,
                 json.dumps(artifact.prohibited_actions, ensure_ascii=False),
                 artifact.owner_key),
            )
        return artifact

    def get(self, review_id: str) -> ReviewArtifact | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM review_artifacts WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        if row is None:
            return None
        return ReviewArtifact(
            review_id=row["review_id"],
            status=row["status"],
            created_at=row["created_at"],
            profile_summary=json.loads(row["profile_summary"]),
            query=row["query"],
            issues=json.loads(row["issues"]),
            severity=row["severity"],
            prohibited_actions=json.loads(row["prohibited_actions"]),
            # 旧库在 ALTER 之前写入的行该列为空；sqlite3.Row 无 .get()，
            # 用 keys() 判断以兼容"列不存在"的极端情况。
            owner_key=(row["owner_key"] if "owner_key" in row.keys() else ""),
        )

    def delete_by_owner(self, owner_key: str) -> int:
        """删除该身份名下的工件，返回条数。

        与内存实现保持一致：只删工件，保留已作出的审核决定。
        """
        if not owner_key:
            return 0
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM review_artifacts WHERE owner_key = ?", (owner_key,))
            return int(cursor.rowcount or 0)

    def list_pending(self) -> list[ReviewArtifact]:
        """All artifacts still awaiting review (status = review_pending)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT review_id FROM review_artifacts WHERE status = 'review_pending' "
                "ORDER BY created_at"
            ).fetchall()
        return [self.get(r["review_id"]) for r in rows]


class SqliteReviewResolutionStore(_SqliteBase):
    """Durable resolution store; same interface as InMemoryReviewResolutionStore."""

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS review_resolutions (
                review_id TEXT PRIMARY KEY,
                decision TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                comment TEXT NOT NULL,
                resolved_at TEXT NOT NULL
            )
        """)

    def record(self, resolution: ReviewResolution) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO review_resolutions VALUES (?,?,?,?,?)",
                (resolution.review_id, resolution.decision, resolution.reviewer,
                 resolution.comment, resolution.resolved_at),
            )

    def get(self, review_id: str) -> ReviewResolution | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM review_resolutions WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        if row is None:
            return None
        return ReviewResolution(
            review_id=row["review_id"],
            decision=row["decision"],
            reviewer=row["reviewer"],
            comment=row["comment"],
            resolved_at=row["resolved_at"],
        )


class SqliteReviewThreadIndex(_SqliteBase):
    """Durable review_id -> thread_id map; survives restarts so the resolve
    endpoint no longer depends on the client passing thread_id back."""

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS review_threads (
                review_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL
            )
        """)

    def register(self, review_id: str, thread_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO review_threads VALUES (?,?)",
                (review_id, thread_id),
            )

    def thread_for(self, review_id: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT thread_id FROM review_threads WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        return row["thread_id"] if row else None
