"""pg.py - PostgreSQL 数据库操作客户端"""

from contextlib import contextmanager

from sqlalchemy import text
from src import config
from src.models.db_models import engine, SessionLocal

_PG_EXECUTOR = None


class _Transaction:
    """Small transaction-bound query facade used by storage code and tests."""

    def __init__(self, connection):
        self.connection = connection

    def execute(self, query: str, params: dict = None):
        return self.connection.execute(text(query), params or {})

    def fetch_all(self, query: str, params: dict = None):
        return self.execute(query, params).fetchall()

    def fetch_one(self, query: str, params: dict = None):
        return self.execute(query, params).fetchone()


class PGClient:
    """PostgreSQL 客户端封装类。"""

    def __init__(self):
        self.engine = engine
        self.deadline_s = (config.PG_CLIENT_DEADLINE_MS / 1000
                           if config.PG_CLIENT_DEADLINE_MS > 0 else 0)

    def _with_deadline(self, fn):
        """客户端侧查询时限（perf P2-5）。

        statement_timeout 由 PG 后端进程执行——进程被冻结/挂起时它不会 firing，
        服务端超时救不了「DB 整体不可用」。这里把查询提交到有界线程池并加
        客户端 deadline：超时立即抛 OperationalError，路由快速 5xx 而非挂到
        客户端超时。被阻塞的查询线程占用池位直至 DB 恢复，池满后新查询排队
        同样按 deadline 快速失败——故障期降级为快速错误而非雪崩挂起。
        """
        if self.deadline_s <= 0:
            return fn()
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
        global _PG_EXECUTOR
        if _PG_EXECUTOR is None:
            _PG_EXECUTOR = ThreadPoolExecutor(max_workers=64,
                                              thread_name_prefix="pgq")
        fut = _PG_EXECUTOR.submit(fn)
        try:
            return fut.result(timeout=self.deadline_s)
        except FutTimeout:
            from sqlalchemy.exc import OperationalError
            raise OperationalError(
                "pg client deadline exceeded", None,
                TimeoutError(f"query exceeded {self.deadline_s}s client deadline"))

    def execute(self, query: str, params: dict = None):
        def run():
            with self.engine.connect() as conn:
                result = conn.execute(text(query), params or {})
                conn.commit()
                return result
        return self._with_deadline(run)

    def fetch_all(self, query: str, params: dict = None):
        def run():
            with self.engine.connect() as conn:
                return conn.execute(text(query), params or {}).fetchall()
        return self._with_deadline(run)

    def fetch_one(self, query: str, params: dict = None):
        def run():
            with self.engine.connect() as conn:
                return conn.execute(text(query), params or {}).fetchone()
        return self._with_deadline(run)

    @contextmanager
    def transaction(self):
        """Run multiple operations on one connection and commit exactly once."""
        with self.engine.connect() as conn:
            transaction = conn.begin()
            tx = _Transaction(conn)
            try:
                yield tx
            except Exception:
                transaction.rollback()
                raise
            else:
                transaction.commit()

    def get_session(self):
        return SessionLocal()

    def close(self):
        pass
