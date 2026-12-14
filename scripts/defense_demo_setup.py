"""External dependency adapters for the standalone offline defense demo."""
from __future__ import annotations

import fnmatch
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXERCISE = "上斜哑铃卧推"
EXERCISES = [{"name": EXERCISE, "equipment": "训练凳", "exercise_type": "复合",
              "target_muscles": ["胸大肌"], "source": "vector"}]


def isolate(workspace: Path) -> None:
    """Call only in the dedicated CLI process, before importing the application."""
    os.chdir(workspace)
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1", LOCAL_OPEN_MODE="1", AUTO_MIGRATE="0",
        HEALTH_PROBE_DEPENDENCIES="0", COACH_CHECKPOINTER="memory",
        HITL_STORE_BACKEND="memory", SHARED_STATE_BACKEND="memory",
        POSTGRES_HOST="demo.invalid", REDIS_HOST="demo.invalid",
        NEO4J_URI="bolt://demo.invalid:7687", MINIO_ENDPOINT="demo.invalid:9000",
        AUDIT_DB_PATH=str(workspace / "audit.db"), COACH_REVIEW_MODE="auto",
        LOG_LEVEL="ERROR",
    )
    sys.dont_write_bytecode = True

    def guard(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                     "socket.bind", "subprocess.Popen", "os.system"}:
            raise PermissionError(f"离线演示：禁止 {event}")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name == ".env" or path.is_relative_to(ROOT / "data"):
                raise PermissionError("离线演示：禁止访问运行态文件")

    sys.addaudithook(guard)
    sys.path.insert(0, str(ROOT))


class MemoryRedis:
    """Single-run subset of the Redis API; no network client is constructed."""

    def __init__(self):
        self.data: dict[str, bytes] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value if isinstance(value, bytes) else str(value).encode()
        return True

    def scan_iter(self, match, **kwargs):
        return (key.encode() for key in tuple(self.data) if fnmatch.fnmatchcase(key, match))


class ScriptedModel:
    """Fixed provider responses; record actual prompt inputs, never invent route output."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.fail_next_planner = False

    def chat_with_json_mode(self, messages, **kwargs):
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("你是健身训练计划编排专家"):
            self.calls.append(("planner", user))
            if self.fail_next_planner:
                self.fail_next_planner = False
                self.unavailable()
            return {"skill": "muscle_building", "subtasks": ["上肢推"], "confidence": 0.95}
        if system.startswith("你是动作检索专家"):
            self.calls.append(("retriever", user))
            return {"quality_score": 0.95, "rewritten_query": None}
        if system.startswith("你是训练安全审查专家"):
            self.calls.append(("fact_checker", user))
            return {"is_safe": True, "issues": [], "confidence": 0.95}
        if system.startswith("你是一位健身教练，负责把学员的训练数据总结"):
            self.calls.append(("report", user))
            self.unavailable()
        raise AssertionError("未登记的 JSON 模型调用")

    @staticmethod
    def unavailable():
        from src.llm.provider import LLMUnavailableError

        raise LLMUnavailableError("合成依赖故障", attempted_models=["offline-fixture"], errors=[])

    def chat_stream(self, messages, **kwargs):
        if messages[0]["role"] == "user":
            self.calls.append(("greeting", messages[0]["content"]))
            return iter(["先核对本次训练条件。"])
        if not messages[0]["content"].startswith("你是训练计划编写专家"):
            raise AssertionError("未登记的流式模型调用")
        self.calls.append(("writer", messages[-1]["content"]))
        plan = {"plan_name": "合成上肢练习", "goal": "增肌", "weeks": 4,
                "sessions_per_week": 1, "days": [{"day": 1, "focus": "上肢推",
                "exercises": [{"name": EXERCISE, "sets": 3, "reps": "8–10", "rest": "90s",
                               "notes": "无训练凳时可改为哑铃地板卧推"}]}]}
        return iter([json.dumps(plan, ensure_ascii=False)])


@contextmanager
def wire(workspace: Path, model: ScriptedModel):
    """Keep actual app, agents and LangGraph nodes; swap IO boundaries only."""
    from unittest.mock import patch

    from sqlalchemy import Date, bindparam, create_engine, text

    from src import config

    # libpq opens native sockets outside Python's socket audit hooks. Replace its
    # DSN before the ORM is imported, so even an unexpected DB path stays local.
    config.DATABASE_URL = f"sqlite:///{workspace / 'training.db'}"
    from src.llm import provider
    from src.storage import redis_client
    from src.storage.pg import PGClient

    engine = create_engine(config.DATABASE_URL)

    class SQLiteTrainingClient(PGClient):
        """Compatibility for the log store's PostgreSQL ANY and raw date results."""

        def __init__(self):
            self.engine = engine

        def fetch_all(self, query, params=None):
            stmt = text(query.replace("= ANY(:ids)", "IN :ids"))
            if ":ids" in query:
                stmt = stmt.bindparams(bindparam("ids", expanding=True))
            if "SELECT id, athlete_key, log_date" in query:
                stmt = stmt.columns(log_date=Date())
            with self.engine.connect() as conn:
                return conn.execute(stmt, params or {}).fetchall()

    cache = MemoryRedis()
    # Patch before app import: modules bind LLMProvider and construct agents at import.
    with patch.object(provider, "LLMProvider", lambda: model), patch.object(
        redis_client.redis, "Redis", lambda **kwargs: cache,
    ):
        from app import server
        from src.mcp import exercise_server
        from src.rag.embedding import EmbeddingService
        from src.storage import training_log_store

        def candidates(*args, **kwargs):
            return [dict(row) for row in EXERCISES]

        with patch.object(training_log_store, "PGClient", SQLiteTrainingClient), patch.object(
            exercise_server, "list_all_exercises", candidates,
        ), patch.object(server.orch.retriever.agentic_rag.vector, "search", candidates), patch.object(
            server.orch.retriever.agentic_rag.keyword, "search", candidates,
        ), patch.object(
            server.orch.retriever.tools, "call", lambda name, params: candidates(),
        ), patch.object(EmbeddingService, "embed", lambda *args, **kwargs: [1.0, 0.0]):
            try:
                yield server.app
            finally:
                engine.dispose()
