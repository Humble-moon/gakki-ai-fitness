"""perf 修复批（12-18）契约：P1 配置层＋全部 P2 的落点锁死。

行为正确性由隔离压测复测（smoke 幂等观察 / fault P3 快速失败 /
Lighthouse 对比度）覆盖；本文件锁源码落点防回退。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
DOCKER = (ROOT / "Dockerfile").read_text(encoding="utf-8")


def _src(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


class TestCapacityConfig:
    def test_dockerfile_workers_parameterized_default_4(self):
        assert "--workers ${UVICORN_WORKERS:-4}" in DOCKER
        assert "ENV GRAPH_CHECKPOINT_BACKEND=postgres" in DOCKER

    def test_demo_main_workers_env_default_1(self):
        s = _src("app/server.py")
        assert 'workers=int(os.getenv("UVICORN_WORKERS", "1"))' in s

    def test_sqlite_stores_wal_and_busy_timeout(self):
        for rel in ("src/graph/runtime.py", "src/hitl/review_storage.py"):
            s = _src(rel)
            assert 'PRAGMA journal_mode=WAL' in s, rel
            assert 'PRAGMA busy_timeout=5000' in s, rel


class TestFreshDbStamp:
    def test_init_db_stamps_alembic_after_create_all(self):
        s = _src("src/models/db_models.py")
        i = s.rindex("Base.metadata.create_all(engine)")  # 末次＝真实调用（docstring 也提及）
        assert "stamp_head()" in s[i:i + 600]
        assert "def stamp_head()" in _src("src/db_migrate.py")


class TestSaveIdempotency:
    def test_dedup_window_in_plan_store(self):
        s = _src("src/storage/plan_store.py")
        assert "DEDUP_WINDOW_S = 60" in s
        assert "if stored == clean:" in s


class TestDbFastFail:
    def test_engine_timeouts_and_pre_ping(self):
        s = _src("src/models/db_models.py")
        assert "connect_timeout" in s and "statement_timeout" in s
        assert "PG_CLIENT_DEADLINE_MS" in _src("src/config.py")
        assert "if self.deadline_s <= 0:" in _src("src/storage/pg.py")
        c = _src("src/config.py")
        assert 'PG_CONNECT_TIMEOUT_S' in c and 'PG_STATEMENT_TIMEOUT_MS' in c


class TestRateLimitIdentity:
    def test_rate_key_identity_first(self):
        s = _src("src/security/api_guard.py")
        assert "def _rate_key(scope)" in s
        assert "self._allow(_rate_key(scope))" in s
        assert 'return f"id:{key}"' in s


class TestGateContrast:
    def test_gate_texts_use_secondary_not_muted(self):
        # 登录门三元素曾 color-contrast 失分（4.13–4.47 < 4.5）；
        # --text-secondary 压门背景 6.61–7.16 过 AA。
        assert ".login-sub { margin: -6px 0 6px; color: var(--text-secondary);" in HTML
        start = HTML.index(".login-tab {")
        block = HTML[start:HTML.index(".login-tab:hover")]
        assert "color: var(--text-secondary);" in block
        start = HTML.index(".login-note {")
        block = HTML[start:HTML.index("}", start)]
        assert "color: var(--text-secondary);" in block