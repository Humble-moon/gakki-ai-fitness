# syntax=docker/dockerfile:1
FROM python:3.11-slim

# 版本与来源信息由 CI 在打 tag 时传入，用于回滚时确认"这是哪个镜像"。
# 本地直接 docker build 不传参时是 dev/unknown，不会伪装成已发布版本。
ARG APP_VERSION=dev
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.title="ironmind" \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.source="https://github.com/Humble-moon/gakki-ai-fitness"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_VERSION=${APP_VERSION}

WORKDIR /app

# libpq 供 psycopg 使用；build-essential 应对少数需要编译的依赖。
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libpq-dev curl \
    && rm -rf /var/lib/apt/lists/*

# requirements.lock 由 `python -m pip freeze` 生成，锁定全部传递依赖；
# 只有范围约束的 requirements.txt 会让"今天能构建、明天不能"成为常态。
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY . .

# 非 root 运行：容器逃逸的收益与容器内权限成正比，能不给 root 就不给。
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8503

# 探针走 /health/ready：它检查的正是应用真正依赖的东西，而不是"进程还活着"。
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8503/health/ready || exit 1

# 出厂 4 worker（perf P1-1：单 worker ~156RPS 即单核饱和）。多 worker 安全前提：
# 计划/画像/日志已在 PG；检查点出厂走 PG（下方 ENV）；审核工件与 demo 档
# 检查点为共享 SQLite 文件，已设 WAL+busy_timeout 允许多进程写。
# 仍可用 UVICORN_WORKERS 覆盖；本地 demo（app/server.py __main__）默认 1 不变。
ENV GRAPH_CHECKPOINT_BACKEND=postgres
CMD uvicorn app.server:app --host 0.0.0.0 --port 8503 --workers ${UVICORN_WORKERS:-4}
