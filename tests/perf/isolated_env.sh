#!/bin/bash
# 隔离压测环境：独立 PG(55433) + 独立 Redis(6399) + 本地 mock LLM(8599) + 隔离应用(8511)。
# 不触碰演示实例 8503 / 演示 Redis 6380 / 演示 PG 5433 的任何数据。
# 用法：bash tests/perf/isolated_env.sh up|down|status
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PERF="$ROOT/reports/perf"
mkdir -p "$PERF"
ENVF="$ROOT/tests/perf/isolated.env"

write_env() {
  # 口令不入库：env 缺失时随机生成一次性容器口令写入 isolated.env（.gitignore 排除）。
  [ -f "$ENVF" ] && return 0
  local pg_pass neo_pass
  pg_pass=$(openssl rand -hex 8)
  neo_pass=$(openssl rand -hex 8)
  cat > "$ENVF" <<EOF
export POSTGRES_HOST=localhost
export POSTGRES_PORT=55433
export POSTGRES_USER=ai_fitness
export POSTGRES_PASSWORD=$pg_pass
export POSTGRES_DB=perf_test
export REDIS_HOST=localhost
export REDIS_PORT=6399
export GRAPH_CHECKPOINT_BACKEND=postgres
export LLM_DEFAULT_BASE_URL=http://127.0.0.1:8599/v1
export LLM_DEFAULT_API_KEY=mock-key
export LLM_DEFAULT_MODEL=mock-model
export LLM_REASONER_BASE_URL=http://127.0.0.1:8599/v1
export LLM_REASONER_API_KEY=mock-key
export LLM_REASONER_MODEL=mock-reasoner
export LLM_JUDGE_BASE_URL=http://127.0.0.1:8599/v1
export LLM_JUDGE_API_KEY=mock-key
export LLM_JUDGE_MODEL=mock-judge
export LLM_FALLBACK_CHAIN=
export DASHSCOPE_BASE_URL=http://127.0.0.1:8599/compatible-mode/v1
export DASHSCOPE_API_KEY=mock-key
export NEO4J_URI=bolt://localhost:7688
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=$neo_pass
export RATE_LIMIT_PER_MINUTE=200000
export COST_DAILY_LIMIT_YUAN=100000
EOF
}

up() {
  write_env
  source "$ENVF"
  docker ps -a --format '{{.Names}}' | grep -q '^perf-pg$' || \
    docker run -d --name perf-pg -e POSTGRES_USER=ai_fitness \
      -e POSTGRES_PASSWORD="$POSTGRES_PASSWORD" -e POSTGRES_DB=perf_test \
      -p 55433:5432 pgvector/pgvector:pg16 >/dev/null
  docker ps -a --format '{{.Names}}' | grep -q '^perf-redis$' || \
    docker run -d --name perf-redis -p 6399:6379 redis/redis-stack:latest >/dev/null
  docker ps -a --format '{{.Names}}' | grep -q '^perf-neo4j$' || \
    docker run -d --name perf-neo4j -e NEO4J_AUTH=neo4j/"$NEO4J_PASSWORD" \
      -p 7688:7687 neo4j:5.20 >/dev/null
  docker start perf-pg perf-redis perf-neo4j >/dev/null 2>&1
  for i in $(seq 1 60); do
    docker exec perf-pg pg_isready -U ai_fitness -d perf_test >/dev/null 2>&1 && break
    sleep 1
  done
  for i in $(seq 1 30); do
    docker exec perf-redis redis-cli ping 2>/dev/null | grep -q PONG && break
    sleep 1
  done
  # mock 先起（seed 的 embedding 也走 mock）
  if [ ! -f "$PERF/mock.pid" ] || ! kill -0 "$(cat "$PERF/mock.pid")" 2>/dev/null; then
    nohup .venv/bin/python tests/perf/mock_llm.py > "$PERF/mock.log" 2>&1 &
    echo $! > "$PERF/mock.pid"
  fi
  for i in $(seq 1 30); do
    curl -sf http://127.0.0.1:8599/health >/dev/null && break
    sleep 1
  done
  # seed 隔离库（动作/知识；embedding 走 mock，零真实调用；Neo4j 写隔离容器）
  if ! docker exec perf-pg psql -U ai_fitness -d perf_test -tAc \
      "select count(*) from information_schema.tables where table_name='exercises'" 2>/dev/null | grep -q 1; then
    ( source "$ENVF"; .venv/bin/python -c "from src.models.db_models import init_db; init_db()" ) \
      > "$PERF/seed.log" 2>&1
  fi
  # ORM 建表不 stamp alembic；不 stamp 会让启动迁移与既有表冲突挂起（实测 blocker B1）
  ( source "$ENVF"; .venv/bin/python -m alembic stamp head ) >> "$PERF/seed.log" 2>&1
  if docker exec perf-pg psql -U ai_fitness -d perf_test -tAc "select count(*) from exercises" 2>/dev/null | grep -q '^0$'; then
    ( source "$ENVF"; .venv/bin/python -c "from src.main import seed; seed()" ) \
      >> "$PERF/seed.log" 2>&1
  fi
  if [ ! -f "$PERF/app.pid" ] || ! kill -0 "$(cat "$PERF/app.pid")" 2>/dev/null; then
    ( source "$ENVF"; nohup .venv/bin/python -c \
      "import uvicorn; uvicorn.run('app.server:app', host='127.0.0.1', port=8511, workers=4)" \
      > "$PERF/app8511.log" 2>&1 & echo $! > "$PERF/app.pid" )
  fi
  for i in $(seq 1 60); do
    curl -sf http://127.0.0.1:8511/health/live >/dev/null && break
    sleep 1
  done
  echo "isolated up: app=8511 mock=8599 pg=55433 redis=6399"
  curl -s http://127.0.0.1:8511/health/ready | head -c 300; echo
}

down() {
  for f in app.pid mock.pid; do
    [ -f "$PERF/$f" ] && kill "$(cat "$PERF/$f")" 2>/dev/null
    rm -f "$PERF/$f"
  done
  docker rm -f perf-pg perf-redis perf-neo4j >/dev/null 2>&1
  echo "isolated down (containers removed)"
}

status() {
  curl -s -o /dev/null -w "app8511=%{http_code} " http://127.0.0.1:8511/health/live
  curl -s -o /dev/null -w "mock=%{http_code} " http://127.0.0.1:8599/health
  curl -s -o /dev/null -w "demo8503=%{http_code}\n" http://127.0.0.1:8503/health/live
  docker ps --format '{{.Names}} {{.Status}}' | grep perf- || true
}

case "${1:-up}" in
  up) up ;;
  down) down ;;
  status) status ;;
esac