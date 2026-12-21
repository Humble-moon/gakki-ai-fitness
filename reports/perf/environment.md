# environment.md — 技术栈、启动方式、测试地址、依赖与 mock 方案

## 技术栈（自动发现）
- 后端：FastAPI + uvicorn，Python 3.11（`.venv`）；单进程 demo 形态
  （`app/server.py:2445` 硬编码 8503）；同步路由走 anyio 线程池（默认 40 线程）。
- 前端：单文件 vanilla JS `app/static/index.html`（无构建）＋懒加载包
  `coach.js`/`equipment.js`＋移动专项 `mobile.css`（<768px media link）。
- 存储：PostgreSQL 16 + pgvector（动作/知识/计划/日志/画像，alembic 迁移）；
  Redis（redis-stack：记忆/语义缓存/限流共享窗口/成本计数）；Neo4j 5.20（知识图谱）；
  SQLite `data/graph_checkpoints.db`（demo 档检查点；隔离档改 postgres backend）。
- 外部 AI：OpenAI 兼容 chat（LLM_DEFAULT/REASONER/JUDGE）＋ DashScope 兼容
  embeddings（text-embedding-v4, 1024 维）。**压测全 mock，见下**。
- 治理 middleware：RateLimitMiddleware（默认 60/min/IP，/health /static 豁免）、
  CostLimitMiddleware（当日成本上限）、MetricsMiddleware。

## 端口与地址
| 角色 | 地址 | 说明 |
|---|---|---|
| 演示实例（不压测） | http://127.0.0.1:8503 | 本会话早前已重启加载新代码 |
| 隔离压测实例 | http://127.0.0.1:8511 | uvicorn 单 worker，env 见 isolated.env |
| mock LLM/Embedding | http://127.0.0.1:8599 | /v1/chat/completions、/compatible-mode/v1/embeddings、/_control、/_stats |
| 隔离 PG | localhost:55433 | 容器 perf-pg，库 perf_test，用户 ai_fitness |
| 隔离 Redis | localhost:6399 | 容器 perf-redis |
| 隔离 Neo4j | bolt://localhost:7688 | 容器 perf-neo4j |
| 演示依赖（只读不压） | PG 5433 / Redis 6380 / Neo4j 7687 | 零写入 |

## 启动命令（可复现）
```bash
cd /Users/mt/Desktop/gakki-ai-fitness
bash tests/perf/isolated_env.sh up      # 容器+mock+seed+stamp+8511
bash tests/perf/isolated_env.sh status
bash tests/perf/isolated_env.sh down    # 清理：杀进程+删三容器
```
隔离实例手工等价命令：
```bash
source tests/perf/isolated.env
.venv/bin/python -m alembic stamp head          # B1 workaround（仅隔离库）
.venv/bin/python -c "from src.main import seed; seed()"   # 338 动作，embedding 走 mock
nohup .venv/bin/python -c "import uvicorn; from app.server import app; \
  uvicorn.run(app, host='127.0.0.1', port=8511)" > reports/perf/app8511.log 2>&1 &
```

## 健康检查
- `GET /health/live`：进程存活。
- `GET /health/ready`：`{"status":"ok","checks":{"provider":"configured",
  "postgres":"ok","redis":"ok"}}`（隔离实例实测通过）。

## mock 方案
- 路由判据：提示词含 `is_safe` → factchecker/diet checker 罐头
  `{"is_safe":true,"issues":[],"confidence":0.9,"requires_human_review":false}`；
  含 `canonical goal`/`训练计划编写专家` → writer 罐头计划（days 数取自画像
  days_per_week，动作名取固定五项）；含 `skill_reasoning`/`retrieval_strategy` →
  planner 罐头路由；其余 → `{"ok":true}`。
- stream=true 时按 24 字符切块发 SSE chunk＋[DONE]，与 provider 的
  chat_stream 消费方式兼容（实测 writer_chunk 流完整）。
- embeddings：sha256(text) 种子 → 确定性 1024 维单位向量；同文同向量，
  语义缓存命中语义成立。
- 故障控制面：`POST /_control {"mode":"normal|slow|429|timeout","latency_ms":N}`。

## 测试数据方案
- 隔离库 seed 338 动作＋知识块（embedding mock）；压测身份为每 VU 独立游客 token。
- 所有写数据（计划/日志/记忆/检查点）仅存隔离容器；清理＝删容器，零残留。
- 冒烟脚本自清理其创建的计划（仅自身游客身份）。