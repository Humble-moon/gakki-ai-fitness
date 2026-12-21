# assumptions.md — 默认决策、环境假设、限制与 blocker

执行模式：非交互。所有不确定项按「保守、安全、可回滚」自决，记录如下。

## 决策（D）
- **D1 隔离环境**：压测只打隔离实例 `127.0.0.1:8511`；依赖为独立容器
  `perf-pg`(PG16+pgvector, 宿主 55433)、`perf-redis`(6399)、`perf-neo4j`(7688)。
  演示实例 8503、演示 Redis 6380、演示 PG 5433、共享 Neo4j 7687 **零写入零压测**。
  清理＝删除三个容器（数据随容器销毁），见 cleanup.md。
- **D2 LLM/Embedding 全 mock**：`tests/perf/mock_llm.py`(8599) 提供 OpenAI 兼容
  `/v1/chat/completions`（含 SSE）与 DashScope 兼容 `/compatible-mode/v1/embeddings`；
  按提示词内容路由 planner/writer/factchecker 罐头合法 JSON；embedding 为
  sha256 种子确定性 1024 维向量。**零真实付费调用**。隔离实例经 env
  `LLM_*_BASE_URL`/`DASHSCOPE_BASE_URL` 指向 mock；`LLM_FALLBACK_CHAIN=` 置空
  防止降级链摸到真实 judge。
- **D3 checkpointer**：隔离实例用项目自带的生产级选项
  `GRAPH_CHECKPOINT_BACKEND=postgres`（连接池，并发安全）；演示档 SQLite 单连接
  是已知并发瓶颈，作为风险记录（defects P2），不在压测中修改业务代码。
- **D4 压测工具**：环境无 k6/autocannon/artillery 二进制（npx 探 autocannon 未成功安装），
  改用零依赖 `tests/perf/load_gen.py`（asyncio+httpx）等价实现阶梯/混合/分位/停压。
  Lighthouse 见 D5。
- **D5 前端指标**：Lighthouse CLI 不存在；npx 安装探针结果见 blocker B3。
  无论成败均另跑 `tests/perf/frontend_metrics.py`（CDP 实测 LCP/CLS/TBT/FCP/传输字节，
  移动 375 + CPU 4x 节流、桌面 1280 不节流）作为等价证据。
- **D6 限流**：产品默认 `RATE_LIMIT_PER_MINUTE=60`/IP/分钟（防刷设计）。首轮阶梯
  10 并发即 89% 429 触发停压——**限流生效的正向证据**。隔离实例经 env 放宽到
  200000（仅测试环境 env 覆盖，未改代码/未改演示配置）；生成器把 429 单独计
  `throttled_429`，不计入服务错误率与停压判据。
- **D7 身份约定**：游客 `guest_token` 本身即 `athlete_key`（index.html:5521），
  脚本据此取值；每 VU 独立游客身份，数据天然按身份隔离。
- **D8 资源采样**：venv 无 psutil → `ps -o rss=,pcpu=` 每 5s 采样应用进程；
  PG 连接数经 `pg_stat_activity` 计数。
- **D9 档位时长**：10/50/100/200 并发 × 120s（落在要求的 2-5 分钟区间下限），
  档间冷却 5s；任一停压条件命中立即结束并记录 stop_reason。
- **D10 单 IP 局限**：所有 VU 来自 127.0.0.1，限流按 IP 计数故需要 D6 放宽；
  真实多 IP 分布未模拟（局限，见 summary）。
- **D11 数据方案**：隔离库 seed 338 动作（`src.main.seed`，Neo4j 写隔离容器）；
  压测产生的计划/日志/记忆全部落在隔离容器内，随容器删除清零；不删任何非测试数据。
- **D12 故障注入边界**：mock 慢响应/429 只改 mock 控制面；`docker pause/unpause perf-pg`
  只暂停隔离 PG；重启只重启隔离应用。演示与共享依赖不受影响。

## 环境假设
- macOS darwin 25.5 / arm64；docker 可用且本地已有 pgvector/pg16、redis/redis-stack、
  neo4j:5.20 镜像（无需拉网）。
- 项目 venv `.venv`（Python 3.11）含 httpx/fastapi/uvicorn/playwright 依赖齐备；
  Playwright 浏览器用 ms-playwright chromium_headless_shell-1243。
- 演示实例 8503 已在运行（本会话早前重启加载新代码），保持不动。

## Blocker（B）
- **B1 alembic 启动挂起**：`init_db()` 走 ORM `create_all` 建表但**不 stamp
  alembic_version**；随后应用启动迁移见空版本戳重跑 initial schema，与既有表冲突
  表现为长时间挂起（实测前台 45s 无进展、无 traceback）。隔离环境 workaround：
  建表后 `python -m alembic stamp head` 再启动。已写入 isolated_env.sh。
  产品侧缺陷见 defects.md（新库经 init_db 路径首启会挂）。
- **B2 macOS 无 `timeout` 命令**：改用 Bash 工具超时/后台任务管理，不影响结论。
- **B3 Lighthouse 不可用**：`command -v lighthouse` 无；npx 安装探针见 commands.md
  记录；若失败则前端分数项标「未执行（blocker）」，以 CDP 实测指标替代评估。
- **B4 psutil 缺失**：见 D8，采样精度 5s，CPU 为进程级瞬时值。
- **B5 首轮阶梯误停**：60/min 限流下 10 并发即 89% 429；按 D6 处理后重跑。
  首轮数据保留在 metrics_load.json 历史？（重跑覆盖；首轮结论记入 summary 限流验证）。

## 不做的事
- 不改业务逻辑/产品功能/演示配置；不提交任何代码；不输出密钥（env 仅写 mock 假键）。
- 不对生产/共享依赖压测；不无限压测；不删非测试数据。