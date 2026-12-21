# cleanup.md — 测试数据清理结果

## 清理动作（已执行）
```bash
bash tests/perf/isolated_env.sh down
# 等价：kill app8511 与 mock8599 进程（pidfile）；docker rm -f perf-pg perf-redis perf-neo4j
```

## 清理前隔离数据量（留证）
- 隔离 Redis：350 keys（游客身份/记忆/缓存/限流窗口/成本计数）。
- 隔离 PG：training_plans 3684 行、training_logs 3854 行（阶梯压测写入）、
  checkpoints 0（/api/generate-plan 走 orchestrator 流，不写检查点）。
- 成本计数 `cost:guard:daily:2026-12-18` 曾达 10.0538（首轮阶梯），重测前已 DEL 清零。

## 清理后核验
- `docker ps -a | grep perf-` → 无残留容器（perf-pg/perf-redis/perf-neo4j 已删除，
  数据随容器销毁）。
- `docker exec perf-pg ...` → No such container（确认销毁）。
- app8511 / mock8599 进程已 kill（pidfile 删除）。
- 演示实例 8503 `/health/live` = 200；演示 PG 5433 / Redis 6380 / Neo4j 7687
  全程零写入（隔离实例 env 指向独立容器，结构性隔离）。
- 冒烟脚本自清理其创建的计划（仅自身游客身份）；其余压测数据随容器销毁。
- 工作区/仓库未提交任何测试数据；reports/perf 仅含指标与报告（无密钥、无真实用户数据；
  env 文件仅 mock 假键与隔离容器口令）。

## 结论
零残留脏数据；非测试数据零触碰。
## 第二轮（修复批）核验 12-18
- `isolated_env.sh down` 已执行：perf-pg / perf-redis / perf-neo4j 容器全部移除，
  `docker ps -a | grep perf-` = 0。
- 压测相关进程（mock_llm / load_gen / ui_flow / fault_inject / frontend_metrics /
  lighthouse / smoke）= 0。
- scratch 库 perf_stamp 随 perf-pg 容器销毁；opt-in deadline 复测仅改隔离 env，
  演示与共享依赖零触碰。
- 演示 8503 已用修复后代码重启（workers 默认 1 不变），/health/live = 200。
- 修复代码未提交（提交另行确认）；reports/perf 新增文件仅指标与报告，无密钥、
  无真实用户数据。
