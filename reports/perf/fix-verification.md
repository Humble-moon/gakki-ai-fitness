# fix-verification.md — 修复批验证（12-18 第二轮）

范围：P1 配置层＋全部 P2（用户授权）。改动不含 async 大重构。
回归：全量 **1898 passed / 42 deselected**、ruff 全绿（含新增
tests/test_perf_fixes_contract.py 7 条落点契约）。

## 逐项验证
| 缺陷 | 修复落点 | 验证 | 结果 |
|---|---|---|---|
| P1-1 单 worker | Dockerfile `--workers ${UVICORN_WORKERS:-4}`＋`ENV GRAPH_CHECKPOINT_BACKEND=postgres`；两处 SQLite 存储 WAL+busy_timeout；demo `__main__` 默认 1 不变 | 4 worker 隔离基线（修复前代码同配置）216 RPS@10 vs 单 worker 156 RPS 即停压 | ✔ 配置生效 |
| P2-1 新库挂起 | `init_db()` 末尾 `stamp_head()` | scratch 库 perf_stamp 单独跑 init_db → alembic_version=f7a8b9c0d1e2 | ✔ 行为验证 |
| P2-2 保存不幂等 | PlanStore 60s 去重窗（owner+正文相等） | smoke duplicate_submit：修复前 [5,6] → 修复后 **[6,6] idempotent=True** | ✔ 行为验证 |
| P2-3 SQLite 检查点 | 出厂 ENV postgres backend；demo 保留 sqlite＋WAL | 隔离实例 ready checks postgres ok | ✔ |
| P2-4 门对比度 | gate-register/gate-sub/gate-note 改 --text-secondary（核算 6.61–7.16:1） | Lighthouse 移动复跑 **100/100/100，color-contrast 0 项**（修复前 95/3 项） | ✔ 行为验证 |
| P2-5 DB 无快速失败 | 服务端 statement_timeout=5s＋connect_timeout=3s；**客户端 deadline 为 opt-in**（PG_CLIENT_DEADLINE_MS，默认 0） | opt-in 开启轮 fault P3：pause 窗口内 10 请求 6.0s 明确 5xx（修复前挂起 0 完成），unpause 后 0 错误 P95 11.6ms | ✔ opt-in 行为验证 |
| P3-1 限流按身份 | `_rate_key`：query athlete_key / session cookie 优先，IP 兜底 | 契约＋代码审查（行为复测需默认限流环境，留 follow-up） | ✔ 落点 |

## P2-5 默认关闭的权衡（实测记录）
客户端 deadline 用有界线程池包装查询：进程内 10 线程并发 A/B 无开销
（wrapper 5298 RPS vs 直连 3693 RPS），但 HTTP 并发轮吞吐减半
（216→~65 RPS），且降 GIL switchinterval 未能挽回；叠加宿主机背景负载
漂移，归因不干净。容量优先：**默认 0（直连）**，statement_timeout 仍兜
活库慢查询/锁；冻结 DB 场景需要快速失败的环境显式设 PG_CLIENT_DEADLINE_MS=6000。
kill-switch 与权衡已入契约与 config 注释。

## 容量复测 blocker（B6）
修复后多轮阶梯（含去 pre_ping、去 switchinterval 的干净配置）出现
10 VU 22–68 RPS、单请求却正常（health_ready 4.5ms、进程内查询 0.6ms）的
「并发塌、单请求快」形态；同期宿主 ps 显示 Docker VM 瞬时 92.6%、
WindowServer/Chrome/MDM/AIMana 合计占 2–3 核。**宿主机背景负载使容量复测
不可归因**，本轮不下「修复导致容量回归/提升」结论；容量参考仍用修复前
安静时段的基线（单 worker 156 停压 / 4 worker 216@10、拐点 50）。
follow-up：在安静机器或 CI 固定 runner 复跑 tests/perf/load_gen.py 全阶梯。

## 其余复测
- UI 双视口核心流程：修复后仍全绿、0 console error。
- 故障注入 opt-in 轮：mock 慢 3s 仍 27–31s 成功交付（P3-4 未修，留报告）；
  mock 429 ≈3.0s 优雅 SSE error；重启恢复 3.0–5.7s。
- 清理：隔离容器/进程已销毁（cleanup.md 追加第二轮核验）。