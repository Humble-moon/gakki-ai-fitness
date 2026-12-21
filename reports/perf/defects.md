# defects.md — 缺陷列表（严重级别 / 复现 / 期望 / 实际 / 修复建议）

## P1-1 单 worker 部署在 ~156 rps 即 CPU 饱和（出厂配置）
- 复现：隔离实例单 worker（与 Dockerfile:48 `--workers 1` 同构），10 VU 混合负载
  （读 50% / 生成 SSE 20% / 写 20% / 健康 10%），120s 档。
- 期望：10 并发远低于容量上限，CPU 有余量，阶梯可继续加压。
- 实际：RPS≈156 时进程 CPU 持续 >110%（单核打满，ps 采样 30s 均 >90%），
  触发停压判据终止阶梯；错误率 0、RSS 稳定 244MB、PG 连接 13 无泄漏——
  纯 CPU 容量瓶颈，非泄漏。证据：metrics_load_singleworker.json。
- 原因：uvicorn 单 worker；同步路由（generate-plan 等 sync def）走 anyio 线程池，
  GIL 下 JSON/SSE/检索合并等 CPU 工作只能吃满一核；Dockerfile 出厂即 workers=1。
- 修复建议：部署层 workers≥CPU 核数（或 gunicorn uvicorn worker）；中期把
  generate-plan 链路改 async def＋异步 LLM 客户端；短期至少 Dockerfile workers 调参。
- 验证：4 worker 隔离实例同档 RPS≈216 且 completed（见 metrics_load.json tier10）。

## P2-1 新库先 seed 后启动会挂起（alembic 版本戳缺失）
- 复现：空 PG → `init_db()`（ORM create_all，不 stamp alembic_version）→
  启动 app.server（import 时 alembic upgrade head）。
- 期望：启动迁移识别已有 schema，秒级完成。
- 实际：迁移见空版本戳重跑 initial schema，与既有表冲突，进程长时间挂起
  （实测 >45s 无进展、无 traceback；blocker B1）。
- 修复建议：init_db() 末尾 `alembic stamp head`（或 create_all 后写入版本戳）；
  或迁移脚本全部 IF NOT EXISTS 化。隔离环境已用 stamp workaround（isolated_env.sh）。
- 影响面：`main.py --seed` 先于首启的路径；compose 首启若先跑 server 迁移则不受影响。

## P2-2 计划保存不幂等（重复提交产生重复计划）
- 复现：同一 plan 载荷连续 POST /api/plans 两次（smoke duplicate_submit_observation）。
- 期望：幂等键或去重窗口，重复提交返回同一 plan_id。
- 实际：ids=[5,6] 两条独立记录；网络重试/双击即产生重复历史。
- 修复建议：客户端 Idempotency-Key 头＋服务端唯一约束（owner+key），或
  owner+plan_name+created 分钟窗去重。

## P2-3 demo 档检查点 SQLite 单连接是并发瓶颈
- 复现：默认 `GRAPH_CHECKPOINT_BACKEND=sqlite`（runtime.py 注释自述单连接限制）。
- 期望：并发生成/恢复不互相阻塞。
- 实际：SqliteSaver 单连接串行化检查点写；高并发下排队（本轮隔离档用 postgres
  backend 规避，见 assumptions D3）。
- 修复建议：部署默认 postgres backend（项目已实现）；文档标明 sqlite 仅演示。

## P3-1 限流 60/min/IP 对单机压测/重度浏览偏紧（设计生效，非缺陷）
- 证据：首轮阶梯 10 VU 即 89% 429（限流按 IP 滑窗生效，/health /static 豁免）。
- 建议：压测/自动化客户端走隔离 env 放宽（已做 D6）；产品侧可考虑按身份而非
  纯 IP 计数，避免 NAT 后多用户互挤。

## P3-2 资源采样精度限制
- psutil 缺失，ps 采样 5s、CPU 为进程生命周期均值近似；拐点判定保守可信，
  但秒级毛刺不可见。建议引入 psutil/prometheus 客户端做长期观测。

## P2-4 登录门三处文本对比度不足（Lighthouse 严重项）
- 复现：Lighthouse 12 移动端审计 http://127.0.0.1:8511（落在登录门）。
- 期望：accessibility 无 serious 失分（用户验收线）。
- 实际：accessibility 95，color-contrast 0 分，3 个元素：
  `button#gate-register`（未选中页签）、`p#gate-sub`、`p#gate-note`
  （辅助灰字压浅色门背景，对比度低于 4.5:1）。工作台内页未失分。
- 修复建议：门内辅助文字改用 --text-secondary 档或加深；未选中页签文字同档处理。
  属产品文案/令牌问题，本轮按「只测不改」边界仅报告。

## P3-3 当日成本闸门生效证据（非缺陷，治理正向）
- 证据：4 worker 阶梯首轮 100/200 档出现 18109/10818 个 429，隔离 Redis
  `cost:guard:daily:2026-12-18 = 10.0538`（上限 ¥10）——成本闸门按设计拦截写操作。
- 影响：该两轮不能作容量结论；已放宽隔离 env 上限并清零计数后重测
  （metrics_load_high.json），原轮保留为 metrics_load_costcapped.json。
- 建议：压测/CI 环境显式配置成本上限与限流，避免治理闸门污染容量数据。

## P2-5 DB 故障无快速失败（挂起至客户端超时）
- 复现：fault_inject P3，10 VU 读负载中 `docker pause perf-pg` 8s。
- 期望：DB 不可用时快速 503/降级，恢复后自愈。
- 实际：pause 窗口内 0 个请求完成（全部挂起到客户端 8s 超时），unpause 后
  错误率 0.1%、P95 20.2ms 恢复。无服务端短超时/熔断，故障期体验为「卡死」。
- 修复建议：PG 池/语句短超时（如 2-3s）＋就绪探针联动摘流；读路径缓存兜底。

## P3-4 慢上游无服务端总时限
- 复现：fault_inject P1，mock 每调用 3s，生成 27–31s 才交付。
- 期望：服务端总预算（如 20s）内降级交付或明确错误。
- 实际：成功但长等待；仅靠前端 120s 硬超时兜底。建议 orchestrator 加总时限。

（UI 流程双视口全绿、0 console error；Lighthouse 其余失分仅上述对比度一项。）
## 修复状态（12-18 第二轮，详见 fix-verification.md）
- P1-1：✔ 配置层修复（出厂 4 worker＋PG checkpointer＋SQLite WAL）；async 化留 follow-up。
- P2-1：✔ init_db 自动 stamp（scratch 库行为验证）。
- P2-2：✔ 60s 去重窗（smoke [6,6]）。
- P2-3：✔ 出厂 postgres backend。
- P2-4：✔ 门对比度（Lighthouse 100/100/100）。
- P2-5：✔ opt-in 客户端 deadline＋服务端 statement_timeout；默认关闭权衡见 fix-verification。
- P3-1：✔ 限流身份键落点（行为复测留 follow-up）。
- P3-2/P3-3/P3-4：未修，留报告排期。
- 新增 follow-up：容量复测被宿主背景负载污染（B6），需安静机器/CI 复跑基线。
