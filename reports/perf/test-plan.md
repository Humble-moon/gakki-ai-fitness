# test-plan.md — 范围、场景、并发档位、阈值

## 范围
仅本地隔离环境（8511 + 独立 PG/Redis/Neo4j + mock LLM）。演示 8503 与共享依赖不压测。
不修改业务逻辑；仅新增 tests/perf/ 脚本、reports/perf/ 报告与隔离容器内测试数据。

## 一、稳定性
1. 冒烟（smoke.py）：health live/ready → 游客 → 档案 PATCH/GET → 生成(mock SSE) →
   保存 → 列表 → 单份 → 重复提交观察 → 日志写/读 → 删除 → 自清理。
2. UI 核心流程（ui_flow.py，Playwright）：桌面 1280×800 与移动 375×812 双视口：
   游客门 → 生成 → 自动存入条 → 已保存列表 → 查看 → ⋯菜单删除（确认弹窗）→
   训练进展 → 饮食页；收集 console error / pageerror。
3. 观察项：错误率、超时、5xx、未捕获异常、日志异常、RSS/CPU/PG 连接增长、
   重复提交幂等性（duplicate_submit_observation 记录 ids 是否相同）。
4. 故障注入（fault_inject.py）：mock slow 3s ×4 生成；mock 429 ×4 生成；
   隔离 PG pause 8s（10 VU 读负载中）；隔离应用 kill+重启（恢复计时）。

## 二、性能
1. 前端：Lighthouse（若可用）否则 CDP 等价（frontend_metrics.py）：
   移动 375 + CPU 4x、桌面 1280；LCP/CLS/TBT/FCP/DCL/load/传输字节/请求数。
2. 后端基线＋阶梯：load_gen.py 混合场景（权重：档案 30 / 列表 20 / 生成 20 /
   保存 10 / 日志 10 / 健康 10），每 VU 独立游客身份。
3. 数据库：pg_stat_activity 连接数采样；慢查询经 pg_stat_statements 不可用时
   以接口分位＋PG 连接数推断（记录局限）；不改生产数据。

## 三、高并发阶梯
10 → 50 → 100 → 200 并发，每档 120s，档间 5s。
停压（任一）：滚动 10s 窗口服务错误率 >5%（429 除外）；应用进程消失；
CPU>90% 持续 30s；另人工观察 PG 连接耗尽即停。
记录拐点：P95 明显上升/错误率超阈/资源接近上限的最低档位。

## 阈值（用户给定）
- 核心读（profile/plans/health）：P95 < 300ms，P99 < 800ms，5xx < 1%。
- 写/mock 生成（generate/save/log）：P95 < 800ms，P99 < 1500ms，5xx < 1%。
- 前端移动 Lighthouse 性能 >= 80（不可用时以 CDP LCP/TBT/CLS 评估并标注替代）；
  无严重可访问性问题（UI 流程＋既有契约测试佐证）。
- 压测期间无崩溃、无内存持续增长、无连接池泄漏。
超阈一律标「未达标」＋可能原因。

## 安全边界
mock 全链路零付费调用；单 IP 限流经隔离 env 放宽（D6）；故障注入只碰隔离组件；
清理删容器；不输出密钥/真实用户数据。