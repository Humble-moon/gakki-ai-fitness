# 答辩演示说明：离线隔离工作台

## 这次演示证明什么

运行：

```bash
.venv/bin/python scripts/run_defense_demo.py --json
```

脚本在临时目录中进程内调用 ASGI 应用，不监听端口、不启动真实服务、不读取 `.env` 或运行态 `data/`。它经过实际 FastAPI 路由、游客令牌签发与解析、LangGraph 节点、交付闸门及训练日志读写逻辑。替代的是外部依赖：固定模型响应、合成动作与检索候选、固定向量、临时 SQLite（训练日志 SQL 做最小方言适配）、进程内 Redis 替身及内存检查点。输出中的 `mode` 固定写为“离线演示（替身模型）”，不能当作真实在线模型结果。

脚本每次从空临时目录开始，结束即删除。输出 JSON 是答辩证据摘要，不是业务数据、截图、性能报告或评测重跑。

## 推荐答辩顺序

1. **正常计划**：合成游客身份 → 发送 `/api/v2/plan/stream` → 看 `planner_done`、`retriever_done`、`writer_done_raw`、`factcheck_done` 和唯一 `done` 终态。展示 `plan.first_exercise`、检索候选数和安全检查轮数。
2. **训练保存**：通过 `/api/training-logs` 写入一个真实完成的逐组明细，再通过 `/api/training-logs` 读回。展示 `entries_saved=1`、`completed_sets=1`、`logged_reps=8`，以及另一个游客读不到这条记录。
3. **反馈回下一次计划**：调用 `/api/training-advice`。本演示用未完成的动作触发减组建议；周报模型被替身设为不可用，因此摘要走规则回退（`advice_source=rule`）。只勾选该条并调用 `/api/training-advice/apply`，核对 `persisted=true`。采纳前只有训练历史，没有调整；采纳后换一个会话，Planner 和 Writer 都收到“组数调整 -1 组”，正式计划的 `next_plan_reference` 也报告 1 次训练和减 1 组。另一个游客不收到这两项依据。
4. **普通依赖失败与重试**：让一次合成 Planner 调用失败，路由返回 `error / DEPENDENCY_UNAVAILABLE`，无正式计划；下一次同样条件可重新得到 `safe_delivered`。这不是取消，也不是安全拦截。
5. **取消边界**：在收到进度事件后断开 ASGI 客户端，输出 `client_disconnected_before_terminal=true`、`terminal_observed=false`、`server_stop_verified=false`。这里证明客户端没有把未收到终态当成功；不宣称服务端线程已停止。
6. **急症停练**：发送包含“胸闷、头晕”的查询，输出 `emergency_stopped`、`plan_days=0`、`model_calls=0`。证明急症终态不含训练内容，且不走替身模型。它不证明医疗诊断能力。
7. **器械边界**：同一计划分别以“未确认器械”和“已确认但缺训练凳”发送。前者出现“如果你家里没有”的假设语气，后者才出现“你的器械清单里没有”。再确认空清单：仍可交付，且不凭空生成缺件结论。该演示只覆盖字面器械边界，不等同于现实器械识别或动作可行性保证。

## 证据字段与边界

| 输出字段 | 可说 | 不可说 |
|---|---|---|
| `plan` | 路由和状态图走过计划、检索、生成、审查、交付 | 真实模型质量、延迟或用户效果 |
| `training` | 临时存储能保存并按身份读回逐组事实 | 生产 PostgreSQL 可用性或数据迁移结果 |
| `feedback` | 只采纳后才写入，并在下一次输入中出现；身份隔离成立 | 模型一定采纳了调整，或提升了训练效果 |
| `failure` | 普通依赖错误有明确终态，重试可重新走主线 | 所有网络/额度故障都自动恢复 |
| `cancel` | 客户端断开不被记为成功；服务端停止状态未验证 | 后台任务已取消、没有残留执行 |
| `emergency` | 急症安全终态阻止训练内容与模型调用 | 医疗判断、急救替代或安全零漏报 |
| `equipment` | 清单确认状态改变提示的确定/假设语气；已确认空清单不误报缺件 | 识别真实器械、动作姿态安全或库覆盖完整 |

## 浏览器验收与待演示步骤

另用隔离实例和合成游客实测了工作台首屏、三位教练及移动端饮食抽屉；截图见 [README](../README.md#移动端与界面质感)。浏览器完整续练和保存回执仍按下表核验，不能用 API 回放替代。**不要把演示输入发给日常使用的本地应用**。答辩实演应明确标注「离线演示」，并使用独立浏览器资料和合成游客。本脚本只运行 ASGI 回放，不监听端口。

| 顺序 | 操作 | 验收点 |
|---|---|---|
| 1 | 本次条件 → 核对器械 → 生成计划 | 看见已确认状态；初稿不能开练，正式计划可打开训练日 |
| 2 | 开始训练 → 第一组填 8 kg、8 次并记完成 → 关闭面板或刷新 → 继续训练 | 原组数、重量、次数仍在；没有自动开始另一场；保存后续练横幅清除 |
| 3 | 保存这次训练 → 查看回执；用脚本单独展示规则建议、采纳和下次参考 | 页面保存能证明记录写入。当前执行面板会把已保存的动作条目标为 `completed: true`，即使只记了一组，不能指望仅靠这一步触发减组；脚本通过真实 API 显式提交 `completed: false` 的合成动作条目来验证该规则 |
| 4 | 用测试故障及取消复核，再用合成急症词复核 | 普通失败可重试；停止等待保留填写内容；急症显示停练提示且无开练入口 |

## 与评测证据的关系

本脚本是隔离合成演示，不调用 `eval/run_eval.py`，不产生 206/170 评测数字。动作检索评测母集是 206 条；2026-09-03 的 A/B/D 消融各实际跑 170 条，排除 36 条依赖医学知识库的伤病查询。组名、指标、历史 59 条 A/B/C 结果与库外说明见 [`eval/EVAL_REPORT.md`](../eval/EVAL_REPORT.md) 和 [`eval/README.md`](../eval/README.md)。

`eval/thesis_demo/` 中的旧 JSON 和 `run_thesis_demo.py` 是历史证据：它描述过真实模型与旧审核检查点路径，不能用于证明当前默认页面行为。替身模型回放、隔离浏览器截图和历史评测分别记录，互不替代。

## 验证命令

```bash
# 演示合同；同时让 pytest 自己的通用初始化也使用内存检查点和审核存储
PYTHON_DOTENV_DISABLED=1 COACH_CHECKPOINTER=memory HITL_STORE_BACKEND=memory \
  .venv/bin/python -m pytest -q tests/test_defense_demo.py

# 评测清单校验，不重跑评测
.venv/bin/python eval/scripts/validate_metrics.py --manifest eval/evaluation_manifest.json
```

已有 SSE 协议检查 `make e2e-offline` 使用替身编排器，不等同于此回放。它会导入普通应用及中间件，**不要直接在含真实服务配置的环境运行**；本轮使用隔离配置并禁止网络后运行。默认 `pytest` 排除 `integration` 与 `live`。真实模型、真实 PostgreSQL/Redis、浏览器截图和论文同步均未由这次隔离演示验证。
