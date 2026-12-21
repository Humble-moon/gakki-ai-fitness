# commands.md — 可复现命令与脚本路径

工作目录：`/Users/mt/Desktop/gakki-ai-fitness`（下称 ROOT）。
Playwright 脚本解释器：`/Users/mt/.aimana/projects/AIMana/.tmpfiles/pwshot/venv/bin/python`（下称 PWPY）。

## 脚本清单
| 路径 | 用途 |
|---|---|
| tests/perf/mock_llm.py | 本地假 LLM/Embedding（8599）＋故障控制面 |
| tests/perf/isolated_env.sh | 隔离环境 up/down/status（容器+seed+stamp+8511） |
| tests/perf/isolated.env | 隔离 env（mock 假键、独立端口、限流放宽） |
| tests/perf/smoke.py | 关键接口冒烟＋幂等观察＋自清理 |
| tests/perf/load_gen.py | 阶梯混合压测（asyncio/httpx，停压判据） |
| tests/perf/ui_flow.py | Playwright 双视口核心流程 |
| tests/perf/frontend_metrics.py | CDP 首屏指标（Lighthouse 替代） |
| tests/perf/fault_inject.py | mock 慢/429、PG pause、应用重启 |

## 执行顺序
```bash
cd ROOT
bash tests/perf/isolated_env.sh up
.venv/bin/python tests/perf/smoke.py --out reports/perf/metrics_smoke.json

# 单 worker 基线（首轮：10 档 CPU 饱和停压，结果备份 metrics_load_singleworker.json）
.venv/bin/python tests/perf/load_gen.py --tiers 10 --duration 120 \
  --app-pid $(cat reports/perf/app.pid) --out reports/perf/metrics_load_singleworker.json

# 4 worker（配置变更见 assumptions D13）重跑全阶梯
kill $(cat reports/perf/app.pid); sleep 1
source tests/perf/isolated.env
nohup .venv/bin/python -c "import uvicorn; uvicorn.run('app.server:app', \
  host='127.0.0.1', port=8511, workers=4)" > reports/perf/app8511.log 2>&1 &
echo $! > reports/perf/app.pid
.venv/bin/python tests/perf/load_gen.py --tiers 10,50,100,200 --duration 120 \
  --app-pid $(cat reports/perf/app.pid) --out reports/perf/metrics_load.json

# 负载清空后跑 UI 与前端指标（避免污染首屏测量）
PWPY tests/perf/ui_flow.py --out reports/perf/metrics_ui.json --shots reports/perf
PWPY tests/perf/frontend_metrics.py --out reports/perf/metrics_frontend.json

# 故障注入（自带读负载与重启恢复）
.venv/bin/python tests/perf/fault_inject.py

# 清理
bash tests/perf/isolated_env.sh down
curl -s http://127.0.0.1:8503/health/live   # 演示实例应仍 200
```

## 工具探针记录
```bash
command -v k6 autocannon artillery lighthouse   # 均无输出（不存在）
npx -y autocannon --version                     # 未成功安装（输出 node 版本行，见 B3/D4）
# Lighthouse 探针（若网络允许）：
npx -y lighthouse@12 http://127.0.0.1:8511 --chrome-flags="--headless --no-sandbox" \
  --chrome-path=/Users/mt/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell \
  --output=json --output-path=reports/perf/lighthouse-mobile.json \
  --preset=perf --form-factor=mobile --screenEmulation.mobile=true
# 失败则标 blocker B3，以 frontend_metrics.py 的 CDP 实测替代。
```

## 故障注入控制面
```bash
curl -X POST http://127.0.0.1:8599/_control -d '{"mode":"slow","latency_ms":3000}'
curl -X POST http://127.0.0.1:8599/_control -d '{"mode":"429"}'
curl -X POST http://127.0.0.1:8599/_control -d '{"mode":"normal"}'
curl http://127.0.0.1:8599/_stats
docker pause perf-pg && sleep 8 && docker unpause perf-pg
```

## 数据库观察（只读）
```bash
docker exec perf-pg psql -U ai_fitness -d perf_test -tAc \
  "select count(*) from pg_stat_activity"
docker exec perf-pg psql -U ai_fitness -d perf_test -tAc \
  "select count(*) from exercises"
```